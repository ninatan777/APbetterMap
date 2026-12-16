import sys
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from bsm import capture
from bsm.hotkey import event_hotkey, parse_hotkey
from bsm.overlay import (LAYERED, NOACTIVATE, TOOLWINDOW, TOPMOST, TRANSPARENT,
                         OverlayWindow, clamp_rect, intersects_roi, overlay_style,
                         relative_to_screen, screen_to_relative)
from bsm.store import overlay_defaults


class OverlayMathTests(unittest.TestCase):
    def test_interpolation_wraps_heading_and_stops_on_discontinuity(self):
        ow = OverlayWindow(None, overlay_defaults(), Mock())
        def fix(x, region="fls"):
            return SimpleNamespace(x=x, y=200, region=region)

        ow.update_motion(1, 7, fix(100), 355)
        ow.update_motion(1.2, 7, fix(116), 5)
        ow.update_motion(1.24, 7, fix(116), 5)
        region, (x, y), angle = ow.display_fix(1.28)
        self.assertAlmostEqual(x, 108)
        self.assertEqual((region, y, angle), ("fls", 200, 0))
        self.assertEqual(ow.display_fix(1.37), ("fls", (116, 200), 1))
        self.assertIsNone(ow.motion)
        for now, hwnd, target in ((1.4, 7, fix(500)), (1.6, 7, fix(508, "xysg")),
                                   (1.8, 9, fix(516, "xysg")), (3, 9, fix(526, "xysg"))):
            ow.update_motion(now, hwnd, target, 20)
            self.assertIsNone(ow.motion)
            self.assertEqual(ow.display_fix(now)[1], (target.x, target.y))
        ow.update_motion(3.2, 9, fix(534, "xysg"), 20)
        self.assertIsNotNone(ow.motion)
        ow.update_motion(3.22, 9, None, None)
        self.assertIsNone(ow.motion)

    def test_relative_position_follows_client(self):
        client = (-2560, 20, 2560, 1440)
        relative = (.025, .32)
        screen = relative_to_screen(relative, client)
        self.assertEqual(screen, (-2496, 481))
        self.assertEqual(relative_to_screen(screen_to_relative(screen, client), (0, 0, 2560, 1440)),
                         (64, 461))

    def test_clamp_size_and_position(self):
        self.assertEqual(clamp_rect((9999, -500, 700, 50), (20, 30, 800, 600)), (220, 30, 600, 160))
        self.assertEqual(clamp_rect((20, 30, 180, 200), (20, 30, 100, 120)), (20, 30, 100, 120))

    def test_intersection_includes_margin(self):
        roi = (200, 200, 100, 100)
        self.assertTrue(intersects_roi((100, 100, 89, 89), roi))
        self.assertFalse(intersects_roi((100, 100, 88, 89), roi))
        self.assertFalse(intersects_roi((200, 200, 89, 89), None))

    def test_styles_and_hotkey(self):
        base = TOPMOST | TOOLWINDOW | LAYERED | NOACTIVATE | 0x100
        self.assertEqual(overlay_style(0x100, False), base | TRANSPARENT)
        self.assertEqual(overlay_style(base | TRANSPARENT, True), base)
        self.assertEqual(parse_hotkey(" m "), "Ctrl+Alt+M")
        self.assertEqual(parse_hotkey(" shift + ALT + ctrl + f12 "), "Ctrl+Alt+Shift+F12")
        for value in (None, 4, "", "MM", "È", "1", "ß", "Shift+M", "Ctrl+Ctrl+M",
                      "Ctrl+F13", "Alt++6", "Win+Ctrl+6"):
            self.assertIsNone(parse_hotkey(value))
        self.assertEqual(event_hotkey(ord("2"), 0x5), "Ctrl+Shift+2")
        self.assertEqual(event_hotkey(0x70, 0x20000), "Alt+F1")
        self.assertIsNone(event_hotkey(ord("M"), 0))
        self.assertEqual(event_hotkey(ord("D"), 0x4 | 0x8), "Ctrl+D")  # NumLock on

    def test_shortcut_reminder_on_show_and_expiry(self):
        overlay = OverlayWindow(None, {**overlay_defaults(), "enabled": True}, Mock())
        overlay.hwnd, overlay.window = 2, Mock()
        overlay.position = Mock(return_value=True)
        overlay.set_affinity = Mock(return_value=True)
        overlay.draw_chrome, overlay.draw, overlay.draw_toast = Mock(), Mock(), Mock()
        client = (0, 0, 2560, 1440)
        hint = "Ctrl+Alt+M 悬浮窗 · Ctrl+Alt+D 标记完成"
        with (patch.object(capture, "window_client", return_value=client),
              patch.object(capture, "foreground", return_value=1),
              patch.object(capture, "show_window")):
            def update(now, hwnd=1):
                overlay.update(now, (hwnd, client, None), None, None, {}, Mock(), 0)
                return overlay.draw_chrome.call_args.args[-1]

            self.assertEqual(update(1), (hint, True))
            self.assertEqual(update(6), ("", False))
            overlay.settings["hotkey_footer"] = True
            self.assertEqual(update(7), (hint, False))
            overlay.preview = True
            self.assertEqual(update(8, hwnd=3), (hint, True))
            overlay.hide()
            self.assertEqual(update(14, hwnd=3), (hint, True))

    def test_auto_hide_when_minimap_unreadable_with_debounce_and_guards(self):
        from bsm.locator import Fix, Tracker
        from bsm.overlay import AUTO_HIDE_DELAY, AUTO_HIDE_SEARCH_FALLBACK, AUTO_HIDE_SEARCH_MISSES

        overlay = OverlayWindow(None, {**overlay_defaults(), "enabled": True, "exclude_capture": True}, Mock())
        overlay.hwnd, overlay.window = 2, Mock()
        overlay.position = Mock(return_value=True)
        overlay.set_affinity = Mock(return_value=True)
        overlay.draw_chrome, overlay.draw, overlay.draw_toast = Mock(), Mock(), Mock()
        client = (0, 0, 2560, 1440)
        roi = (20, 20, 180, 180)
        with (patch.object(capture, "window_client", return_value=client),
              patch.object(capture, "foreground", return_value=1),
              patch.object(capture, "show_window") as show_window):
            def tick(now, *, snap_roi=None):
                overlay.update(now, (1, client, snap_roi), None, None, {}, Mock(), 0)

            # 1. 正常定位状态：显示悬浮窗
            overlay.set_tracking_state("已定位", 1.0)
            tick(1.0)
            self.assertTrue(overlay.shown)
            self.assertEqual(overlay.shown_game, 1)

            # 2. 短暂 1 帧不可见（< AUTO_HIDE_DELAY）：防抖不隐藏；恢复定位后重置计时
            overlay.set_tracking_state("小地图不可见", 2.0)
            tick(2.2)
            self.assertTrue(overlay.shown)
            overlay.set_tracking_state("已定位", 2.3)
            tick(2.3)
            self.assertTrue(overlay.shown)
            self.assertIsNone(overlay.unreadable_since)

            # 3. 持续不可见达到 AUTO_HIDE_DELAY（副本/切图加载）：自动隐藏且保留 shown_game
            overlay.set_tracking_state("小地图不可见", 3.0)
            tick(3.0 + AUTO_HIDE_DELAY - 0.05)
            self.assertTrue(overlay.shown)
            tick(3.0 + AUTO_HIDE_DELAY)
            self.assertFalse(overlay.shown)
            self.assertTrue(overlay.auto_hidden)
            self.assertEqual(overlay.shown_game, 1)
            show_window.assert_called_with(2, 0)

            # 4. 切图加载完进入「星临者的家园」变为「搜索中」：已处于自动隐藏态时绝不弹出闪现
            overlay.set_tracking_state("搜索中", 5.0, search_misses=0)
            tick(5.0)
            self.assertFalse(overlay.shown)
            self.assertTrue(overlay.auto_hidden)

            # 5. 回到大世界重新定位成功：立即恢复显示且不重复触发 5 秒快捷键提示条
            overlay.set_tracking_state("已定位", 10.0)
            tick(10.0)
            self.assertTrue(overlay.shown)
            self.assertFalse(overlay.auto_hidden)
            self.assertEqual(overlay.draw_chrome.call_args.args[-1], ("", False))

            # 6. 原本显示时进入「星临者的家园」（有小地图但无法匹配）：前 2 次搜图失败保持显示，第 3 次失败自动隐藏
            overlay.set_tracking_state("搜索中", 11.0, search_misses=1)
            tick(11.5)
            self.assertTrue(overlay.shown)
            overlay.set_tracking_state("搜索中", 12.0, search_misses=AUTO_HIDE_SEARCH_MISSES - 1)
            tick(12.5)
            self.assertTrue(overlay.shown)
            overlay.set_tracking_state("搜索中", 13.0, search_misses=AUTO_HIDE_SEARCH_MISSES)
            tick(13.0)
            self.assertFalse(overlay.shown)
            self.assertTrue(overlay.auto_hidden)

            # 7. 未收到 search_misses 但持续「搜索中」超过兜底时长：同样自动隐藏；恢复「未探索区域」或「已定位」立刻显示
            overlay.set_tracking_state("已定位", 20.0)
            tick(20.0)
            self.assertTrue(overlay.shown)
            overlay.set_tracking_state("搜索中", 21.0, search_misses=0)
            tick(21.0 + AUTO_HIDE_SEARCH_FALLBACK - 0.1)
            self.assertTrue(overlay.shown)
            tick(21.0 + AUTO_HIDE_SEARCH_FALLBACK)
            self.assertFalse(overlay.shown)
            overlay.set_tracking_state("未探索区域", 30.0)
            tick(30.0)
            self.assertTrue(overlay.shown)

            # 8. 已隐藏状态下直接切回小地图不可见场景：不闪现 0.5 秒
            overlay.hide()
            overlay.set_tracking_state("小地图不可见", 32.0)
            tick(32.0)
            self.assertFalse(overlay.shown)

            # 9. 编辑态与预览态下即使不可见或搜索失败也必须保持显示
            overlay.preview = True
            tick(33.0)
            self.assertTrue(overlay.shown)
            overlay.preview = False
            tick(33.1)
            self.assertFalse(overlay.shown)
            overlay.editing = True
            tick(33.2)
            self.assertTrue(overlay.shown)
            overlay.editing = False
            tick(33.3)
            self.assertFalse(overlay.shown)

            # 10. 若悬浮窗自身遮挡游戏小地图（overlap=True）：禁止自动隐藏，避免死循环
            overlay.settings["exclude_capture"] = False
            overlay.settings["x"], overlay.settings["y"] = 0.01, 0.01
            tick(34.0, snap_roi=roi)
            self.assertTrue(overlay.overlap)
            self.assertTrue(overlay.shown)

            # 11. 关闭 hide_when_unreadable 开关后恢复常显
            overlay.settings["exclude_capture"] = True
            overlay.settings["hide_when_unreadable"] = False
            tick(35.0)
            self.assertTrue(overlay.shown)

        # 12. 验证 Tracker.finish_search 的连续失败计数：无候选时累加、出现候选不累加、定位成功清零
        tracker = Tracker(Mock())
        tracker.finish_search(None, 1.0, None)
        tracker.finish_search(None, 2.0, None)
        self.assertEqual(tracker.search_misses, 2)
        candidate = Fix("fls", 1000.0, 1000.0, 1.74, 0.56, 0.08)
        tracker.finish_search(candidate, 3.0, None)
        self.assertIsNotNone(tracker.candidate)
        self.assertEqual(tracker.search_misses, 2)
        strong_fix = Fix("fls", 1000.0, 1000.0, 1.74, 0.72, 0.15)
        tracker.finish_search(strong_fix, 4.0, None)
        self.assertEqual(tracker.search_misses, 0)

    def test_calibrating_state_does_not_clear_unreadable_in_poll(self):
        from bsm import ui

        win = ui.MapWindow.__new__(ui.MapWindow)
        win.overlay = OverlayWindow(None, {**overlay_defaults(), "enabled": True}, Mock())
        win.generation = 1
        win.fix = win.heading = None
        win.follow = False
        win.region = "fls"
        win.maps = {}
        win.trail = []
        win.preview_zoom = None
        win.choice = "auto"
        win.route_limit_until = win.status_notice_until = 0
        win.status = Mock()
        win.request_draw = Mock()
        win.set_region = Mock()
        win.update_tracker_status = Mock()
        win.update_game_window_buttons = Mock()
        win.search_hint = Mock(return_value=None)
        win.expire_search_hint = Mock()
        win.refresh_daily_explore = Mock()
        win.poll_overlay = Mock()
        win.poll_lan = Mock()
        win.poll_update = Mock()
        win.poll_migration = Mock()
        win.migration_card = None
        win.current_tab = "layers"
        win.root = Mock()
        win.worker = Mock(search_misses=0)

        # 1. 小地图不可见 -> 记录 unreadable_since
        win.worker.drain.return_value = [("frame", (1, None, "小地图不可见", 1.0, 5.0, None))]
        win.poll()
        since = win.overlay.unreadable_since
        self.assertIsNotNone(since)

        # 2. 副本/家园期间每 5 秒触发一次「正在校准小地图」-> 保留 unreadable_since，绝不闪回悬浮窗
        win.worker.drain.return_value = [("frame", (1, None, "正在校准小地图", 1.0, 5.0, None))]
        win.poll()
        self.assertEqual(win.overlay.unreadable_since, since)

        # 3. 进入家园持续「搜索中」且 worker.search_misses=3 -> 同步传给 overlay
        win.worker.search_misses = 3
        win.worker.drain.return_value = [("frame", (1, None, "搜索中", 1.0, 5.0, None))]
        win.poll()
        self.assertIsNone(win.overlay.unreadable_since)
        self.assertIsNotNone(win.overlay.searching_since)
        self.assertEqual(win.overlay.search_misses, 3)

        # 4. 回到大世界「已定位」-> 立即清除隐藏状态
        win.worker.search_misses = 0
        win.worker.drain.return_value = [("frame", (1, None, "已定位", 1.0, 5.0, None))]
        win.poll()
        self.assertIsNone(win.overlay.searching_since)
        self.assertEqual(win.overlay.search_misses, 0)
        self.assertFalse(win.overlay.auto_hidden)


@unittest.skipUnless(sys.platform == "win32", "Windows overlay")
class WithdrawnOverlayTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.root.withdraw()
        self.addCleanup(self.root.destroy)
        self.overlay = OverlayWindow(self.root, overlay_defaults(), Mock())

    def test_wrapper_is_styled_before_first_show(self):
        before = capture.foreground()
        self.overlay.create()
        self.root.update_idletasks()
        self.assertFalse(capture.visible(self.overlay.hwnd))
        style = self.overlay.get_style(self.overlay.hwnd, -20)
        self.assertTrue(style & NOACTIVATE)
        self.assertTrue(style & TRANSPARENT)
        self.overlay.set_editing(True, 0)
        self.assertEqual(self.overlay.get_style(self.overlay.hwnd, -20), style & ~TRANSPARENT)
        self.assertEqual(capture.foreground(), before)

    def test_render_gate_and_stale_transition(self):
        overlay = self.overlay
        overlay.create()
        maps, pins = {}, Mock()
        overlay.last_fix = ("fls", (200, 250), 0)

        def draw(now, stale=False):
            overlay.draw(now, 180, 180, stale, maps, pins, 0)
            return str(overlay.photo)

        first = draw(1)
        overlay.last_fix = ("fls", (200, 250), 1)
        self.assertEqual(draw(1.1), first)
        second = draw(1.21)
        self.assertNotEqual(second, first)
        self.assertEqual(draw(1.5), second)
        self.assertNotEqual(draw(1.51, stale=True), second)
        self.assertFalse(capture.visible(overlay.hwnd))

    def test_overlay_hides_done_pins_instead_of_drawing_checkmarks(self):
        from bsm import overlay as overlay_mod
        from bsm.poi import POIIndex, Point
        from bsm.store import UserStore
        from bsm.ui import MapWindow
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import numpy as np

        done_pt = Point("done-1", "已完成宝箱", "宝箱", 100.0, 100.0)
        todo_pt = Point("todo-1", "未完成乌咪", "乌咪", 130.0, 100.0)

        # 1. OverlayWindow.draw 绝不把 done 集合里的点画到额外地图底图上
        ow = self.overlay
        ow.create()
        ow.settings["zoom"] = 1.0
        ow.last_fix = ("fls", (115.0, 100.0), 0)
        fake_map = SimpleNamespace(display={2: np.full((512, 512, 3), 90, dtype=np.uint8)})
        pins_cb = Mock(return_value=([done_pt, todo_pt], {done_pt.id}))
        with patch.object(overlay_mod, "pin", wraps=overlay_mod.pin) as pin_spy:
            ow.draw(1.0, 180, 180, False, {"fls": fake_map}, pins_cb, 1)
        called_categories = [(call.args[0], call.args[1]) for call in pin_spy.call_args_list]
        self.assertEqual(called_categories, [("乌咪", False)])

        # 2. MapWindow.overlay_pins 即使主窗口 hide_done=False 也会直接隐藏已完成点位
        with TemporaryDirectory() as tmp:
            store = UserStore(Path(tmp) / "user.json")
            store.set_done("fls", done_pt.id, True)
            win = MapWindow.__new__(MapWindow)
            win.store = store
            win.region = "fls"
            win.pois = {"fls": POIIndex([done_pt, todo_pt])}
            win.hide_done = Mock(get=Mock(return_value=False))
            win.search_allowed_ids = None
            points, done = win.overlay_pins("fls", (115.0, 100.0), 1.0, 240, 240)
            self.assertEqual([p.id for p in points], [todo_pt.id])
            self.assertEqual(done, {done_pt.id})

    def test_toast_renders_at_bottom_row_without_blocking_center(self):
        ow = self.overlay
        ow.create()
        ow.shown = True
        ow.show_toast("✓ 自动标记：金质宝箱", 10.0)
        ow.draw_toast(1.0, 280, 280)
        bg_left, bg_top, bg_right, bg_bottom = ow.canvas.coords(ow.toast_bg)
        self.assertGreater(bg_top, 280 * 0.75)
        self.assertLessEqual(bg_bottom, 280 - 2)
        self.assertAlmostEqual((bg_left + bg_right) / 2, 140.0, delta=2.0)
