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
