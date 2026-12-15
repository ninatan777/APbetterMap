"""Exercise the real Tk window without showing it or starting external services."""
from contextlib import ExitStack
import _tkinter
from pathlib import Path
from queue import SimpleQueue
import re
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from tkinter import filedialog
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app import LiveWorker
from bsm import config, mapdata, migrate, overlay, ui, widgets
from bsm.locator import Fix
from bsm.poi import POIIndex, Point
from bsm.store import ROUTE_LIMIT_NOTICE, UserStore
from bsm.theme import C, set_palette


CACHE = mapdata.ROOT / "maps" / "cache"
REGION = "fls"
POINT = Point("smoke", "测试传送点", "传送", 3386, 5590)
FIX = Fix(REGION, POINT.x, POINT.y, 1.7, .8, .2)


def onboarded(path):
    """界面测试默认已看过新手提示，避免启动时自动弹出；新手提示有专门的测试。"""
    store = UserStore(path)
    store.data["onboarding_done"] = True
    return store


class FakeWorker(LiveWorker):
    def start_asset_download(self):
        self.asset_started = True
        return True

    def cancel_asset_download(self):
        self.asset_stop.set()


class FakeHotkey:
    def __init__(self):
        self.events = SimpleQueue()
        self.combo = None

    def start(self, combo):
        if combo == "Ctrl+Alt+X":
            return False
        self.combo = combo
        return True

    def stop(self):
        self.combo = None


class FakeLan:
    def __init__(self, maps_getter):
        self.maps_getter = maps_getter
        self.lock = Lock()
        self.clients = 0
        self.tile_revision = self.icon_revision = 0
        self.coverage_session = "test"
        self.actions = SimpleQueue()
        self.publish_state = Mock()
        self.publish_pois = Mock()
        self.publish_sweep = Mock()
        self.publish_explore = Mock()
        self.refresh_tiles = Mock()
        self.refresh_icons = Mock()

    def start(self, port):
        self.port = port
        self.stopped = False

    def stop(self, wait=True):
        self.stopped = True

    def urls(self):
        return ("http://127.0.0.1:8765/",)

    def next_sweep_action(self):
        from queue import Empty
        raise Empty

    def next_action(self):
        return self.actions.get_nowait()


class ImmediateThread:
    """Run the job inline while retaining the production Future/queue boundaries."""
    def __init__(self, *, target, **_):
        self.target = target

    def start(self):
        self.target()


class UISmokeTests(unittest.TestCase):
    def test_startup_announcement_can_be_hidden_until_next_version(self):
        canvas = self.win.canvas
        card = next(child for child in canvas.winfo_children()
                    if any(isinstance(widget, tk.Text)
                           for row in child.winfo_children() for widget in row.winfo_children()))
        message = next(widget for row in card.winfo_children()
                       for widget in row.winfo_children() if isinstance(widget, tk.Text))
        for text in ("更新内容", "可能仍存在的问题", "待实机验证", "697437136"):
            self.assertIn(text, message.get("1.0", "end"))
        actions = next(row for row in card.winfo_children()
                       if any(isinstance(widget, ui.ttk.Checkbutton) for widget in row.winfo_children()))
        scroll = next(widget for widget in message.master.winfo_children()
                      if isinstance(widget, ui.ttk.Scrollbar))
        message.update_idletasks()
        self.root.tk.call(scroll.cget("command"), "moveto", 1)
        self.assertGreater(message.yview()[0], 0)
        self.assertTrue(scroll.bind("<MouseWheel>"))
        self.assertTrue(message.bind("<MouseWheel>"))
        checkbox, close, tour = actions.winfo_children()
        self.assertEqual(tour.label, "新手提示")
        checkbox.invoke()
        close.command()
        self.assertFalse(card.winfo_exists())
        self.win.store.save()
        saved = UserStore(self.win.store.path)
        self.assertEqual(saved.data["dismissed_announcement_version"], ui.VERSION)
        before = canvas.winfo_children()
        self.win.show_startup_announcement()
        self.assertEqual(canvas.winfo_children(), before)
        self.win.announcement_button.command()
        reopened = self.win.announcement_card
        self.assertIsNotNone(reopened)
        self.win.announcement_button.command()
        self.assertIs(self.win.announcement_card, reopened)
        actions = next(row for row in reopened.winfo_children()
                       if any(isinstance(widget, ui.ttk.Checkbutton) for widget in row.winfo_children()))
        actions.winfo_children()[1].command()  # 「知道了」
        self.assertEqual(self.win.store.data["dismissed_announcement_version"], ui.VERSION)
        with patch.object(ui, "VERSION", "99.0.0"):
            self.win.show_startup_announcement()
        self.assertEqual(len(canvas.winfo_children()), len(before) + 1)

    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.temp = Path(stack.enter_context(TemporaryDirectory())).resolve()
        install = self.temp / "installs" / "current"
        install.mkdir(parents=True)
        stack.enter_context(patch.object(config, "PATH", install / "config.json"))
        stack.enter_context(patch.object(ui, "UserStore", lambda: onboarded(install / "data" / "user.json")))
        stack.enter_context(patch.object(ui, "Thread", ImmediateThread))
        stack.enter_context(patch.object(ui, "dark_title"))
        stack.enter_context(patch.object(ui, "ancestor"))
        stack.enter_context(patch.object(ui.webbrowser, "open"))
        stack.enter_context(patch.object(migrate, "_user_folders", return_value=()))
        stack.callback(set_palette, C.name)
        stack.callback(widgets.set_scale, widgets.SCALE)
        self.root = tk.Tk()
        self.closed = False
        self.root.withdraw()
        self.root.tk.call("tk", "scaling", 96 / 72)
        self.addCleanup(self.destroy)
        self.worker = FakeWorker(5, REGION)
        self.win = ui.MapWindow(self.root, config.load(), self.worker, FakeLan,
                                FakeHotkey(), FakeHotkey())
        self.errors = []
        self.root.report_callback_exception = lambda *error: self.errors.append(error)
        self.addCleanup(self.check_callbacks)
        self.root.update_idletasks()
        self.assertEqual(self.root.state(), "withdrawn")

    def test_sweep_tab_layer_theme_and_catch_viewer(self):
        from unittest.mock import patch
        import numpy as np
        from bsm.sweep import save_catch_image

        window = self.win
        window.set_region(REGION)
        window.show_tab("sweep")
        controls = ("扫图", "已扫覆盖", "清空今日", "刷新区")
        self.assertTrue(all(self.pills(window.sweep_tab, label) for label in controls))
        self.assertFalse(any(self.pills(window.layers, label) for label in
                             (*controls, "暂停扫图", "扫描半径", "清空本图扫图记录")))
        self.assertTrue(self.worker.sweep_active.is_set())
        self.press(window.sweep_record)
        self.assertFalse(self.worker.sweep_active.is_set())
        self.press(window.sweep_record)
        self.assertTrue(self.worker.sweep_active.is_set())
        window.change_sweep_radius("foot_radius", 5)
        self.assertEqual(window.sweep.foot_radius, 40)
        self.assertTrue(window.sweep.record(REGION, FIX.x, FIX.y))
        window.sweep_changed()
        self.assertIsNotNone(window.explore_view(REGION)[1])
        window.toggle_sweep_visibility()
        self.assertIsNone(window.explore_view(REGION)[1])
        self.assertIsNone(window.overlay.coverage(REGION)[1])
        window.toggle_sweep_visibility()
        self.assertIn("北京时间 04:00 重置", window.sweep_info.cget("text"))
        with patch.object(ui.messagebox, "askyesno", return_value=False):
            self.click(window.sweep_tab, "清空今日")
        self.assertTrue(window.sweep.grid(REGION).cells.any())
        with patch.object(ui.messagebox, "askyesno", return_value=True):
            self.click(window.sweep_tab, "清空今日")
        self.assertFalse(window.sweep.grid(REGION).cells.any())
        self.press(window.sweep_undo_clear)
        self.assertTrue(window.sweep.grid(REGION).cells.any())
        color = C.EXPLORED
        with patch.object(ui, "dark_title"):
            window.toggle_theme()
        self.assertNotEqual(C.EXPLORED, color)
        window.manual_catch("星彩", False)
        record = window.sweep.today_catches()[0]
        record["image"] = save_catch_image(np.zeros((120, 200, 3), np.uint8), record["day"],
                                           record["id"], record["region"], root=window.catch_root)
        # Move to the same region as the record to keep locator selection unchanged.
        window.open_catch_viewer()
        # 第 48 轮：截图在后台解码，等预览事件回来再检查
        import time
        deadline = time.monotonic() + 10
        while True:
            try:
                kind, payload = window.worker.events.get_nowait()
            except Exception:
                self.assertLess(time.monotonic(), deadline, "截图预览没有返回")
                time.sleep(.02)
                continue
            if kind == "catch_preview":
                window.finish_catch_preview(*payload)
                break
        self.assertIsNotNone(window.catch_photo)
        self.assertEqual(window.catch_viewer.winfo_toplevel(), self.root)
        window.jump_to_catch()
        self.assertIsNone(window.catch_viewer)
        self.assertEqual(window.selected.id, record["id"])
        window.undo_catch()
        self.assertFalse(window.sweep.today_catches())

    def destroy(self):
        if not self.closed:
            self.root.destroy()

    def check_callbacks(self):
        self.assertFalse(self.errors, self.errors)

    @staticmethod
    def pills(parent, label):
        matches = []
        for child in parent.winfo_children():
            if isinstance(child, widgets.Pill) and child.label == label:
                matches.append(child)
            matches.extend(UISmokeTests.pills(child, label))
        return matches

    def click(self, parent, label, index=0):
        controls = self.pills(parent, label)
        self.assertGreater(len(controls), index, label)
        self.press(controls[index])

    def press(self, pill):
        self.dispatch(pill, "<ButtonPress-1>")
        self.dispatch(pill, "<ButtonRelease-1>")
        self.check_callbacks()

    def flush_geometry(self):
        events = _tkinter.WINDOW_EVENTS | _tkinter.IDLE_EVENTS | _tkinter.DONT_WAIT
        while self.root.tk.dooneevent(events):
            pass

    def dispatch(self, widget, sequence, *, x=0, y=0, keysym="??", keycode=0, state=0,
                 tag=None, target=None, width=0):
        # Unmapped widgets do not receive synthetic mouse or keyboard input on Windows.
        # Invoke the registered Tkinter binding with Tk's normal event substitutions.
        script = widget.bind(sequence) if tag is None else widget.bind_class(tag, sequence)
        commands = re.findall(r"\[(\d+[^\s\]]+) ", script)
        self.assertTrue(commands, sequence)
        values = {"%W": str(target or widget), "%x": x, "%y": y, "%K": keysym,
                  "%k": keycode, "%s": state, "%w": width}
        for command in commands:
            result = self.root.tk.call(command, *(values.get(field, "0") for field in widget._subst_format))
            if result == "break":
                return result

    def select(self, segmented, value):
        index = next(i for i, (key, _) in enumerate(segmented.options) if key == value)
        left, right = segmented.slots()[index]
        x = int((left + right) / 2)
        self.dispatch(segmented, "<ButtonPress-1>", x=x)
        self.dispatch(segmented, "<ButtonRelease-1>", x=x)
        self.assertEqual(segmented.value, value)

    def emit(self, *events):
        for event in events:
            self.worker.events.put(event)
        self.root.after_cancel(self.win.poll_timer)
        self.win.poll()
        self.root.update_idletasks()
        self.check_callbacks()

    def key(self, keysym, keycode=0, state=0):
        return self.dispatch(self.win.hotkey_capture_button, "<KeyPress>", keysym=keysym,
                             keycode=keycode, state=state, tag="HotkeyCapture")

    def load_point(self):
        self.emit(("pois", {REGION: POIIndex([POINT])}))

    def locate(self):
        self.select(self.win.region_picker, REGION)
        self.emit(("frame", (self.win.generation, FIX, "已定位", 4, 5, 90)))
        self.assertEqual(self.win.fix, FIX)

    def test_auto_done_event_and_layer_toggle(self):
        window = self.win
        self.locate()
        chest = Point("auto-chest", "测试宝箱", "宝箱", FIX.x, FIX.y)
        book = Point("auto-book", "测试书籍", "阅读物", FIX.x, FIX.y)
        astraxiom = Point("auto-astraxiom", "测试星律", "星律", FIX.x, FIX.y)
        letter = Point("auto-letter", "测试信件", "信件", FIX.x + 1, FIX.y)
        self.emit(("pois", {REGION: POIIndex([chest, book, astraxiom, letter])}))
        self.emit(("auto_done", (window.generation, FIX, "chest", perf_counter())))
        self.assertEqual(window.done, {chest.id})
        self.assertEqual(window.done_feedback.get(), "✓ 自动标记：测试宝箱（0 米）")
        window.undo_last()
        self.assertEqual(window.done, set())
        self.emit(("auto_done", (window.generation, FIX, "reading", perf_counter())))
        self.assertEqual(window.done, {book.id})
        self.emit(("auto_done", (window.generation, FIX, "astraxiom", perf_counter())))
        self.assertEqual(window.done, {book.id, astraxiom.id})
        window.show_tab("layers")
        window.auto_done_buttons[0].command()
        self.assertFalse(self.worker.auto_done_options[0])
        self.emit(("auto_done", (window.generation, FIX, "reading", perf_counter())))
        self.assertEqual(window.done, {book.id, astraxiom.id})

    def test_toolbar_overlay_hotkeys_theme_and_tooltip(self):
        w = self.win
        top = w.sidebar_button.master
        toolbar = (w.sidebar_button, w.region_picker, w.follow_button,
                   self.pills(top, "+")[0].master, w.overlay_button.master,
                   w.lan_button.master, w.chip)
        for width in (480, 1176):
            self.root.geometry(f"{width}x650-30+80")
            self.root.update_idletasks()
            self.dispatch(top, "<Configure>", width=width)
            rows = {str(widget.pack_info()["in"]) for widget in toolbar}
            self.assertEqual(len(rows) == 1, width == 1176,
                             [(str(widget), widget.winfo_reqwidth()) for widget in toolbar])
        for value in (*mapdata.REGIONS, "auto"):
            self.select(w.region_picker, value)
            self.assertEqual(self.worker.selection.get_nowait(),
                             (w.generation, None if value == "auto" else value))
        self.press(w.sidebar_button)
        self.assertFalse(w.sidebar.winfo_manager())
        self.press(w.sidebar_button)
        self.assertEqual(w.sidebar.winfo_manager(), "pack")
        w.follow = False
        w.update_follow()
        self.assertEqual(w.follow_button.label, "⌖ 回到角色")
        self.press(w.follow_button)
        self.assertTrue(w.follow)
        zoom = w.view_zoom()
        self.click(top, "+")
        self.assertGreater(w.view_zoom(), zoom)
        self.click(top, "−")
        self.assertAlmostEqual(w.view_zoom(), zoom)
        self.press(w.topmost_button)
        self.assertTrue(w.store.data["main_topmost"])
        self.press(w.topmost_button)
        self.assertFalse(w.store.data["main_topmost"])

        self.press(w.overlay_button)
        card = w.overlay_card
        cfg = w.overlay.settings
        self.assertTrue(w.overlay.preview)
        self.press(w.overlay_toggle)
        self.assertFalse(cfg["enabled"])
        self.press(w.overlay_edit)
        self.assertTrue(w.overlay.editing and cfg["enabled"])
        self.press(w.overlay_edit)
        self.assertFalse(w.overlay.editing)
        cfg["x"] = .6
        self.click(card, "恢复默认位置")
        self.assertNotEqual(cfg["x"], .6)
        before_zoom, before_opacity = cfg["zoom"], cfg["opacity"]
        self.click(card, "−")
        self.click(card, "−", 1)
        self.assertLess(cfg["zoom"], before_zoom)
        self.assertLess(cfg["opacity"], before_opacity)
        self.click(card, "+")
        self.click(card, "+", 1)
        self.assertAlmostEqual(cfg["zoom"], before_zoom)
        self.assertEqual(cfg["opacity"], before_opacity)
        for setting, button in (("exclude_capture", w.overlay_exclude_button),
                                ("hide_when_unreadable", w.overlay_auto_hide_button),
                                ("hotkey_footer", w.hotkey_footer_button)):
            before = cfg[setting]
            self.press(button)
            self.assertNotEqual(cfg[setting], before)
        self.click(top, "⌨")
        quick = w.quick_cards["keys"]
        self.assertFalse(card.winfo_manager())
        self.assertFalse(w.overlay.preview)
        first, second = w.hotkey_control("hotkey")[0]
        self.press(second)
        self.dispatch(first, "<FocusOut>")
        self.assertIs(w.hotkey_capture_button, second)
        self.assertEqual(self.key("k", ord("K"), 0x20004), "break")
        self.assertEqual((first.label, second.label, cfg["hotkey"], w.hotkey.combo),
                         ("Ctrl+Alt+K",) * 4)
        self.press(second)
        self.assertEqual(self.key("Escape"), "break")
        self.assertIsNone(w.hotkey_capture)
        done_first, done_second = w.hotkey_control("done_hotkey")[0]
        for key in ("K", "X"):
            self.press(done_second)
            self.key(key.lower(), ord(key), 0x20004)
            self.assertEqual(w.done_key_notice.get(), "快捷键被占用")
            self.assertEqual(done_first.label, done_second.label)
        self.press(w.theme_button)
        self.assertEqual(C.name, "light")
        self.assertEqual(quick.cget("bg"), C.CARD_ELEVATED)
        self.assertEqual(second.cget("bg"), C.CARD_ELEVATED)
        self.assertEqual(quick.winfo_manager(), "place")
        self.press(w.theme_button)
        self.assertEqual((C.name, quick.cget("bg")), ("dark", C.CARD_ELEVATED))
        self.press(w.overlay_button)
        self.assertFalse(quick.winfo_manager())
        self.press(first)
        self.key("Escape")
        self.press(done_first)
        self.key("Escape")
        self.click(card, "关闭")
        self.assertFalse(card.winfo_manager())
        self.click(top, "⌨")
        self.click(quick, "✕")
        self.assertFalse(quick.winfo_manager())

        tip = self.pills(top, "💾")[0]
        self.dispatch(tip, "<Enter>")
        self.assertIsNotNone(tip.tip_job)
        tip.after_cancel(tip.tip_job)
        tip.show_tip()
        self.assertEqual(tip.tip_label.cget("bg"), C.FIELD)
        w.toggle_theme()
        self.assertEqual(tip.tip_label.cget("bg"), C.FIELD)
        w.toggle_theme()
        self.press(tip)
        self.assertIsNone(tip.tip_label)
        self.dispatch(tip, "<Enter>")
        self.dispatch(tip, "<Leave>")
        self.assertIsNone(tip.tip_job)
        tip.show_tip()
        label = tip.tip_label
        tip.destroy()
        self.assertFalse(label.winfo_exists())

    def test_search_map_filter_toggles_hidden_gather_pins(self):
        w = self.win
        self.select(w.region_picker, REGION)
        ore = Point("ore", "星辉矿", "采集物", POINT.x + 60, POINT.y)
        w.pois[REGION] = POIIndex([POINT, ore])
        w.store.data["filters"].update({"采集物": False, POINT.category: True})
        self.select(w.tab_bar, "search")
        w.query.set("星辉矿")
        w.refresh_search()
        visible = lambda zoom: w.visible_pins(REGION, (POINT.x, POINT.y), zoom, 400, 400, POINT)[0]
        self.assertEqual(visible(1), [POINT])
        w.dirty_layers = False
        self.press(w.search_map_filter)
        self.assertTrue(w.dirty_layers)
        self.assertEqual(visible(1), [ore])
        self.assertEqual(visible(.2), [ore])  # 搜索筛选缩小时仍显示
        self.assertEqual(w.search_count.cget("text"), "共 1 项")
        self.press(w.search_map_filter)
        self.assertEqual(visible(1), [POINT])
        self.press(w.search_map_filter)
        w.query.set("")
        w.refresh_search()
        self.assertEqual(visible(1), [POINT])
        self.assertFalse(w.search_map_only)
        self.assertEqual(w.search_map_filter.winfo_manager(), "pack")
        self.assertFalse(w.search_map_filter.enabled)

    def test_sidebar_completion(self):
        w = self.win
        self.load_point()
        self.locate()
        self.select(w.tab_bar, "layers")
        w.rebuild_filters()
        index = next(i for i, row in enumerate(w.filters.rows) if row.category == POINT.category)
        initial = w.filters.rows[index].toggle
        w.filters.selected = index
        w.filters.activate()
        self.assertEqual(w.store.data["filters"][POINT.category], not initial)
        w.rebuild_filters()
        w.filters.selected = index
        w.filters.activate()
        self.assertEqual(w.store.data["filters"][POINT.category], initial)
        if not initial:
            w.rebuild_filters()
            w.filters.selected = index
            w.filters.activate()
        self.press(w.hide_done_button)
        self.assertTrue(w.hide_done.get())
        self.press(w.hide_done_button)
        self.assertFalse(w.hide_done.get())
        self.select(w.tab_bar, "search")
        w.search_entry.insert(0, POINT.name[:2])
        w.refresh_search()  # 第 48 轮：输入防抖 150 ms，测试里直接刷新
        self.assertEqual(w.search_list.points, [POINT])
        self.dispatch(w.search_entry, "<Return>")
        self.assertEqual(w.selected, POINT)
        self.assertEqual(w.center, (POINT.x, POINT.y))
        self.assertEqual(self.dispatch(self.root, "<space>", target=w.canvas), "break")
        self.assertIn(POINT.id, w.done)
        self.press(w.undo_button)
        self.assertNotIn(POINT.id, w.done)
        self.press(w.done_button)
        self.assertIn(POINT.id, w.done)
        self.press(w.undo_button)
        self.press(w.center_button)

        self.select(w.tab_bar, "nearby")
        with patch.object(w.nearby_tab, "winfo_viewable", return_value=True):
            w.refresh_nearby()
        self.assertEqual(w.nearby_list.points, [POINT])
        w.nearby_list.selected = 0
        w.nearby_list.activate()
        self.assertEqual(w.selected, POINT)
        w.done_hotkey.events.put("toggle")
        self.emit()
        self.assertIn(POINT.id, w.done)
        self.assertIn(POINT.name, w.done_feedback.get())
        w.done_hotkey.events.put("toggle")
        self.emit()
        self.assertNotIn(POINT.id, w.done)

        self.select(w.tab_bar, "markers")
        self.press(w.add_marker_button)
        self.click(w.editor, "取消")
        self.assertIsNone(w.editing)
        self.press(w.add_marker_button)
        w.marker_name.set("测试标记")
        self.click(w.editor, "保存")
        self.assertEqual(w.selected.name, "测试标记")
        self.press(w.rename_button)
        w.marker_name.set("新名称")
        self.click(w.editor, "保存")
        self.assertEqual(w.store.markers(REGION)[0]["name"], "新名称")
        self.press(w.delete_button)
        self.assertFalse(w.store.markers(REGION))

    def test_drawing_route_limit_and_map_tooltip(self):
        w = self.win
        c = w.canvas
        self.root.after_cancel(w.poll_timer)
        self.root.geometry("1100x760+4000+0")
        self.root.deiconify()
        self.flush_geometry()
        self.locate()
        start = SimpleNamespace(x=12, y=40)
        finish = SimpleNamespace(x=65, y=40)

        def stroke():
            w.press(start)
            w.drag(finish)
            w.release(finish)

        self.press(w.draw_button)
        swatch, color = w.swatches[1]
        self.dispatch(swatch, "<Button-1>", x=10, y=10)
        self.assertEqual(w.pen_color, color)
        stroke()
        self.assertEqual(len(w.drawings()), 1)
        self.click(w.draw_palette, "↶ 撤销")
        self.assertFalse(w.drawings())
        stroke()
        w.draw_drawings(lambda x, y: ui.screen_point(x, y, w.center, w.view_zoom(),
                                                     c.winfo_width(), c.winfo_height()))
        self.press(w.eraser_button)
        w.press(SimpleNamespace(x=35, y=40))
        self.assertFalse(w.drawings())
        self.press(w.eraser_button)
        stroke()
        white, white_color = w.swatches[-1]
        self.dispatch(white, "<Button-1>", x=10, y=10)
        stroke()
        w.draw_drawings(lambda x, y: ui.screen_point(x, y, w.center, w.view_zoom(),
                                                     c.winfo_width(), c.winfo_height()))
        line = w.drawing_items[w.drawings()[-1]["id"]][1]
        for _ in range(2):
            self.press(w.theme_button)
            self.assertEqual(white.itemcget("fixed-color", "fill"), white_color)
            self.assertEqual(c.itemcget(line, "fill"), white_color)
        self.click(w.draw_palette, "清空本图")
        self.assertFalse(w.drawings())
        with patch.object(ui, "MAX_STROKES", 0):
            stroke()
        self.assertEqual(w.status.get(), ROUTE_LIMIT_NOTICE)
        self.assertFalse(w.drawings())
        self.click(w.draw_palette, "完成")
        self.assertIsNone(w.draw_mode)
        item = c.create_rectangle(2, 35, 25, 65, fill=C.ACCENT)
        w.pin_items[item] = POINT
        hover = SimpleNamespace(x=4, y=40)
        w.hover(hover)
        self.assertEqual(c.itemcget(w.tooltip, "state"), "normal")
        w.press(hover)
        self.assertEqual(c.itemcget(w.tooltip, "state"), "hidden")
        w.hover(hover)
        self.dispatch(c, "<Leave>")
        self.assertEqual(c.itemcget(w.tooltip, "state"), "hidden")
        w.release(hover)
        self.assertEqual(w.selected, POINT)

    def test_save_migration_loading_and_shutdown(self):
        w = self.win
        top = w.sidebar_button.master
        export = self.temp / "export.json"
        self.click(top, "💾")
        card = w.quick_cards["save"]
        with patch.object(filedialog, "asksaveasfilename", return_value=str(export)):
            self.click(card, "⇩ 导出进度")
        self.assertTrue(export.is_file())
        self.click(top, "💾")
        with patch.object(filedialog, "askopenfilename", return_value=str(export)):
            self.click(card, "⇧ 导入进度文件")
        self.assertIn("已导入进度", w.status.get())
        self.click(top, "💾")
        self.click(card, "✕")
        self.assertFalse(card.winfo_manager())

        old = self.temp / "installs" / "old"
        old.mkdir()
        (old / "app.py").touch()
        previous = UserStore(old / "data" / "user.json")
        previous.data["theme"] = "light"
        previous.data["sweep"]["mount_radius"] = 140
        previous.set_done(REGION, "old-point", True)
        previous.save()
        for action in ("不用了", "导入"):
            self.click(top, "💾")
            self.click(card, "从旧版本导入")
            self.emit()
            self.assertIsNotNone(w.migration_card)
            self.assertEqual(w.migration_card.winfo_manager(), "place")
            for _ in range(2):
                self.press(w.theme_button)
                self.assertEqual(w.migration_card.cget("bg"), C.CARD_ELEVATED)
            self.click(w.migration_card, action)
            self.assertIsNone(w.migration_card)
            self.assertTrue(config.load()["migration_handled"])
        self.assertIn("old-point", w.store.done(REGION))
        self.assertEqual(w.sweep_radii["mount_radius"].cget("text"), "骑乘 140米")
        self.assertEqual(C.name, "light")
        self.emit(("loading", "正在准备地图"))
        self.assertEqual(w.loading_card.winfo_manager(), "place")
        self.assertFalse(w.loading_retry.winfo_manager())
        self.emit(("loading", "地图文件读取失败：测试"))
        self.press(w.loading_retry)
        self.assertTrue(self.worker.map_retry.is_set())
        self.emit(("loading", None))
        self.assertFalse(w.loading_card.winfo_manager())

        w.request_draw()
        pending = (w.poll_timer, w.draw_timer, w.save_pending, w.migration_notice_timer, w.hotkey_hint_timer)
        self.assertTrue(all(pending))
        w.close()
        self.closed = True
        self.assertTrue(self.worker.stop.is_set())
        self.assertTrue(config.PATH.is_file())
        self.assertTrue(set(pending).isdisjoint(self.root.tk.splitlist(self.root.tk.call("after", "info"))))

    def test_worker_queue_lan_assets_and_overlay_update(self):
        w = self.win
        self.load_point()
        self.locate()
        self.press(w.lan_button)
        self.emit()
        server = w.lan
        self.assertTrue(w.store.data["lan"]["enabled"])
        server.publish_state.assert_called()
        self.assertEqual(server.publish_state.call_args.args[0]["x"], FIX.x)
        self.assertEqual(w.lan_card.winfo_manager(), "place")
        qr = next(child for row in w.lan_links.winfo_children() for child in row.winfo_children()
                  if isinstance(child, tk.Canvas) and not isinstance(child, widgets.Pill))
        for _ in range(2):
            self.press(w.theme_button)
            self.assertEqual(qr.winfo_rgb(qr.cget("bg")), (65535,) * 3)
        self.click(w.lan_card, "关闭")
        self.press(w.lan_link_button)
        with patch.object(w.root, "clipboard_clear"), patch.object(w.root, "clipboard_append") as clipboard:
            self.click(w.lan_card, "复制链接")
        clipboard.assert_called_once_with(server.urls()[0])
        server.actions.put((REGION, POINT.id, True))
        self.emit()
        self.assertIn(POINT.id, w.done)

        missing = {"tiles": {}, "poi": {"missing": 1}}
        self.emit(("assets_missing", missing))
        self.assertEqual(w.assets_card.winfo_manager(), "place")
        self.press(w.assets_later)
        self.assertFalse(w.assets_card.winfo_manager())
        self.press(w.assets_offer)
        self.press(w.assets_readme)
        ui.webbrowser.open.assert_called_once_with(ui.ASSETS_README)
        self.press(w.assets_download)
        self.assertTrue(self.worker.asset_started)
        self.emit(("assets_progress", (1, 2, "点位")))
        self.assertIn("1/2", w.assets_note.cget("text"))
        self.press(w.assets_cancel)
        self.assertTrue(self.worker.asset_stop.is_set())
        self.emit(("assets_error", "已取消下载"))
        self.assertEqual(w.assets_download.label, "重试")
        self.press(w.assets_download)
        self.assertTrue(w.assets_busy)

        snapshot = (42, (0, 0, 1280, 720), (12, 12, 220, 220))
        ov = w.overlay
        self.press(w.overlay_button)
        with patch.object(overlay.capture, "window_client", return_value=snapshot[1]) as client, \
             patch.object(overlay.capture, "foreground", return_value=42), \
             patch.object(ov, "prepare_to_show"), patch.object(ov, "draw") as draw, \
             patch.object(ov, "draw_chrome"), patch.object(ov, "draw_toast"), \
             patch.multiple(ov, create=True, hwnd=99, window=Mock(), position=Mock(return_value=True),
                            set_affinity=Mock(return_value=True), apply_opacity=Mock()):
            self.emit(("roi", snapshot), ("maps", {}), ("assets_ready", None),
                      ("frame", (w.generation, FIX, "已定位", 4, 5, 90)))
            client.assert_called_with(42)
            draw.assert_called()
            self.assertEqual(w.overlay_snapshot, snapshot)
            self.assertEqual(ov.last_fix, (REGION, (FIX.x, FIX.y), 18))
            self.assertTrue(ov.shown)
        self.assertGreater(w.overlay_revision, 0)
        self.assertFalse(w.assets_busy)
        self.assertFalse(w.assets_card.winfo_manager())
        self.assertEqual(w.assets_download.label, "下载素材")
        server.refresh_tiles.assert_called()
        server.refresh_icons.assert_called()
        self.press(w.lan_button)
        self.assertTrue(server.stopped)
        self.assertFalse(w.store.data["lan"]["enabled"])

    @unittest.skipUnless(all(path.is_file() for level in mapdata.LEVELS
                             for path in mapdata.cache_paths(CACHE, REGION, level)),
                         "缺少只读地图缓存")
    def test_read_only_map_and_render(self):
        w = self.win
        data = mapdata.MapData.__new__(mapdata.MapData)
        data.region, data.cache = REGION, CACHE
        data.tiles = self.temp / "no-source-tiles"
        data._load_cache()
        self.locate()
        self.emit(("maps", {REGION: data}))
        self.assertIs(w.maps[REGION], data)
        with patch.object(w.canvas, "winfo_width", return_value=320), \
             patch.object(w.canvas, "winfo_height", return_value=240):
            w.draw()
        self.assertTrue(w.canvas.itemcget(w.map_item, "image"))
