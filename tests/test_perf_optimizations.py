from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np

import app
from bsm import automark, capture, config, explore, kibo_catch, locator, migrate, minimap_done as md, mount, overlay, special_kibo, sweep, ui, widgets
from bsm.locator import Fix
from bsm.poi import POIIndex, Point
from bsm.store import UserStore, overlay_defaults
from bsm.theme import C, set_palette
from tests import test_minimap_done as tmd


class _FakeOverlayMap:
    def __init__(self, bgr):
        self.display = {2: bgr}


class OverlayPerformanceTests(unittest.TestCase):
    def test_draw_toast_skips_redundant_itemconfigure_when_idle_or_unchanged(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(lambda: root.winfo_exists() and root.destroy())

        ow = overlay.OverlayWindow(root, {**overlay_defaults(), "enabled": True}, Mock())
        ow.window = tk.Toplevel(root)
        ow.window.withdraw()
        ow.canvas = tk.Canvas(ow.window, width=280, height=280, highlightthickness=0)
        ow.canvas.pack()
        ow.toast_bg = ow.canvas.create_rectangle(0, 0, 0, 0, width=0, state="hidden")
        ow.toast_text = ow.canvas.create_text(0, 0, justify="center", state="hidden")
        ow.toast_key = None
        ow.shown = True

        with patch.object(ow.canvas, "itemconfigure", wraps=ow.canvas.itemconfigure) as itemcfg:
            # 1. 空闲无 toast 时连续调用多帧：零次 itemconfigure，避免 25Hz DWM 空刷
            for step in range(5):
                ow.draw_toast(1.0 + step * 0.04, 280, 280)
            self.assertEqual(itemcfg.call_count, 0)

            # 2. 显示同一条 toast：仅首帧配置 1 次（text + bg 共 2 次调用），后续帧零调用
            ow.show_toast("✓ 已标记：森林宝箱", 5.0)
            ow.draw_toast(2.0, 280, 280)
            self.assertEqual(itemcfg.call_count, 2)
            for step in range(1, 6):
                ow.draw_toast(2.0 + step * 0.04, 280, 280)
            self.assertEqual(itemcfg.call_count, 2)

            # 3. 过期瞬间仅隐藏 1 次（bg + text 共 2 次调用），后续继续保持零调用
            ow.draw_toast(5.1, 280, 280)
            self.assertEqual(itemcfg.call_count, 4)
            for step in range(5):
                ow.draw_toast(5.2 + step * 0.04, 280, 280)
            self.assertEqual(itemcfg.call_count, 4)

    def test_overlay_margin_pan_cache_quantization_and_draw_interval(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(lambda: root.winfo_exists() and root.destroy())

        grass = tmd._make_lush_grass_map(seed=71)
        disp2 = cv2.resize(grass.levels[2][0], (2048, 2048))
        fake_map = _FakeOverlayMap(disp2)
        points = [Point("p1", "宝箱一", "宝箱", 1020.0, 1010.0)]

        ow = overlay.OverlayWindow(root, {**overlay_defaults(), "enabled": True, "zoom": 1.0}, Mock())
        ow.window = tk.Toplevel(root)
        ow.window.withdraw()
        ow.canvas = tk.Canvas(ow.window, width=260, height=260, highlightthickness=0)
        ow.canvas.pack()
        ow.map_item = ow.canvas.create_image(0, 0, anchor="nw")
        pins_mock = Mock(return_value=(points, set()))

        with patch.object(overlay, "viewport_image", wraps=overlay.viewport_image) as vp_mock:
            # Upload the buffered image once, then move it beneath the marker.
            ow.last_fix = ("xysg", (1000.0, 1000.0), 4)
            ow.draw(10.0, 260, 260, False, {"xysg": fake_map}, pins_mock, 1)
            self.assertEqual(vp_mock.call_count, 1)
            self.assertEqual(pins_mock.call_count, 1)
            self.assertAlmostEqual(ow.next_draw, 10 + overlay.OVERLAY_FRAME_INTERVAL)
            self.assertEqual(ow.base.size, (260 + 2 * overlay.OVERLAY_MARGIN, 260 + 2 * overlay.OVERLAY_MARGIN))
            first_photo = ow.photo

            # 亚像素微抖（round(x * zoom) 仍为 1000）：即使过了 next_draw 也直接跳过重绘
            ow.last_fix = ("xysg", (1000.38, 999.62), 4)
            ow.draw(10.30, 260, 260, False, {"xysg": fake_map}, pins_mock, 1)
            self.assertIs(ow.photo, first_photo)
            self.assertEqual(vp_mock.call_count, 1)
            self.assertEqual(pins_mock.call_count, 1)

            ow.last_fix = ("xysg", (1040.0, 970.0), 5)
            ow.draw(10.34, 260, 260, False, {"xysg": fake_map}, pins_mock, 1)
            self.assertIs(ow.photo, first_photo)
            self.assertEqual(ow.canvas.coords(ow.map_item),
                             [-overlay.OVERLAY_MARGIN-40, -overlay.OVERLAY_MARGIN+30])
            self.assertEqual(ow.canvas.coords(ow.player_item), [130, 130])
            self.assertEqual(vp_mock.call_count, 1)
            self.assertEqual(pins_mock.call_count, 1)

            beyond = 1000 + overlay.OVERLAY_MARGIN + 8
            ow.last_fix = ("xysg", (beyond, 1000.0), 5)
            ow.draw(10.38, 260, 260, False, {"xysg": fake_map}, pins_mock, 1)
            self.assertEqual(ow.base_qpos, (beyond, 1000))
            self.assertEqual(vp_mock.call_count, 2)
            self.assertIsNot(ow.photo, first_photo)
            ow.draw(10.39, 260, 260, False, {"xysg": fake_map}, pins_mock, 2)
            self.assertEqual(vp_mock.call_count, 3)
            ow.draw(10.40, 260, 260, True, {"xysg": fake_map}, pins_mock, 2)
            self.assertEqual(ow.canvas.itemcget(ow.player_item, "state"), "hidden")
            ow.draw(10.41, 260, 260, False, {"xysg": fake_map}, pins_mock, 2)
            self.assertEqual(ow.canvas.itemcget(ow.player_item, "state"), "normal")
            self.assertEqual(vp_mock.call_count, 3)

    def test_only_moving_or_dragged_overlay_schedules_fast_ticks(self):
        win = ui.MapWindow.__new__(ui.MapWindow)
        win.root, win.overlay = Mock(), Mock()
        win.overlay_timer = None
        win.overlay.shown, win.overlay.drag, win.overlay.motion = True, None, None
        win.overlay.rect = (10, 10, 240, 240)
        win.fix, win.maps, win.overlay_revision = None, {}, 0
        win.schedule_overlay_tick()
        win.root.after.assert_not_called()
        win.overlay.motion = (1, .15, (100, 200), 0)
        win.schedule_overlay_tick()
        win.schedule_overlay_tick()
        win.root.after.assert_called_once()
        win.overlay.draw.side_effect = lambda *a: setattr(win.overlay, "motion", None)
        win.overlay_tick()
        win.overlay.draw.assert_called_once()
        win.overlay.update.assert_not_called()
        self.assertIsNone(win.overlay_timer)
        win.overlay.drag = (0, 0, 240, 240, False)
        win.schedule_overlay_tick()
        win.root.after.assert_called_with(16, win.overlay_tick)
        win.publish_auto_done_options = Mock()
        win.overlay.move_drag.side_effect = lambda _: setattr(win.overlay, "drag", None)
        win.overlay_tick()
        win.overlay.move_drag.assert_called_once()
        win.overlay.update.assert_not_called()
        win.publish_auto_done_options.assert_called_once()
        win.overlay.shown = False
        win.overlay_tick()
        self.assertIsNone(win.overlay_timer)
        win.overlay.draw.assert_called_once()

    def test_overlay_coverage_update_reuses_static_layers_and_stays_pixel_exact(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(lambda: root.winfo_exists() and root.destroy())

        rng = np.random.default_rng(73)
        disp2 = rng.integers(40, 180, size=(2048, 2048, 3), dtype=np.uint8)
        fake_map = _FakeOverlayMap(disp2)
        points = [
            Point("p1", "宝箱一", "宝箱", 1015.0, 1005.0),
            Point("p2", "奇波一", "可捕捉奇波", 1045.0, 1020.0),
        ]
        preset = {
            "strokes": [{
                "color": "#5CC8FF",
                "label": "1",
                "points": [(940.0, 960.0), (1020.0, 1000.0), (1090.0, 1040.0)],
            }]
        }

        ow = overlay.OverlayWindow(root, {**overlay_defaults(), "enabled": True, "zoom": 0.5}, Mock())
        ow.window = tk.Toplevel(root)
        ow.window.withdraw()
        ow.canvas = tk.Canvas(ow.window, width=260, height=260, highlightthickness=0)
        ow.canvas.pack()
        ow.map_item = ow.canvas.create_image(0, 0, anchor="nw")
        ow.presets = lambda reg: (preset,)

        grid = explore.ExploreGrid()
        cov_state = [1, True]
        ow.coverage = lambda reg: (cov_state[0], grid.cells if cov_state[1] else None)
        pins_mock = Mock(return_value=(points, set()))

        with (patch.object(overlay, "viewport_image", wraps=overlay.viewport_image) as vp_mock,
              patch.object(ow.preset_viewport, "composite", wraps=ow.preset_viewport.composite) as preset_mock):
            ow.last_fix = ("fls", (1000.0, 1000.0), 4)
            ow.draw(1.0, 260, 260, False, {"fls": fake_map}, pins_mock, 1)
            first_photo = ow.photo
            self.assertEqual(vp_mock.call_count, 1)
            self.assertEqual(pins_mock.call_count, 1)
            self.assertEqual(preset_mock.call_count, 1)

            # 在缓冲区内连续经过未扫区域并刷新覆盖层：零次底图/预设/点位重绘，复用同一 PhotoImage
            for step in range(1, 6):
                px = 1000.0 + step * 24.0
                grid.mark(px, 1000.0 + step * 8.0, 140.0)
                cov_state[0] += 1
                ow.last_fix = ("fls", (px, 1000.0 + step * 8.0), 4)
                ow.draw(1.0 + step * 0.25, 260, 260, False, {"fls": fake_map}, pins_mock, 1)
                self.assertIs(ow.photo, first_photo)
                self.assertEqual(vp_mock.call_count, 1)
                self.assertEqual(pins_mock.call_count, 1)
                self.assertEqual(preset_mock.call_count, 1)

            # 平滑移动动画期间（now < next_draw）仅覆盖版本变化不打断 30ms 动画节拍
            ow.motion = (2.94, 0.16, (1100.0, 1030.0), 4)
            ow.next_draw = 3.0
            grid.mark(1140.0, 1040.0, 140.0)
            cov_state[0] += 1
            prev_key = ow.draw_key
            ow.draw(2.98, 260, 260, False, {"fls": fake_map}, pins_mock, 1)
            self.assertEqual(ow.draw_key, prev_key)
            # 到达下一动画帧时一并应用覆盖层，仍不重建静态层
            ow.draw(3.01, 260, 260, False, {"fls": fake_map}, pins_mock, 1)
            self.assertNotEqual(ow.draw_key, prev_key)
            self.assertEqual(vp_mock.call_count, 1)

            # 局部脏区增量更新后的像素必须与完整重建逐像素一致
            incremental_arr = np.array(ow.base, dtype=np.int16)

            # 关闭再重新开启「显示已扫区域」：仍复用静态层并准确恢复/还原覆盖着色
            ow.motion = None
            cov_state[1] = False
            cov_state[0] += 1
            ow.draw(3.5, 260, 260, False, {"fls": fake_map}, pins_mock, 1)
            self.assertEqual(vp_mock.call_count, 1)
            self.assertIsNone(ow._cov_mask)

            cov_state[1] = True
            cov_state[0] += 1
            ow.draw(3.8, 260, 260, False, {"fls": fake_map}, pins_mock, 1)
            self.assertEqual(vp_mock.call_count, 1)
            self.assertIsNotNone(ow._cov_mask)

        ref = overlay.OverlayWindow(root, {**overlay_defaults(), "enabled": True, "zoom": 0.5}, Mock())
        ref.window = ow.window
        ref.canvas = ow.canvas
        ref.map_item = ow.canvas.create_image(0, 0, anchor="nw")
        ref.presets = ow.presets
        ref.coverage = ow.coverage
        ref.last_fix = ("fls", (1000.0, 1000.0), 4)
        ref.draw(5.0, 260, 260, False, {"fls": fake_map}, pins_mock, 1)
        ref_arr = np.array(ref.base, dtype=np.int16)
        self.assertEqual(int(np.abs(incremental_arr - ref_arr).max()), 0)
        self.assertEqual(int(np.abs(np.array(ow.base, dtype=np.int16) - ref_arr).max()), 0)


class MainPanTests(unittest.TestCase):
    def test_dense_pan_reuses_tiles_preserves_hit_order_and_invalidates(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        w = ui.MapWindow.__new__(ui.MapWindow)
        w.root, w.canvas = root, tk.Canvas(root)
        w.map_item = w.canvas.create_image(0, 0, anchor="nw")
        w.ring = w.canvas.create_oval(0, 0, 0, 0)
        w.region, w.center = "fls", (960, 960)
        w.pin_items, w.drawing_items, w.map_cache, w.map_view = {}, {}, None, None
        w.selected = Point("chosen", "选中", "宝箱", 960, 960)
        points = [Point(str((x, y)), "宝箱", "宝箱", x, y)
                  for x in range(192, 1800, 24) for y in range(288, 1728, 24)]
        index = POIIndex([*points, w.selected])
        w.pois = {"fls": index}
        w.pin_style = lambda: ui.LEGACY_PIN_STYLE
        w.extra_points = lambda region: ()
        w.search_allowed_ids = None
        w.store = SimpleNamespace(data={"filters": {}}, done=lambda region: set())
        w.hide_done = Mock(get=Mock(return_value=False))
        w.visible_catches = Mock(return_value=[])
        w.explore_view = Mock(return_value=(None, None))
        w.uncovered_view = Mock(return_value=())
        w.spawn_view = Mock(return_value=(None, None))
        w.shown_presets = Mock(return_value=[])
        w.drawings = Mock(return_value=[])
        w.region_layers = lambda: (False, False, False)
        w.maps, w.spawn_cache = {}, None
        w.dirty_layers = w.drawings_dirty = True
        with patch.object(index, "visible", wraps=index.visible) as visible:
            w.draw_tiles(960, 720, 1, ())
            calls = visible.call_count
            self.assertEqual(w.hit(SimpleNamespace(x=480, y=360)), w.selected)
            self.assertEqual(w.hit(SimpleNamespace(x=912, y=360)).x, 1392)
            w.dirty_layers = w.drawings_dirty = False
            w.center = (986, 968)
            w.draw_tiles(960, 720, 1, ())
            self.assertLessEqual(visible.call_count, calls + 1)  # one tile of lookahead
            self.assertEqual(w.hit(SimpleNamespace(x=454, y=352)), w.selected)
            self.assertEqual(w.canvas.coords(w.ring), [441, 339, 467, 365])
            w.visible_catches.assert_called_once()
            w.center = (1360, 968)
            w.draw_tiles(960, 720, 1, ())
            self.assertLess(visible.call_count, 2 * calls)
            self.assertEqual(w.hit(SimpleNamespace(x=80, y=352)), w.selected)
            self.assertEqual(w.hit(SimpleNamespace(x=880, y=352)).x, 1752)
            w.search_allowed_ids = set()
            w.dirty_layers = True
            w.draw_tiles(960, 720, 1, ())
            self.assertIsNone(w.hit(SimpleNamespace(x=80, y=352)))
            self.assertEqual(w.canvas.itemcget(w.ring, "state"), "hidden")

    def test_sweep_coverage_only_avoids_overlay_revision_bump_and_invalidates_local_tiles(self):
        root = tk.Tk()
        root.withdraw()
        self.addCleanup(root.destroy)
        w = ui.MapWindow.__new__(ui.MapWindow)
        w.root, w.canvas = root, tk.Canvas(root)
        w.map_item = w.canvas.create_image(0, 0, anchor="nw")
        w.ring = w.canvas.create_oval(0, 0, 0, 0)
        w.region, w.center = "fls", (960, 960)
        w.pin_items, w.drawing_items, w.map_cache, w.map_view = {}, {}, None, None
        w.selected = None
        w.pois = {"fls": POIIndex([])}
        w.pin_style = lambda: ui.LEGACY_PIN_STYLE
        w.extra_points = lambda region: ()
        w.search_allowed_ids = None
        w.store = SimpleNamespace(data={"filters": {}}, done=lambda region: set())
        w.hide_done = Mock(get=Mock(return_value=False))
        w.visible_catches = Mock(return_value=[])
        w.uncovered_view = Mock(return_value=())
        w.spawn_view = Mock(return_value=(None, None))
        w.shown_presets = Mock(return_value=[])
        w.drawings = Mock(return_value=[])
        w.region_layers = lambda: (False, False, False)
        w.maps, w.spawn_cache = {}, None
        w.sweep = sweep.SweepTracker(enabled=True, visible=True)
        w.explore_view = lambda reg: (w.sweep.version, w.sweep.grid(reg).cells if (w.sweep.visible and w.sweep.grid(reg).cells.any()) else None)
        w.sweep_lan_key = "cached"
        w.overlay_revision = 5
        w.dirty_layers = w.drawings_dirty = True
        w.schedule_save = Mock()
        w.request_draw = Mock()
        w.sweep_list_next = 99

        # 初始渲染生成整个视口瓦片
        layer_key0 = (w.sweep.version, False, None, C.name, (False, False, False))
        w.draw_tiles(960, 720, 1, layer_key0)
        w.dirty_layers = w.drawings_dirty = False
        before_photos = {pos: pair[0] for pos, pair in w.map_view.tiles.items()}
        self.assertGreaterEqual(len(before_photos), 6)

        # 仅覆盖层变化（未扫区域新增记录）：不递增 overlay_revision，也不设置 dirty_layers
        self.assertTrue(w.sweep.record("fls", 560.0, 680.0, mono=10.0, mounted=False))
        w.sweep_changed(save=False, coverage_only=True)
        self.assertEqual(w.overlay_revision, 5)
        self.assertFalse(w.dirty_layers)

        # 主地图重绘时仅刷新受新增覆盖圆影响的局部瓦片，远处瓦片保持缓存复用
        layer_key1 = (w.sweep.version, False, None, C.name, (False, False, False))
        w.draw_tiles(960, 720, 1, layer_key1)
        after_photos = {pos: pair[0] for pos, pair in w.map_view.tiles.items()}
        reused = [pos for pos in before_photos if pos in after_photos and after_photos[pos] is before_photos[pos]]
        refreshed = [pos for pos in before_photos if pos in after_photos and after_photos[pos] is not before_photos[pos]]
        self.assertGreater(len(refreshed), 0)
        self.assertGreater(len(reused), 0)

        # 关闭「显示已扫区域」后，新增覆盖不再触发任何主地图瓦片刷新
        w.sweep.set_visible(False)
        w.dirty_layers = True
        layer_key2 = (w.sweep.version, False, None, C.name, (False, False, False))
        w.draw_tiles(960, 720, 1, layer_key2)
        w.dirty_layers = False
        hidden_photos = {pos: pair[0] for pos, pair in w.map_view.tiles.items()}
        self.assertTrue(w.sweep.record("fls", 960.0, 960.0, mono=11.0, mounted=False))
        w.sweep_changed(save=False, coverage_only=True)
        layer_key3 = (w.sweep.version, False, None, C.name, (False, False, False))
        w.draw_tiles(960, 720, 1, layer_key3)
        for pos, photo in hidden_photos.items():
            self.assertIs(w.map_view.tiles[pos][0], photo)

        # 非 coverage_only 更新（如抓捕记录/清空）仍正常递增 overlay_revision
        w.sweep_changed()
        self.assertEqual(w.overlay_revision, 6)
        self.assertTrue(w.dirty_layers)

    def test_wheel_zoom_uses_preview_without_rebuilding_tiles_and_settles_cleanly(self):
        from bsm.render import preset_route_layer

        root = tk.Tk()
        root.withdraw()
        self.addCleanup(lambda: root.winfo_exists() and root.destroy())

        w = ui.MapWindow.__new__(ui.MapWindow)
        w.root = root
        w.canvas = tk.Canvas(root, width=640, height=480)
        w.canvas.pack()
        root.update_idletasks()
        w.map_item = w.canvas.create_image(0, 0, anchor="nw")
        w.ring = w.canvas.create_oval(0, 0, 0, 0)
        w.done_ring = w.canvas.create_oval(0, 0, 0, 0, state="hidden")
        w.player = w.canvas.create_image(0, 0, state="hidden")
        w.scale_item = w.canvas.create_image(0, 0, anchor="sw", tags="scale")
        w.tooltip_box = w.canvas.create_rectangle(0, 0, 0, 0, state="hidden")
        w.tooltip = w.canvas.create_text(0, 0, state="hidden")
        w.scale_key = w.scale_photo = None
        w.player_photos = {}
        w.done_flash = None
        w.fix = w.heading = None
        w.follow = False
        w.preview_zoom = 0.5
        w.zoom = 0.5
        w.region, w.center = "fls", (1000.0, 1000.0)
        w.current_tab = "layers"
        w.draw_mode = None
        w.draw_pending = w.draw_deferred = False
        w.draw_timer = w.zoom_settle_timer = None
        w.pin_items, w.drawing_items, w.map_cache, w.map_view = {}, {}, None, None
        w.marker_view = w.sweep_draw_key = None
        w.trail = []
        w.draw_trail = Mock()
        w.update_follow = Mock()
        w.hide_tooltip = Mock()
        target_pin = Point("z1", "中心宝箱", "宝箱", 1000.0, 1000.0)
        w.selected = target_pin
        w.pois = {"fls": POIIndex([target_pin])}
        w.pin_style = lambda: ui.LEGACY_PIN_STYLE
        w.extra_points = lambda region: ()
        w.search_allowed_ids = None
        w.store = SimpleNamespace(data={"filters": {}, "main_topmost": True}, done=lambda region: set())
        w.hide_done = Mock(get=Mock(return_value=False))
        w.visible_catches = Mock(return_value=[])
        w.explore_view = Mock(return_value=(None, None))
        w.uncovered_view = Mock(return_value=())
        w.spawn_view = Mock(return_value=(None, None))
        w.shown_presets = Mock(return_value=[])
        w.drawings = Mock(return_value=[])
        w.region_layers = lambda: (False, False, False)
        disp2 = np.full((2048, 2048, 3), 90, dtype=np.uint8)
        disp8 = np.full((512, 512, 3), 90, dtype=np.uint8)
        w.maps = {"fls": SimpleNamespace(display={2: disp2, 8: disp8})}
        w.spawn_cache = None
        w.sweep = sweep.SweepTracker(enabled=True, visible=False)
        w.dirty_layers = w.drawings_dirty = True

        # 1. 首帧正常构建瓦片
        with (patch.object(w.canvas, "winfo_width", return_value=640),
              patch.object(w.canvas, "winfo_height", return_value=480)):
            w.draw()
            self.assertGreater(len(w.map_view.tiles), 0)

            with patch.object(w, "draw_tiles", wraps=w.draw_tiles) as dt_spy:
                # 2. 连续滚轮放大 3 档 + 缩小 2 档：全部走缩放实时预览，0 次整屏瓦片重建
                for step in (1, 1, 1, -1, -1):
                    w.adjust_zoom(step, (320, 240))
                    w.draw()
                self.assertEqual(dt_spy.call_count, 0)
                self.assertTrue(w._zoom_preview)
                self.assertIsNotNone(w.zoom_settle_timer)

                # 3. 停滚落盘（或点击命中）时仅重建 1 次清晰瓦片，且命中坐标精确对齐新缩放
                hit_pin = w.hit(SimpleNamespace(x=320, y=240))
                self.assertEqual(dt_spy.call_count, 1)
                self.assertFalse(w._zoom_preview)
                self.assertIsNone(w.zoom_settle_timer)
                self.assertEqual(hit_pin, target_pin)

        # 4. 预设路线瓦片外裁剪：远离路线的瓦片直接返回 None，不分配空 RGBA 图层
        preset = {"strokes": [{"color": "#5CC8FF", "label": "1",
                               "points": [(200.0, 200.0), (260.0, 220.0)]}]}
        self.assertIsNone(preset_route_layer([preset], (4000.0, 4000.0), 1.0, 384, 384, allow_empty=True))
        self.assertIsNotNone(preset_route_layer([preset], (230.0, 210.0), 1.0, 384, 384, allow_empty=True))


class MainWindowOcclusionTests(unittest.TestCase):
    def test_non_topmost_occluded_window_defers_draw_and_resumes_immediately(self):
        with ExitStack() as stack:
            temp = Path(stack.enter_context(TemporaryDirectory())).resolve()
            install = temp / "install"
            install.mkdir(parents=True)
            stack.enter_context(patch.object(config, "PATH", install / "config.json"))

            def make_store():
                s = UserStore(install / "data" / "user.json")
                s.data["onboarding_done"] = True
                s.data["dismissed_announcement_version"] = ui.VERSION
                s.data["main_topmost"] = False
                return s

            stack.enter_context(patch.object(ui, "UserStore", make_store))
            stack.enter_context(patch.object(ui, "dark_title"))
            stack.enter_context(patch.object(migrate, "_user_folders", return_value=()))
            stack.callback(set_palette, C.name)
            stack.callback(widgets.set_scale, widgets.SCALE)

            root = tk.Tk()
            root.withdraw()
            stack.callback(lambda: root.winfo_exists() and root.destroy())

            worker = app.LiveWorker(5, "fls")
            hotkey = SimpleNamespace(events=app.SimpleQueue(), start=lambda *_: True, stop=lambda: None)
            win = ui.MapWindow(root, config.load(), worker, Mock(), hotkey, hotkey)
            if win.poll_timer is not None:
                root.after_cancel(win.poll_timer)
                win.poll_timer = None
            if win.draw_timer is not None:
                root.after_cancel(win.draw_timer)
                win.draw_timer = None
            win.draw_pending = False

            game_hwnd = 9001
            game_rect = (0, 0, 1920, 1080)
            fg_state = [game_hwnd]

            stack.enter_context(patch.object(ui, "foreground", side_effect=lambda: fg_state[0]))
            stack.enter_context(patch.object(ui, "window_rect", return_value=game_rect))
            stack.enter_context(patch.object(ui, "ancestor", return_value=1234))
            stack.enter_context(patch.object(root, "state", return_value="normal"))
            stack.enter_context(patch.object(root, "winfo_rootx", return_value=120))
            stack.enter_context(patch.object(root, "winfo_rooty", return_value=80))
            stack.enter_context(patch.object(root, "winfo_width", return_value=960))
            stack.enter_context(patch.object(root, "winfo_height", return_value=680))

            win.region_picker.set("fls")
            win.choose("fls")
            if win.draw_timer is not None:
                root.after_cancel(win.draw_timer)
                win.draw_timer = None
            win.draw_pending = False
            win.center = (1000.0, 1000.0)
            win.follow = True

            # 1. 前台全屏/无边框游戏完全覆盖非置顶主窗口：暂停 draw() 且跳过 dx*0.33 平滑插值直接对齐 fix
            fix1 = Fix("fls", 2400.0, 2600.0, 1.74, 0.88, 0.2)
            with patch.object(win, "draw", wraps=win.draw) as draw_spy:
                worker.events.put(("roi", (game_hwnd, game_rect, (20, 20, 220, 220))))
                worker.events.put(("frame", (win.generation, fix1, "已定位", 2.0, 5.0, 30.0)))
                win.poll()
                root.after_cancel(win.poll_timer)
                win.poll_timer = None
                root.update_idletasks()

                self.assertTrue(win.draw_deferred)
                self.assertEqual(win.center, (2400.0, 2600.0))
                self.assertFalse(win.draw_pending)

                # 继续在遮挡态下移动：依然零重绘调度且中心直接跳到新 fix
                fix2 = Fix("fls", 2520.0, 2680.0, 1.74, 0.88, 0.2)
                worker.events.put(("frame", (win.generation, fix2, "已定位", 2.0, 5.0, 45.0)))
                win.poll()
                root.after_cancel(win.poll_timer)
                win.poll_timer = None
                root.update_idletasks()
                self.assertTrue(win.draw_deferred)
                self.assertEqual(win.center, (2520.0, 2680.0))
                self.assertEqual(draw_spy.call_count, 0)

                # 2. 玩家切出游戏（主窗口恢复可见）：立即解除 draw_deferred 并触发重绘
                fg_state[0] = 1234
                win.poll()
                root.after_cancel(win.poll_timer)
                win.poll_timer = None
                root.update_idletasks()
                self.assertFalse(win.draw_deferred)
                self.assertGreaterEqual(draw_spy.call_count, 1)

                # 3. 再次被前台游戏遮挡后开启「主窗口置顶」：立即解除遮挡暂停并重绘
                fg_state[0] = game_hwnd
                win.poll()
                root.after_cancel(win.poll_timer)
                win.poll_timer = None
                self.assertTrue(win.draw_deferred)
                before_topmost = draw_spy.call_count
                win.toggle_topmost()
                root.update_idletasks()
                self.assertTrue(win.store.data["main_topmost"])
                self.assertFalse(win.draw_deferred)
                self.assertGreater(draw_spy.call_count, before_topmost)


class CaptureAndOcrReductionTests(unittest.TestCase):
    def test_sample_auto_30m_distance_gate_and_in_progress_continuation(self):
        cap = Mock()
        exp_crop = np.zeros((80, 220, 3), dtype=np.uint8)
        pickup_crop = np.zeros((160, 280, 3), dtype=np.uint8)
        cap.grab_client.side_effect = lambda region=None: exp_crop
        events = app.LiveEvents()
        sampler = app.SweepSampler(cap, events)
        sampler.ocr = Mock(unavailable=False)
        sampler.ocr.recognize.return_value = ""

        # 点位在 x=1000 + 200px (~114.6m > 30m) 远处：30m 距离门控直接跳过抓屏与 OCR
        far_book = Point("b1", "远方信件", "信件", 1200.0, 1000.0)
        self.assertIn("信件", automark.ALL_AUTO_CATEGORIES)
        sampler.auto_targets = {"xysg": md.RegionTargets([far_book])}
        snapshot = (10, (0, 0, 1920, 1080), (20, 20, 220, 220))
        fix_here = Fix("xysg", 1000.0, 1000.0, 1.74, 0.85, 0.2)

        sampler.sample_auto(1.0, snapshot, fix_here, 0, (True, None))
        self.assertEqual(cap.grab_client.call_count, 0)
        self.assertEqual(sampler.ocr.recognize.call_count, 0)

        # 走近到 20m 内（20m / 0.573 ≈ 34.9px <= 30m 门控）：立即恢复抓屏采样
        near_fix = Fix("xysg", 1175.0, 1000.0, 1.74, 0.85, 0.2)
        cap.grab_client.side_effect = [exp_crop, pickup_crop]
        sampler.sample_auto(1.5, snapshot, near_fix, 0, (True, None))
        self.assertEqual(cap.grab_client.call_count, 2)

        # 若已有进行中的经验弹窗事件（started 不为空），即使角色跑出 30m 外也继续采样结算
        cap.grab_client.reset_mock()
        cap.grab_client.side_effect = [exp_crop, pickup_crop]
        sampler.auto.started = 1.5
        sampler.auto_start_fix = near_fix
        sampler.next_exp = sampler.next_pickup = 0
        sampler.sample_auto(2.0, snapshot, fix_here, 0, (True, None))
        self.assertEqual(cap.grab_client.call_count, 2)

    def test_mount_interval_frame_diff_stroke_precheck_and_ui_gating(self):
        self.assertAlmostEqual(app.MOUNT_SAMPLE_INTERVAL, 0.65)

        cap = Mock(is_foreground=True, cloud=False)
        events = app.LiveEvents()
        sampler = app.SweepSampler(cap, events)
        sampler.reset_request = app.Event()

        # 构造一张仅在其中一个文字带画有亮字笔画、其余文字带全黑的右下角截图
        size = (1920, 1080)
        _, _, rw, rh = mount.mount_text_region(*size)
        view = np.zeros((rh, rw, 3), dtype=np.uint8)
        bands = list(mount.mount_text_bands(view, size[1]))
        self.assertGreaterEqual(len(bands), 2)
        # 仅在最后一条带写入高对比亮字笔画，前序空带应被 has_mount_text_strokes 拦截跳过
        cv2.putText(bands[-1], "Space", (8, max(16, bands[-1].shape[0] - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (245, 245, 245), 2)
        self.assertFalse(mount.has_mount_text_strokes(bands[0]))
        self.assertTrue(mount.has_mount_text_strokes(bands[-1]))
        cap.grab_client.return_value = view

        fix = Fix("xysg", 800.0, 800.0, 1.74, 0.85, 0.2)
        snapshot = (10, (0, 0, *size), (20, 20, 220, 220))

        with (patch.object(type(sampler.ocr), "unavailable", new_callable=lambda: property(lambda self: False)),
              patch.object(sampler.ocr, "recognize", return_value="退出骑乘") as ocr_mock):
            # 第 1 次采样 (t=1.0)：前序空带被笔画预检跳过，仅对含亮字带调 1 次 OCR 并进入稳定骑乘态
            sampler.sample(1.0, snapshot, fix, 0, recording=False)
            self.assertEqual(ocr_mock.call_count, 1)
            self.assertTrue(sampler.mount_reported)

            # t=1.30 (< 1.65)：被 0.65s 采样间隔节流，连 grab_client 都不调用
            cap.grab_client.reset_mock()
            sampler.sample(1.30, snapshot, fix, 0, recording=False)
            self.assertEqual(cap.grab_client.call_count, 0)

            # t=1.70 (>= 1.65)：画面未变化且已有稳定状态 -> 缩略图帧差直接命中，OCR 零调用！
            sampler.sample(1.70, snapshot, fix, 0, recording=False)
            self.assertEqual(cap.grab_client.call_count, 1)
            self.assertEqual(ocr_mock.call_count, 1)

            # mount_enabled=False 时常规采样完全跳过 sample_mount；但点击「重新识别」置位 reset_request 时仍立即强制采样
            sampler.mount_enabled = False
            cap.grab_client.reset_mock()
            sampler.sample(2.50, snapshot, fix, 0, recording=False)
            self.assertEqual(cap.grab_client.call_count, 0)

            sampler.reset_request.set()
            sampler.sample(2.55, snapshot, fix, 0, recording=False)
            self.assertEqual(cap.grab_client.call_count, 1)
            self.assertEqual(ocr_mock.call_count, 2)

        # 验证 MapWindow.sync_mount_worker 的按需启停规则
        dummy_worker = SimpleNamespace(mount_detect_enabled=True)
        dummy_win = SimpleNamespace(
            worker=dummy_worker,
            move_mode="auto",
            sweep=SimpleNamespace(enabled=False),
            current_tab="layers",
            mount_pending=False,
        )
        ui.MapWindow.sync_mount_worker(dummy_win)
        self.assertFalse(dummy_worker.mount_detect_enabled)

        dummy_win.current_tab = "sweep"
        ui.MapWindow.sync_mount_worker(dummy_win)
        self.assertTrue(dummy_worker.mount_detect_enabled)

        dummy_win.move_mode = "mount"
        ui.MapWindow.sync_mount_worker(dummy_win)
        self.assertFalse(dummy_worker.mount_detect_enabled)

    def test_winocr_reuses_persistent_event_loop_and_recovers_on_error_or_disable(self):
        ocr = kibo_catch.WinOcr()

        class FakeEngine:
            max_image_dimension = 4096

            def __init__(self):
                self.fail = False

            async def recognize_async(self, _bmp):
                if self.fail:
                    raise RuntimeError("winrt failure")
                return SimpleNamespace(lines=[SimpleNamespace(text="星 识 +20")])

        class FakeBitmapCtx:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

        engine = FakeEngine()
        ocr._engine = engine
        ocr._buffer = SimpleNamespace(create_from_byte_array=lambda data: data)
        ocr._bitmap = (SimpleNamespace(create_copy_from_buffer=lambda *_: FakeBitmapCtx()), 0, 0)

        img = np.zeros((120, 200, 3), dtype=np.uint8)
        self.assertEqual(ocr.recognize(img), "星识+20")
        first_loop = ocr._loop
        self.assertIsNotNone(first_loop)
        self.assertFalse(first_loop.is_closed())

        # 第二次识别复用同一个持久事件循环，不新建 loop
        self.assertEqual(ocr.recognize(img), "星识+20")
        self.assertIs(ocr._loop, first_loop)

        # 识别异常时安全关闭旧 loop；恢复正常后自动重建新 loop
        engine.fail = True
        with self.assertLogs(level="ERROR"):
            self.assertEqual(ocr.recognize(img), "")
        self.assertIsNone(ocr._loop)
        self.assertTrue(first_loop.is_closed())

        engine.fail = False
        self.assertEqual(ocr.recognize(img), "星识+20")
        second_loop = ocr._loop
        self.assertIsNotNone(second_loop)
        self.assertIsNot(second_loop, first_loop)

        # disable() 时同样关闭并释放事件循环
        with self.assertLogs(level="WARNING"):
            ocr.disable("测试停用")
        self.assertIsNone(ocr._loop)
        self.assertTrue(second_loop.is_closed())


class VisionHotspotOptimizationTests(unittest.TestCase):
    def test_special_kibo_purple_fast_reject_and_legacy_contract(self):
        template = special_kibo.load_template()
        grass_map = tmd._make_lush_grass_map(seed=88)
        fix = Fix("xysg", 680.0, 680.0, 1.74, 0.88, 0.2)
        natural = tmd._synthesize_live_frame(grass_map, fix, noise_std=2.0, seed=3)
        # 加入蓝色水塘干扰，确保不会破坏紫色短路
        cv2.circle(natural, (205, 145), 24, (195, 135, 65), -1)

        with patch.object(cv2, "matchTemplate", wraps=cv2.matchTemplate) as mt_spy:
            self.assertFalse(special_kibo.detect(natural, template))
            self.assertEqual(special_kibo.detect_score(natural, template, scaled_templates={}), (False, 0.0))
            self.assertEqual(mt_spy.call_count, 0)

        # 贴入真实特殊奇波图标后准确检出
        with_kibo = natural.copy()
        th, tw = template.shape[:2]
        with_kibo[90:90 + th, 190:190 + tw] = template
        hit, score = special_kibo.detect_score(with_kibo, template, scaled_templates={})
        self.assertTrue(hit)
        self.assertGreaterEqual(score, special_kibo.MIN_SCORE)

        # 保留旧测试无关键字参数直接调用 detect_score(grey_frame, template) 的分数返回契约
        grey_icon = cv2.cvtColor(cv2.cvtColor(template, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        grey_frame = np.full((290, 310, 3), 90, dtype=np.uint8)
        grey_frame[90:90 + th, 190:190 + tw] = grey_icon
        legacy_hit, legacy_score = special_kibo.detect_score(grey_frame, template)
        self.assertFalse(legacy_hit)
        self.assertGreaterEqual(legacy_score, 0.50)

    def test_tracker_caches_fog_and_norm_for_minimap_done_and_skips_cooldown(self):
        import inspect
        self.assertIn("cv2.setNumThreads(1)", inspect.getsource(app.main))
        self.assertIn("cv2.setNumThreads(1)", inspect.getsource(app.run_window))
        self.assertAlmostEqual(md.SAMPLE_INTERVAL, 0.25)
        self.assertEqual(md.CONFIRM_FRAMES, 3)
        self.assertAlmostEqual(md.CONFIRM_SPAN, 0.50)

        fmap = tmd._make_textured_map(seed=64)
        fix = Fix("xysg", 880.0, 820.0, 1.74, 0.88, 0.2)
        live = tmd._synthesize_live_frame(fmap, fix, noise_std=1.5, seed=4)

        matcher = MagicMock()
        matcher.regions = ("xysg",)
        matcher.local.return_value = fix
        tracker = locator.Tracker(matcher)
        tracker.fix = fix
        tracker.step(live, 1.0)
        self.assertIsNotNone(tracker.prepared_fog)
        self.assertIsNotNone(tracker.prepared_norm)
        self.assertEqual(tracker.prepared_norm.shape[:2], (290, 310))

        # 传入 Tracker 缓存的 fog 与 norm_frame 时，prepare_minimap_frame 不再重复计算 fog_mask
        with patch.object(md, "fog_mask", wraps=md.fog_mask) as fog_spy:
            prep = md.prepare_minimap_frame(
                live, fix, fmap,
                clean=tracker.prepared_clean,
                fog=tracker.prepared_fog,
                norm_frame=tracker.prepared_norm,
            )
            self.assertIsNotNone(prep)
            self.assertEqual(fog_spy.call_count, 0)

        # 安全环内所有候选点均在 present 冷却期内时，MinimapDoneMonitor.step 完全跳过 prepare_minimap_frame
        pt = Point("c-cd", "宝箱", "宝箱", 880.0 + 64.0 * 1.74, 820.0 - 12.0 * 1.74)
        u, v = md.project_to_minimap(pt.x, pt.y, fix)
        icon_frame = live.copy()
        cv2.circle(icon_frame, (round(u), round(v)), 7, (50, 200, 245), -1)
        targets = {"xysg": md.RegionTargets([pt])}
        mon = md.MinimapDoneMonitor()

        ids, summary0 = mon.step(icon_frame, fix, {"xysg": fmap}, targets, 0.0)
        self.assertEqual(ids, ())
        self.assertEqual(summary0["present"], 1)

        with patch.object(md, "prepare_minimap_frame", wraps=md.prepare_minimap_frame) as prep_spy:
            for step in range(1, 5):
                ids, summary = mon.step(
                    live, fix, {"xysg": fmap}, targets, step * 0.25,
                    clean=tracker.prepared_clean,
                    fog=tracker.prepared_fog,
                    norm_frame=tracker.prepared_norm,
                )
                self.assertEqual(ids, ())
                self.assertEqual(summary["cooldown"], 1)
            self.assertEqual(prep_spy.call_count, 0)


if __name__ == "__main__":
    unittest.main()
