from collections import Counter, deque
from concurrent.futures import Future
from copy import copy, deepcopy
from itertools import chain
import logging
import math
import os
from pathlib import Path
from queue import Empty
from threading import Thread
from time import perf_counter, time
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk
import webbrowser

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk

from .automark import ALL_AUTO_CATEGORIES, AUTO_RADIUS, CATEGORIES_BY_HINT, FIX_MAX_AGE
from .minimap_done import MINIMAP_AUTO_CATEGORIES, build_target_snapshot
from .capture import (ENGINE_CLASSES, GameWindowPreference, ancestor, browser_window, foreground, web_browser,
                      game_window_choices, is_window, mouse_down, preferred_game_window, set_foreground,
                      show_window, suppress_startup_activation, window_rect)
from .config import save
from .hotkey import GlobalHotkey, event_hotkey, hotkey_hint
from .locator import FOG_STATE
from .mapdata import clear_tiles, REGIONS, SIZE
from . import migrate
from .overlay import OVERLAY_FRAME_INTERVAL, OverlayWindow, WARNING, draw_lines, short_tracker_status
from .poi import POIIndex, Point, enabled
from .regions import region_revision, regions_if_ready, set_ready_listener
from .render import (GAME_PIN_STYLE, LEGACY_PIN_STYLE, METERS_PER_PIXEL, SpawnViewport,
                     clear_region_render_cache, clipped_route, fast_terrain_rgb, pin, player_marker,
                     preset_route_layer, scale_pill, screen_point, viewport_image)
from .explore import SCAN_METERS_STEP, _rgb_tuple
from .sweep import (SPAWN_RANGE_METERS, SweepTracker, catch_image_path, delete_catch_image,
                    save_catch_image, spawn_layer)
from .store import (DRAW_COLORS, MAIN_OPACITY_MAX, MAIN_OPACITY_MIN, MAIN_OPACITY_STEP,
                    MAX_POINTS, MAX_STROKES, REGION_LAYER_KEYS, ROUTE_EXTENSION, ROUTE_LIMIT_NOTICE, UserStore,
                    clamp_main_opacity, clamp_sweep_radius, merge_route_strokes, overlay_defaults,
                    copy_preset_strokes, decode_share_code, encode_share_code, load_route_presets,
                    read_route_file, shown_route_presets, toggle_route_preset, write_route_file,
                    MARKER_EXTENSION, SAVED_ROUTE_LIMIT, decode_marker_code, delete_saved_route,
                    encode_marker_code, merge_markers, read_marker_file, save_route_snapshot,
                    shown_saved_routes, toggle_saved_route, write_marker_file)
from .drawing import new_stroke
from .theme import C, apply_theme, dark_title, recolor, set_noactivate, set_palette
from .version import VERSION
from . import widgets
from .widgets import (DarkList, Pill, Row, SearchField, Segmented, StatusChip, layer_groups, rounded,
                      px, rounded_coords)

CHOICES = {"auto": "自动", **REGIONS}
UNCOVERED_MAX_ZOOM = .2
MAP_TILE_SIZE = 384
ZOOM_SETTLE_MS = 140
SHARE_POLL_MS = 40
MOVE_MODES = (("auto", "自动"), ("foot", "步行"), ("mount", "骑乘"))
TABS = (("layers", "图层"), ("search", "搜索"), ("nearby", "附近"), ("markers", "标记"), ("sweep", "刷奇波"), ("routes", "路线"))
CATCH_CATEGORY = "特殊奇波"
ASSETS_README = "https://github.com/KaCarl19/APbetterMap#素材来源与免责声明"
GAME_ICON_CREDIT = "游戏图标：素素地图 lsxy.susudesu.com（CC BY-NC 4.0；游戏图片版权归上海蛮啾）"
REGION_LAYER_LABELS = ("区域边界", "区域名称", "地图外缘")


def geometry_on_screen(geometry):
    """上次保存的窗口位置是否还在某块显示器上（副屏拔掉后窗口会开在看不见的地方）。"""
    import ctypes
    import re
    from ctypes import wintypes as w
    match = re.fullmatch(r"(\d+)x(\d+)([+-]-?\d+)([+-]-?\d+)", str(geometry).strip())
    if not match:
        return False
    width, height = int(match[1]), int(match[2])
    x, y = int(match[3].replace("+-", "-").lstrip("+")), int(match[4].replace("+-", "-").lstrip("+"))
    if match[3].startswith("-") and not match[3].startswith("+"):
        return True  # 从右边缘算起的位置（默认值），交给系统处理
    rect = w.RECT(x + 40, y + 10, x + min(width, 200), y + min(height, 60))  # 标题栏附近要能看到
    try:
        user = ctypes.windll.user32
        user.MonitorFromRect.restype = w.HMONITOR
        return bool(user.MonitorFromRect(ctypes.byref(rect), 0))  # MONITOR_DEFAULTTONULL
    except (AttributeError, OSError):
        return True


DONE_RADIUS_METERS = 20
DONE_UNDO_SECONDS = 10
DONE_FEEDBACK_MS = 2000
AUTO_DONE_LABEL = "自动标记（宝箱/解谜/星律）"
SPECIAL_KIBO_MESSAGE = "附近有特殊奇波"
SPECIAL_KIBO_NOTICE_SECONDS = 6
ALERT_SOUND_LIMIT = 5 * 1024 * 1024
SPECIAL_KIBO_OPTIONS = (("special_kibo", "特殊奇波提醒"), ("special_kibo_sound", "提醒声音"))


def nearest_done_candidate(index, fix, region, filters, done, *, radius=DONE_RADIUS_METERS):
    meters = METERS_PER_PIXEL.get(region)
    if index is None or fix is None or fix.region != region or meters is None:
        return None
    nearby = index.nearby(fix.x, fix.y, {**filters, "自定义标记": False}, done, limit=1)
    if nearby:
        point, pixels, _ = nearby[0]
        distance = pixels * meters
        if distance <= radius:
            return point, distance
    return None


def nearest_auto_candidate(index, fix, region, filters, done, hint):
    if index is None or fix is None or fix.region != region:
        return None
    allowed = CATEGORIES_BY_HINT.get(hint, CATEGORIES_BY_HINT[None])
    visible = {p.category: p.category in allowed and enabled(p.category, filters) for p in index.points}
    return nearest_done_candidate(index, fix, region, visible, done, radius=AUTO_RADIUS)


def _valid_rect(rect):
    return (
        isinstance(rect, tuple)
        and len(rect) == 4
        and all(isinstance(v, (int, float)) for v in rect)
        and rect[2] > 1
        and rect[3] > 1
    )


def _rect_union(first, second):
    if first is None:
        return second
    if second is None:
        return first
    x1 = min(first[0], second[0])
    y1 = min(first[1], second[1])
    x2 = max(first[0] + first[2], second[0] + second[2])
    y2 = max(first[1] + first[3], second[1] + second[3])
    return x1, y1, x2 - x1, y2 - y1


def _main_window_occluded(window):
    """非置顶主窗口处于正常映射态，且被当前前台游戏窗口/客户区完全覆盖。"""
    if not isinstance(window, MapWindow):
        return False
    root = getattr(window, "root", None)
    store = getattr(window, "store", None)
    data = getattr(store, "data", None)
    if root is None or not isinstance(data, dict) or data.get("main_topmost", False):
        return False
    try:
        if root.state() not in ("normal", "zoomed"):
            return False
    except tk.TclError:
        return False
    snapshot = getattr(window, "overlay_snapshot", None)
    if not (isinstance(snapshot, tuple) and len(snapshot) >= 2):
        return False
    game_hwnd, game_client = snapshot[0], snapshot[1]
    if not (isinstance(game_hwnd, int) and game_hwnd > 0):
        return False
    if foreground() != game_hwnd:
        return False
    try:
        top_hwnd = ancestor(root.winfo_id(), 2)
        if isinstance(top_hwnd, int) and top_hwnd == game_hwnd:
            return False
        mx, my, mw, mh = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
    except (tk.TclError, OSError):
        return False
    if mw <= 1 or mh <= 1:
        return False
    client_val = game_client if _valid_rect(game_client) else None
    win_val = window_rect(game_hwnd)
    if not _valid_rect(win_val):
        win_val = None
    cover = _rect_union(client_val, win_val)
    if cover is None:
        return False
    gx, gy, gw, gh = cover
    return gx <= mx and gy <= my and gx + gw >= mx + mw and gy + gh >= my + mh


def _should_defer_draw(window):
    root = getattr(window, "root", None)
    if root is None:
        return False
    try:
        if root.state() == "iconic":
            return True
    except tk.TclError:
        return False
    return _main_window_occluded(window)


class MapTiles:
    """Opaque world-aligned tiles keep Tk redraw cost independent of pin count."""

    def __init__(self, canvas, first):
        self.canvas = canvas
        self.items = [first]
        self.tiles = {}
        self.icons = {}
        self._preview_photo = None
        self._preview_size = None

    def clear(self):
        self.tiles.clear()
        self.icons.clear()

    def snapshot_rgb(self, width, height, bg_rgb):
        if not self.tiles or width <= 0 or height <= 0:
            return None
        snap = np.empty((height, width, 3), dtype=np.uint8)
        snap[:] = bg_rgb
        size = MAP_TILE_SIZE
        copied = False
        for (tx, ty), tile in self.tiles.items():
            if len(tile) < 3 or tile[2] is None:
                continue
            ox, oy = tx * size - self.left, ty * size - self.top
            dx0, dy0 = max(0, ox), max(0, oy)
            dx1, dy1 = min(width, ox + size), min(height, oy + size)
            if dx1 <= dx0 or dy1 <= dy0:
                continue
            sx0, sy0 = dx0 - ox, dy0 - oy
            arr = np.asarray(tile[2])
            snap[dy0:dy1, dx0:dx1] = arr[sy0:sy0 + (dy1 - dy0), sx0:sx0 + (dx1 - dx0)]
            copied = True
        if not copied:
            return None
        center = (self.left + width / 2) / self.zoom, (self.top + height / 2) / self.zoom
        return snap, center, self.zoom, width, height

    def show_preview(self, rgb_array):
        height, width = rgb_array.shape[:2]
        img = Image.fromarray(rgb_array, "RGB")
        if self._preview_photo is None or self._preview_size != (width, height):
            self._preview_photo = ImageTk.PhotoImage(img, master=self.canvas)
            self._preview_size = (width, height)
        else:
            self._preview_photo.paste(img)
        c = self.canvas
        if c.itemcget(self.items[0], "image") != str(self._preview_photo):
            c.itemconfigure(self.items[0], image=self._preview_photo)
        c.coords(self.items[0], 0, 0)
        for item in self.items[1:]:
            c.itemconfigure(item, image="")

    def invalidate_bounds(self, box, zoom):
        if not self.tiles or box is None:
            return
        x0, y0, x1, y1 = box
        size = MAP_TILE_SIZE
        left = math.floor(x0 * zoom) - 12
        top = math.floor(y0 * zoom) - 12
        right = math.ceil(x1 * zoom) + 12
        bottom = math.ceil(y1 * zoom) + 12
        for pos in list(self.tiles):
            tx, ty = pos
            if (tx + 1) * size > left and tx * size < right and (ty + 1) * size > top and ty * size < bottom:
                del self.tiles[pos]

    def pan(self, center, zoom, width, height, paint):
        size = MAP_TILE_SIZE
        old = (self.left, self.top) if self.tiles else None
        self.zoom = zoom
        self.left = round(center[0] * zoom - width / 2)
        self.top = round(center[1] * zoom - height / 2)
        columns = range(self.left // size, (self.left + width - 1) // size + 1)
        rows = range(self.top // size, (self.top + height - 1) // size + 1)
        visible = [(x, y) for y in rows for x in columns]
        # Keep one tile of slack for reversals, including at map edges.
        for x, y in list(self.tiles):
            if not (columns.start-1 <= x <= columns.stop and rows.start-1 <= y <= rows.stop):
                del self.tiles[x, y]
        c = self.canvas

        def load(pos):
            image, hits = paint(pos[0] * size, pos[1] * size)
            self.tiles[pos] = ImageTk.PhotoImage(image, master=c), hits, image

        missing = False
        for i, pos in enumerate(visible):
            left, top = pos[0] * size, pos[1] * size
            if pos not in self.tiles:
                load(pos)
                missing = True
            if i == len(self.items):
                item = c.create_image(0, 0, anchor="nw")
                c.tag_lower(item, self.items[0])
                self.items.append(item)
            item = self.items[i]
            photo = self.tiles[pos][0]
            if c.itemcget(item, "image") != str(photo):
                c.itemconfigure(item, image=photo)
            c.coords(item, left - self.left, top - self.top)
        for item in self.items[len(visible):]:
            c.itemconfigure(item, image="")

        # At most one speculative tile per cheap frame. No timer when idle.
        if old and not missing:
            dx, dy = self.left - old[0], self.top - old[1]
            ahead = []
            if dx:
                x = columns.stop if dx > 0 else columns.start - 1
                gap = x * size - self.left - width if dx > 0 else self.left - columns.start * size
                ahead.extend((gap / abs(dx), (x, y)) for y in rows)
            if dy:
                y = rows.stop if dy > 0 else rows.start - 1
                gap = y * size - self.top - height if dy > 0 else self.top - rows.start * size
                ahead.extend((gap / abs(dy), (x, y)) for x in columns)
            for frames, pos in sorted(ahead):
                if frames <= max(len(rows), len(columns)) + 3 and pos not in self.tiles:
                    load(pos)
                    break

    def hit(self, x, y):
        col, u = divmod(self.left + x, MAP_TILE_SIZE)
        row, v = divmod(self.top + y, MAP_TILE_SIZE)
        tile = self.tiles.get((col, row))
        if tile:
            for x1, y1, x2, y2, point in reversed(tile[1]):
                if x1 <= u < x2 and y1 <= v < y2:
                    return point
        return None

    def contains(self, point):
        pos = round(point.x * self.zoom) // MAP_TILE_SIZE, round(point.y * self.zoom) // MAP_TILE_SIZE
        tile = self.tiles.get(pos)
        return tile and any(hit[-1] == point for hit in tile[1])


class MapWindow:
    def __init__(self, root, settings, worker, lan_factory, hotkey, done_hotkey=None):
        self.root, self.settings, self.worker = root, settings, worker
        set_ready_listener(lambda: worker.events.put(("regions_ready", None)))
        self.store = UserStore()
        self.route_presets = load_route_presets()
        self.preset_ui_key = None
        self.route_share_card = self.route_share_job = None
        saved_window = self.store.data.get("game_window")
        self.worker.game_window = GameWindowPreference(saved_window) if saved_window else None
        self.game_missing_since = None
        self.game_window_card = None
        self.minimap_picker = None
        self.minimap_shot_waiting = False
        self.sweep = SweepTracker.from_data(self.store.data["sweep"], store=self.store)
        self.catch_root = self.store.path.parent.parent
        self.catch_viewer = None
        self.sweep_list_next = 0
        self.sweep_stats_cache = {}
        self.sweep_lan_key = None
        self.spawn_revision = 0
        self.spawn_layers = {}
        self.spawn_cache = SpawnViewport()
        self.sync_sweep_worker()
        self.migration_search = self.migration_card = self.migration_notice_timer = None
        self.migration_manual = False
        self.sweep_draw_key = None
        self.hotkey = hotkey
        self.done_hotkey = done_hotkey if done_hotkey is not None else GlobalHotkey(binding_id=2)
        self.last_hotkey_mark = self.done_flash = self.done_feedback_timer = None
        self.auto_marked = set()
        self.auto_undone = {}
        self.minimap_feedback_batch = None
        self.auto_done_buttons = []
        self.special_kibo_buttons = {}
        self.special_kibo_until = 0
        self.overlay = OverlayWindow(root, self.store.data["overlay"], self.overlay_changed)
        self.overlay.presets = self.shown_presets
        self.overlay.lines = lambda region: self.store.data["drawings"].get(region, ())
        self.overlay.coverage = self.explore_view
        self.overlay.spawn = self.spawn_view
        self.overlay.catches = self.visible_catches
        self.overlay.region_layers = self.region_layers
        self.overlay.pin_style = self.pin_style
        self.overlay_snapshot = (None, None, None)
        self.overlay_timer = None
        self.overlay.drag_started = self.overlay_drag_started
        self.overlay_revision = 0
        self.sync_auto_done()
        self.sync_special_kibo()
        self.draw_mode = None          # None / "pen" / "eraser"：画线模式
        self.pen_color = DRAW_COLORS[0]
        self.route_limit_until = 0
        self.stroke = None             # 正在画的一笔（地图坐标）
        self.stroke_items = []         # 正在画的一笔在画布上的临时线
        self.drawing_items = {}        # 线 id -> (阴影线, 彩色线)
        self.drawing_undo = []         # 画线撤销栈
        self.drawings_dirty = True
        self.pan_origin = None         # 画线模式下右键拖动平移
        self.maps = {}
        self.source_pois = {}
        self.pois = {}
        self.choice = settings["region"] if settings["region"] in CHOICES else "auto"
        self.generation = 0
        self.region = self.choice if self.choice != "auto" else "xysg"
        self.fix = self.heading = self.selected = None
        self.trail = deque(maxlen=35)
        self.undo_stack = deque(maxlen=30)  # (区域, 点位 id 或 None, 原完成状态或批量快照)
        self.update_events = __import__("queue").SimpleQueue()
        self.center = (SIZE/2, SIZE/2)
        self.drag_origin = self.preview_zoom = None
        self.follow = True
        self.zoom = min(5, max(.08, float(settings["zoom"])))
        # 启动时优先用当前区域自己记住的缩放（下面 store 建好后再读）
        self.map_cache = None
        self.pin_images = {}
        self.pin_items = {}
        self.map_view = None
        self.marker_view = None
        self.draw_pending = False
        self.save_pending = None
        self.save_failures = 0
        self.pending_catch_deletes = set()
        self.last_nearby = 0
        self.editing = None
        self.dirty_layers = True
        self.assets_busy = False
        self.lan_factory = lan_factory
        self.lan = self.lan_start = self.lan_stopping = None
        self.lan_retry_at = None
        self.lan_retry_delay = .5
        self.lan_discovery = None
        self.lan_discover_at = 0
        self.lan_dirty = True
        self.lan_state = None
        self.lan_published = 0

        set_palette(self.store.data.get("theme", "dark"))
        self.zoom = self.store.data["zooms"]["main"].get(self.region, self.zoom)
        overlay_zoom = self.store.data["zooms"]["overlay"].get(self.region)
        if overlay_zoom:
            self.overlay.settings["zoom"] = overlay_zoom
        widgets.set_scale(float(root.tk.call("tk", "scaling")) / (96 / 72))  # 高分屏按系统缩放放大
        apply_theme(root)
        root.title("蓝原更好的地图 · APbetterMap")
        geometry = settings["geometry"] if geometry_on_screen(settings["geometry"]) else "1100x760+80+80"
        try:
            root.geometry(geometry)
        except tk.TclError:
            root.geometry("840x650-30+80")
        # 最小尺寸保证六个页签不被裁切；但小屏（如 1366x768 + 125% 缩放）不能超过屏幕，否则窗口放不下。
        root.minsize(min(round(px(580)), round(root.winfo_screenwidth() * .9)),
                     min(round(px(620)), round(root.winfo_screenheight() * .85)))
        root.wm_attributes("-topmost", self.store.data["main_topmost"])
        top = ttk.Frame(root, padding=(8, 7, 8, 6))
        top.pack(fill="x")
        self.sidebar_button = Pill(top, self.toggle_sidebar, compact=True)
        self.region_picker = Segmented(top, CHOICES.items(), self.choose, self.choice)
        self.follow_button = Pill(top, self.recenter, compact=True)
        actions = ttk.Frame(top)
        self.follow_button.tip = "拖动地图暂停跟随，点击或按 F 回到角色位置"
        for label, steps in (("−", -2), ("+", 2)):
            Pill(actions, lambda n=steps: self.adjust_zoom(n), label, compact=True).pack(side="left", padx=2)
        self.update_follow()
        appearance = ttk.Frame(top)
        self.quick_buttons = {}
        for icon, kind, tip in (("💾", "save", "存档：导出 / 导入进度"), ("⌨", "keys", "快捷键和小地图位置")):
            button = self.quick_buttons[kind] = Pill(appearance, lambda k=kind: self.toggle_quick_card(k), icon,
                                                     compact=True)
            button.tip = tip
            button.pack(side="left", padx=(0, 4))
        self.lan_button = Pill(appearance, self.toggle_lan, "📱", compact=True)
        self.lan_button.tip = "手机查看（同一局域网，支持有线网络）"
        self.lan_button.pack(side="left", padx=(0, 4))
        self.theme_button = Pill(appearance, self.toggle_theme, compact=True)
        self.theme_button.pack(side="left", padx=(0, 8))
        self.update_theme_button()
        overlay_actions = ttk.Frame(top)
        self.overlay_button = Pill(overlay_actions, self.open_overlay_card, "🗗 悬浮窗", compact=True)
        self.overlay_button.pack(side="left", padx=(0, 4))
        self.topmost_button = Pill(overlay_actions, self.toggle_topmost, "📌", compact=True)
        self.topmost_button.tip = "主窗口置顶"
        self.topmost_button.pack(side="left", padx=(0, 4))
        self.topmost_button.update_label("📌", self.store.data["main_topmost"])
        # 点一下降一档（到最低后回到 100%），滚轮上下调；和顶栏其他按钮同样式，深色主题下看得清。
        self.main_opacity = Pill(overlay_actions, lambda: self.step_main_opacity(-1, wrap=True),
                                 compact=True)
        self.main_opacity.tip = "主窗口透明度：点击降低，滚轮调整"
        self.main_opacity.bind("<MouseWheel>",
                               lambda event: self.step_main_opacity(1 if event.delta > 0 else -1) or "break")
        self.main_opacity.pack(side="left", padx=(0, 4))
        self.apply_main_opacity()
        self.draw_button = Pill(overlay_actions, self.toggle_draw_mode, "✏ 画线", compact=True)
        self.draw_button.pack(side="left", padx=(0, 4))
        for group in (overlay_actions, appearance):
            tk.Frame(group, width=1, bg=C.BORDER).pack(side="left", fill="y",
                                                       padx=(0, px(4)), before=group.winfo_children()[0])
        self.chip = StatusChip(top)
        fixed = (self.sidebar_button, self.region_picker, self.follow_button, actions, overlay_actions,
                 appearance, self.chip)
        toolbar_layout = None

        def arrange_toolbar(event):
            nonlocal toolbar_layout
            row = used = 0
            layout = []
            for widget in fixed:
                width = widget.winfo_reqwidth() + (px(16) if widget is self.region_picker else 0)
                if used and used+width > event.width-px(16):
                    row, used = row+1, 0
                layout.append(row)
                used += width
            if layout == toolbar_layout:
                return
            toolbar_layout = layout
            # Pack each row independently to avoid shared grid columns stretching wrapped rows.
            for widget in fixed:
                widget.pack_forget()
            for band in toolbar_rows:
                band.pack_forget()
            for i in range(row+1):
                toolbar_rows[i].pack(fill="x", pady=(5 if i else 0, 0))
            for widget, i in zip(fixed, layout):
                widget.pack(in_=toolbar_rows[i], side="right" if widget is self.chip else "left",
                            padx=px(8) if widget is self.region_picker else 0)
                # 行容器是后创建的，堆叠顺序在按钮之上，会把按钮整个盖住；把按钮提到最上层。
                # 注意：Canvas 的 .lift() 被改写成了画布元素的 tag_raise，这里必须用 Tk 原生的 raise。
                widget.tk.call("raise", widget._w, toolbar_rows[i]._w)

        toolbar_rows = [ttk.Frame(top) for _ in fixed]
        top.bind("<Configure>", arrange_toolbar)
        tk.Frame(root, height=1, bg=C.BORDER).pack(fill="x")

        self.status = tk.StringVar(value="正在检查地图缓存")
        self.status_notice_until = 0
        self.searching_since = self.last_searching_frame = None
        self.marker_feedback = tk.StringVar()
        self.deleted_marker = None
        self.marker_undo_timer = None
        self.done_feedback = tk.StringVar()
        self.search_feedback = tk.StringVar()
        self.sampling_notices = []
        self.lan_status = tk.StringVar()
        display = tk.StringVar(value=self.status.get())
        self.startup_hotkey_hint = tk.StringVar()
        self.migration_notice = tk.StringVar()
        self.startup_hotkey_pending = True

        def update_status(*_):
            lan_notice = self.lan_status.get().lstrip(" ·")
            if lan_notice.startswith("手机已连接"):
                lan_notice = ""
            display.set(self.marker_feedback.get() or self.done_feedback.get()
                        or lan_notice or next(iter(self.sampling_notices), "") or self.migration_notice.get()
                        or self.search_feedback.get() or self.startup_hotkey_hint.get()
                        or self.status.get())

        self.marker_feedback.trace_add("write", update_status)
        self.lan_status.trace_add("write", update_status)
        self.status.trace_add("write", update_status)
        self.done_feedback.trace_add("write", update_status)
        self.search_feedback.trace_add("write", update_status)
        self.startup_hotkey_hint.trace_add("write", update_status)
        self.migration_notice.trace_add("write", update_status)
        status_bar = tk.Frame(root, bg=C.STATUS)
        status_bar.pack(side="bottom", fill="x")
        tk.Frame(status_bar, height=1, bg=C.BORDER).pack(fill="x")
        self.diagnostic_buttons = tk.Frame(status_bar, bg=C.STATUS)
        Pill(status_bar, self.save_diagnostic, "保存诊断", compact=True, background=C.STATUS).pack(side="right")
        self.announcement_button = Pill(status_bar, self.open_announcement, "公告",
                                        compact=True, background=C.STATUS)
        self.announcement_button.pack(side="right")
        self.undo_marker_button = Pill(status_bar, self.undo_marker_delete, "撤销",
                                       compact=True, background=C.STATUS)
        Pill(self.diagnostic_buttons, self.start_manual_minimap, "手动选择小地图",
             background=C.STATUS).pack(side="left", padx=(0, px(4)))
        Pill(self.diagnostic_buttons, self.reset_minimap_calibration, "重置小地图校准",
             background=C.STATUS).pack(side="left")
        self.retry_tracking = Pill(status_bar, self.retry_worker, "重试定位", background=C.STATUS)
        self.status_label = ttk.Label(status_bar, textvariable=display, width=1, padding=(10, 4),
                                      style="Status.TLabel")
        self.status_label.pack(side="left", fill="x", expand=True)
        self.game_window_buttons = tk.Frame(status_bar, bg=C.STATUS)
        Pill(self.game_window_buttons, self.choose_game_window, "手动选择游戏窗口",
             compact=True, background=C.STATUS).pack(side="left")
        self.restore_game_window = Pill(status_bar, lambda: self.set_game_window(None),
                                        "恢复自动识别", compact=True, background=C.STATUS)
        if self.worker.game_window:
            self.restore_game_window.pack(side="right", before=self.status_label)
        self.lan_link_button = Pill(status_bar, self.open_lan_card,
                                    "手机链接", compact=True, background=C.STATUS)
        qualifier = Pill(status_bar, lambda: None, "点位含未开放内容", compact=True, background=C.STATUS)
        qualifier.configure(takefocus=False, cursor="")
        qualifier.tip = "点位来自游戏配置，可能有未开放的"
        qualifier.pack(side="right", before=self.status_label)
        self.update_link = tk.Label(status_bar, bg=C.STATUS, fg=C.ACCENT, cursor="hand2",
                                    font=("Microsoft YaHei UI", 9, "underline"))
        self.update_page = None
        self.update_link.bind("<Button-1>", lambda _: self.update_page and webbrowser.open(self.update_page))
        self.assets_offer = Pill(status_bar, self.place_assets_card, "下载点位", compact=True,
                                 background=C.STATUS)

        body = self.body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        self.sidebar = ttk.Frame(body, width=round(px(306)), padding=(8, 8, 8, 6))
        self.sidebar.pack_propagate(False)
        self.done_key_notice = tk.StringVar()
        self.overlay_key_notice = tk.StringVar()
        self.build_sidebar()
        self.canvas = tk.Canvas(body, background=C.CANVAS, highlightthickness=0)
        self.canvas.pack(side="right", fill="both", expand=True)
        self.notice_banner = None
        self.announcement_card = None
        self.show_store_notice()
        self.build_assets_card()
        self.build_lan_card()
        self.build_overlay_card()
        self.sidebar_edge = tk.Frame(body, width=1, bg=C.BORDER)
        self.layout_sidebar()
        self.refresh_extras()

        c = self.canvas
        self.map_item = c.create_image(0, 0, anchor="nw")
        self.trail_items = []
        self.trail_under_items = []
        self.done_ring = c.create_oval(0, 0, 0, 0, width=3, state="hidden")
        self.ring = c.create_oval(0, 0, 0, 0, outline=C.ACCENT, width=2, state="hidden")
        self.player = c.create_image(0, 0, state="hidden")
        self.player_photos = {}
        self.scale_item = c.create_image(10, 0, anchor="sw", tags=("scale",))
        self.scale_key = None
        self.tooltip_box = rounded(c, 0, 0, px(20), px(20), px(widgets.RADIUS_MD), fill=C.FIELD, outline=C.BORDER, state="hidden")
        self.tooltip = c.create_text(0, 0, fill=C.TEXT, anchor="nw", state="hidden",
                                     font=("Microsoft YaHei UI", 10))
        self.menu = tk.Menu(c, tearoff=False, bg=C.FIELD, fg=C.TEXT, activebackground=C.SELECTED,
                            activeforeground=C.TEXT, relief="flat", borderwidth=1)
        self.menu.add_command(label="在此添加标记", command=self.add_here)
        c.bind("<Configure>", self.resize_canvas)
        self.show_startup_announcement()
        c.bind("<MouseWheel>", self.wheel)
        c.bind("<ButtonPress-1>", self.press)
        c.bind("<ButtonRelease-1>", self.release)
        c.bind("<Double-Button-1>", self.double)
        c.bind("<B1-Motion>", self.drag)
        for key in ("Shift_L", "Shift_R"):
            c.bind(f"<KeyPress-{key}>", self.start_straight_segment)
            c.bind(f"<KeyRelease-{key}>", self.end_straight_segment)
        c.bind("<Button-3>", self.right_click)
        c.bind("<B3-Motion>", self.pan_drag)
        c.bind("<ButtonRelease-3>", lambda _: setattr(self, "pan_origin", None))
        c.bind("<Motion>", self.hover)
        c.bind("<Leave>", lambda _: self.hide_tooltip())
        root.bind("<Control-f>", self.focus_search)
        root.bind("<Escape>", self.close_floating_card, add="+")
        root.bind("<Control-z>", lambda event: None if isinstance(event.widget, (tk.Entry, ttk.Entry))
                  else self.undo_last())
        root.bind("<KeyPress-f>", self.follow_key)
        root.bind("<KeyPress-h>", self.hide_key)
        root.bind("<space>", self.done_space)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self.callback_error
        root.bind("<Destroy>", self.cancel_timers, add="+")
        self.poll_timer = root.after(40, self.poll)
        if self.sweep.version:
            self.schedule_save()
        if self.lan_settings().get("enabled"):
            self.start_lan(show_card=False)

    def build_sidebar(self):
        self.tab_bar = Segmented(self.sidebar, TABS, self.show_tab, "layers", shrink=True)
        self.tab_bar.pack(fill="x", pady=(0, 8))
        self.pages = ttk.Frame(self.sidebar)
        self.pages.pack(fill="both", expand=True)
        self.layers = ttk.Frame(self.pages)
        self.search_tab = ttk.Frame(self.pages)
        self.nearby_tab = ttk.Frame(self.pages)
        self.marker_tab = ttk.Frame(self.pages)
        self.tab_frames = {"layers": self.layers, "search": self.search_tab,
                           "nearby": self.nearby_tab, "markers": self.marker_tab}
        self.sweep_tab = ttk.Frame(self.pages)
        self.tab_frames["sweep"] = self.sweep_tab
        self.build_sweep_tab()
        self.routes_tab = ttk.Frame(self.pages)
        self.tab_frames["routes"] = self.routes_tab
        self.build_routes_tab()
        self.current_tab = None

        self.hide_done = tk.BooleanVar(value=self.store.data["hide_done"])
        layer_actions = ttk.Frame(self.layers)
        layer_actions.pack(fill="x", pady=(0, px(4)))
        self.hide_done_button = Pill(layer_actions, self.toggle_hide_done, "隐藏已完成 (H)", compact=True)
        self.hide_done_button.pack(side="left", padx=(0, px(4)))
        region_actions = ttk.Frame(self.layers)
        region_actions.pack(fill="x", pady=(0, 4))
        self.region_buttons = []
        for key, label, tip in zip(REGION_LAYER_KEYS, ("边界", "地名", "外缘"), REGION_LAYER_LABELS):
            button = Pill(region_actions, lambda key=key: self.toggle_region_layer(key), label, compact=True)
            button.pack(side="left", padx=(0, 4))
            button.tip = tip
            self.region_buttons.append(button)
        self.sync_region_buttons()
        self.game_icons_button = Pill(layer_actions, self.toggle_game_icons, "游戏图标", compact=True)
        self.game_icons_button.pack(side="left")
        self.add_auto_done_button(self.layers).pack(anchor="w", pady=(0, px(4)))
        self.game_icons_button.update_label("游戏图标", self.store.data["game_icons"])
        self.restore_hidden_button = Pill(region_actions, self.restore_hidden_points, compact=True)
        self.filters = DarkList(self.layers, self.click_filter, self.pin_image)

        self.query = tk.StringVar()
        self.search_box = SearchField(self.search_tab, self.query, "搜索点位名称或分类…")
        self.search_box.pack(fill="x", pady=(0, 8))
        self.search_entry = self.search_box.entry
        self.search_map_only = False
        self.search_allowed_ids = None
        search_info = ttk.Frame(self.search_tab)
        search_info.pack(fill="x", pady=(0, px(6)))
        self.search_count = ttk.Label(search_info, text="共 0 项", style="Muted.TLabel")
        self.search_count.pack(side="left")
        self.search_map_filter = Pill(search_info, self.toggle_search_map_filter, "仅地图显示", compact=True)
        self.search_map_filter.pack(side="right")
        self.search_map_filter.set_enabled(False)
        self.search_list = self.make_list(self.search_tab, "搜索当前地图", "输入名称或分类，按回车定位")
        self.query.trace_add("write", self.schedule_search)
        self.search_entry.bind("<Return>", lambda _: self.jump_first())
        self.nearby_label = ttk.Label(self.nearby_tab, style="Muted.TLabel")
        self.nearby_label.pack(anchor="w", pady=(0, 6))
        self.nearby_list = self.make_list(self.nearby_tab, "附近暂无可见的未完成点位")
        self.add_marker_button = Pill(self.marker_tab, lambda: self.edit_marker(*self.center),
                                      "＋ 在视图中心添加标记", kind="primary")
        self.add_marker_button.pack(fill="x", pady=(0, 8))
        Pill(self.marker_tab, self.clear_region_done, "清空本图完成记录", kind="danger").pack(fill="x", pady=(0, 8))
        for buttons in (((self.copy_marker_code, "复制分享码"), (self.paste_marker_code, "粘贴分享码")),
                        ((self.export_markers, "导出标记"), (self.import_markers, "导入标记"))):
            row = ttk.Frame(self.marker_tab)
            row.pack(fill="x", pady=(0, px(4)))
            for command, label in buttons:
                Pill(row, command, label, compact=True).pack(side="left", padx=(0, px(4)))
        ttk.Label(self.marker_tab, text="分享本图的自定义标记；标记多时请用「导出标记」",
                  style="Muted.TLabel", wraplength=px(250)).pack(anchor="w", pady=(0, 8))
        self.editor = ttk.Frame(self.marker_tab)
        self.marker_name = tk.StringVar()
        self.marker_field = SearchField(self.editor, self.marker_name, "标记名称")
        self.marker_field.icon.configure(text="✎")
        self.marker_field.pack(fill="x", pady=(0, 6))
        self.marker_entry = self.marker_field.entry
        self.marker_entry.bind("<Return>", lambda _: self.commit_marker())
        self.marker_entry.bind("<Escape>", lambda _: self.cancel_marker())
        self.marker_error = tk.Label(self.editor, bg=C.PANEL, fg=C.DANGER_TEXT, font=widgets.FONT)
        self.marker_name.trace_add("write", lambda *_: self.marker_error.pack_forget())
        editor_buttons = ttk.Frame(self.editor)
        editor_buttons.pack(fill="x")
        Pill(editor_buttons, self.commit_marker, "保存", kind="primary").pack(side="left")
        Pill(editor_buttons, self.cancel_marker, "取消").pack(side="left", padx=6)
        self.marker_list = self.make_list(self.marker_tab, "暂无自定义标记", "右键地图空白处也可添加")

        card = tk.Frame(self.sidebar, bg=C.FIELD, highlightthickness=1, highlightbackground=C.BORDER)
        card.pack(side="bottom", fill="x", pady=(px(8), 0), before=self.pages)
        head = tk.Frame(card, bg=C.FIELD)
        head.pack(fill="x", padx=10, pady=(9, 4))
        self.detail_icon = tk.Label(head, bg=C.FIELD)
        self.detail_title = tk.Label(head, text="点击点位查看详情", bg=C.FIELD, fg=C.TEXT, anchor="w", justify="left",
                                     font=("Microsoft YaHei UI", 10, "bold"), wraplength=px(268))
        self.detail_title.pack(side="left", fill="x", expand=True)
        self.detail_title.bind("<Configure>", lambda event: self.detail_title.configure(wraplength=event.width))
        self.detail = tk.StringVar()
        self.detail_text = tk.Label(card, textvariable=self.detail, bg=C.FIELD, fg=C.MUTED, anchor="w",
                                    justify="left", font=("Microsoft YaHei UI", 9), wraplength=px(250))
        self.detail_actions = tk.Frame(card, bg=C.FIELD)
        self.done_button = Pill(self.detail_actions, self.toggle_selected, "标记完成", kind="primary",
                                background=C.FIELD)
        self.center_button = Pill(self.detail_actions, lambda: self.jump(self.selected), "居中",
                                  background=C.FIELD)
        self.rename_button = Pill(self.detail_actions, self.rename_marker, "重命名", background=C.FIELD)
        self.delete_button = Pill(self.detail_actions, self.delete_marker, "删除", kind="danger",
                                  background=C.FIELD)
        self.hide_point_button = Pill(self.detail_actions, self.hide_selected_point, "隐藏此点位",
                                      compact=True, background=C.FIELD)
        self.undo_button = Pill(head, self.undo_last, "↶ 撤销", compact=True,
                                background=C.FIELD)
        self.show_tab("layers")

    def show_tab(self, key):
        if key == self.current_tab:
            return
        for frame in self.tab_frames.values():
            frame.pack_forget()
        self.tab_frames[key].pack(fill="both", expand=True)
        self.current_tab = key
        self.tab_bar.set(key)
        self.sync_mount_worker()
        if key == "sweep":
            self.refresh_sweep_ui()
        elif key == "routes":
            self.refresh_routes_ui()
        elif key == "nearby":
            self.last_nearby = float("-inf")
            self.root.after_idle(self.refresh_nearby)
        self.request_draw()

    def build_sweep_tab(self):
        tab = self.sweep_tab
        actions = ttk.Frame(tab)
        actions.pack(fill="x")
        self.sweep_record = Pill(actions, self.toggle_sweep, "扫图", compact=True)
        self.sweep_record.pack(side="left")
        self.sweep_show = Pill(actions, self.toggle_sweep_visibility, "已扫覆盖", compact=True)
        self.sweep_show.tip = "显示今日扫图范围（北京时间 04:00 重置）"
        self.sweep_show.pack(side="left", padx=px(4))
        self.spawn_show = Pill(actions, self.toggle_spawn_range, "刷新区", compact=True)
        self.spawn_show.tip = f"压暗刷新范围外区域（高亮刷新点 {SPAWN_RANGE_METERS} 米内）"
        self.spawn_show.pack(side="left")
        maintenance = ttk.Frame(tab)
        maintenance.pack(fill="x")
        Pill(maintenance, self.confirm_clear_sweep, "清空今日", compact=True, kind="danger").pack(side="left")
        self.sweep_undo_clear = Pill(maintenance, self.undo_clear_sweep, "撤销清空", compact=True)
        radii = ttk.Frame(tab)
        radii.pack(fill="x", pady=(px(2), 0))
        self.sweep_radii = {}
        for key, title in (("foot_radius", "步行"), ("mount_radius", "骑乘")):
            row = ttk.Frame(radii)
            row.pack(side="left", padx=(0, px(4)))
            Pill(row, lambda k=key: self.change_sweep_radius(k, -SCAN_METERS_STEP), "−", compact=True).pack(side="left")
            label = self.sweep_radii[key] = ttk.Label(row, text=title, anchor="center", font=widgets.FONT)
            label.pack(side="left")
            Pill(row, lambda k=key: self.change_sweep_radius(k, SCAN_METERS_STEP), "+", compact=True).pack(side="left")
        # 移动方式：自动识别失灵（如飞行坐骑界面不同）时可手动指定；不保存，重启后回到自动。
        self.move_mode, self.detected_mounted, self.mount_pending = "auto", False, False
        move = ttk.Frame(tab)
        move.pack(fill="x", pady=(4, 0))
        self.move_picker = Segmented(move, MOVE_MODES, self.set_move_mode, "auto", height=round(px(26)))
        self.move_picker.pack(side="left", padx=(0, px(4)))
        Pill(move, self.redetect_mount, "重新识别", compact=True).pack(side="left")
        self.move_info = ttk.Label(maintenance, style="Muted.TLabel", wraplength=px(142), font=widgets.FONT)
        self.move_info.pack(side="right")
        self.sweep_info = ttk.Label(tab, style="Muted.TLabel", wraplength=px(282), font=widgets.FONT)
        self.sweep_info.pack(anchor="w", pady=4)
        catches = ttk.Frame(tab)
        catches.pack(fill="x", pady=(0, 4))
        Pill(catches, self.open_catch_viewer, "结算截图", compact=True).pack(side="left")
        Pill(catches, self.undo_catch, "撤销抓捕", compact=True).pack(side="left", padx=4)
        manual = tk.Menu(catches, tearoff=False, bg=C.FIELD, fg=C.TEXT,
                         activebackground=C.SELECTED, activeforeground=C.TEXT)
        add_catch = Pill(catches, lambda: manual.tk_popup(add_catch.winfo_rootx(),
                        add_catch.winfo_rooty() + add_catch.winfo_height()), "＋抓捕", compact=True)
        add_catch.pack(side="left")
        for label, prefix, shiny in (("异色", "异色", False), ("星彩", "星彩", False), ("闪光", "", True)):
            manual.add_command(label=label, command=lambda p=prefix, f=shiny: self.manual_catch(p, f))
        reminders = ttk.Frame(tab)
        reminders.pack(fill="x", pady=(0, px(4)))
        for key, label in SPECIAL_KIBO_OPTIONS:
            button = Pill(reminders, lambda key=key: self.toggle_special_kibo(key), compact=True)
            self.special_kibo_buttons[key] = button
            button.update_label(label, self.store.data[key])
            button.pack(side="left", padx=(0, px(4)))
        sound_menu = tk.Menu(reminders, tearoff=False, bg=C.FIELD, fg=C.TEXT,
                             activebackground=C.SELECTED, activeforeground=C.TEXT)
        sound_menu.add_command(label="选择 WAV 文件…", command=self.choose_alert_sound)
        sound_menu.add_command(label="试听", command=self.play_alert_sound)
        sound_menu.add_command(label="恢复默认提示音", command=self.reset_alert_sound)
        self.alert_sound_button = Pill(reminders, lambda: sound_menu.tk_popup(
            self.alert_sound_button.winfo_rootx(),
            self.alert_sound_button.winfo_rooty() + self.alert_sound_button.winfo_height()),
            "提示音", compact=True)
        self.alert_sound_button.pack(side="left")
        self.refresh_alert_sound_tip()
        self.sweep_list = self.make_list(tab, "暂无未扫点位")


    def build_routes_tab(self):
        """「路线」页：我的路线（画线、导入导出、分享码）+ 预设路线。"""
        tab = self.routes_tab
        ttk.Label(tab, text="我的路线", font=("Microsoft YaHei UI", 10, "bold")).pack(anchor="w")
        self.my_routes_info = ttk.Label(tab, style="Muted.TLabel", wraplength=px(250))
        self.my_routes_info.pack(anchor="w", pady=(0, 4))
        for buttons in (((self.toggle_draw_mode, "画线 / 编辑"), (self.import_route, "导入路线"),
                         (self.export_route, "导出路线")),
                        ((self.copy_route_share_code, "复制分享码"), (self.paste_route_share_code, "粘贴分享码"))):
            row = ttk.Frame(tab)
            row.pack(fill="x", pady=(0, 4))
            for command, label in buttons:
                button = Pill(row, command, label, compact=True)
                button.pack(side="left", padx=(0, px(4)))
                if label == "画线 / 编辑":
                    self.route_draw_button = button
        ttk.Label(tab, text="短路线复制分享码；长路线请「导出路线」",
                  style="Muted.TLabel", wraplength=px(250)).pack(anchor="w", pady=(0, 8))
        saved_head = self.saved_head = ttk.Frame(tab)
        saved_head.pack(fill="x")
        ttk.Label(saved_head, text="保存的路线", font=("Microsoft YaHei UI", 10, "bold")).pack(side="left")
        Pill(saved_head, self.begin_save_route, "＋ 保存当前路线", compact=True).pack(side="right")
        # 保存 / 重命名时出现的名称输入框
        self.saved_editor = ttk.Frame(tab)
        self.saved_name = tk.StringVar()
        self.saved_field = SearchField(self.saved_editor, self.saved_name, "路线名称")
        self.saved_field.icon.configure(text="✎")
        self.saved_field.pack(fill="x", pady=(px(4), px(4)))
        self.saved_field.entry.bind("<Return>", lambda _: self.commit_saved_name())
        self.saved_field.entry.bind("<Escape>", lambda _: self.cancel_saved_name())
        editor_buttons = ttk.Frame(self.saved_editor)
        editor_buttons.pack(fill="x")
        Pill(editor_buttons, self.commit_saved_name, "保存", kind="primary", compact=True).pack(side="left")
        Pill(editor_buttons, self.cancel_saved_name, "取消", compact=True).pack(side="left", padx=px(4))
        self.saved_editing = None  # ("new", 区域) 或 ("rename", 区域, 路线 id)
        self.saved_info = ttk.Label(tab, style="Muted.TLabel", wraplength=px(250))
        self.saved_info.pack(anchor="w", pady=(px(2), px(2)))
        # 保存的路线和预设路线放在同一个滚动列表里，小窗口也放得下
        self.preset_canvas, scrollbar = self.scroll_canvas(tab)
        scrollbar.pack(side="right", fill="y")
        self.preset_canvas.pack(fill="both", expand=True)
        self.saved_canvas = self.preset_canvas
        inner = tk.Frame(self.preset_canvas, bg=C.FIELD)
        window = self.preset_canvas.create_window(0, 0, window=inner, anchor="nw")
        self.preset_canvas.bind("<Configure>", lambda event: self.preset_canvas.itemconfigure(window, width=event.width))
        inner.bind("<Configure>", lambda _: self.preset_canvas.configure(
            scrollregion=self.preset_canvas.bbox("all")))
        self.saved_rows = tk.Frame(inner, bg=C.FIELD)
        self.saved_rows.pack(fill="x", pady=(px(2), px(6)))
        heading = tk.Frame(inner, bg=C.FIELD, padx=px(4))
        heading.pack(fill="x")
        tk.Label(heading, text="预设路线", font=("Microsoft YaHei UI", 10, "bold"), bg=C.FIELD,
                 fg=C.TEXT).pack(side="left")
        tk.Label(heading, text="点击路线名可叠加显示", font=widgets.FONT, bg=C.FIELD,
                 fg=C.MUTED).pack(side="left", padx=px(6))
        self.preset_rows = tk.Frame(inner, bg=C.FIELD)
        self.preset_rows.pack(fill="x")
        for widget in (inner, heading, *heading.winfo_children(), self.saved_rows, self.preset_rows):
            widget.bind("<MouseWheel>", lambda event: self.scroll_canvas_by_wheel(self.preset_canvas, event))
        self.saved_ui_key = None

    def scroll_canvas(self, parent):
        canvas = tk.Canvas(parent, bg=C.FIELD, highlightthickness=1, highlightbackground=C.BORDER,
                           width=1, height=1, yscrollincrement=round(px(12)))
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview, style="Thin.Vertical.TScrollbar")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.bind("<MouseWheel>", lambda event: self.scroll_canvas_by_wheel(canvas, event))
        canvas.bind("<Prior>", lambda _: canvas.yview_scroll(-1, "pages") or "break")
        canvas.bind("<Next>", lambda _: canvas.yview_scroll(1, "pages") or "break")
        canvas.configure(takefocus=True)
        return canvas, scrollbar

    @staticmethod
    def scroll_canvas_by_wheel(canvas, event):
        canvas.yview_scroll(-round(event.delta / 40), "units")
        return "break"

    def refresh_routes_ui(self):
        count = len(self.store.data["drawings"].get(self.region, ()))
        self.my_routes_info.configure(
            text=f"本图 {count} 条" if count else "本图还没有路线")
        self.refresh_saved_rows()
        self.refresh_preset_rows()

    def shown_presets(self, region):
        return (shown_route_presets(getattr(self, "route_presets", {}), self.store.data, region)
                + shown_saved_routes(self.store.data, region))

    # —— 保存的路线 ——
    def saved_routes(self, region=None):
        return self.store.data["saved_routes"].get(region or self.region, [])

    def find_saved_route(self, region, route_id):
        return next((entry for entry in self.saved_routes(region) if entry["id"] == route_id), None)

    def begin_save_route(self):
        if not self.drawings(self.region):
            self.status.set("本图还没有路线，先用「画线 / 编辑」画好再保存")
            return
        if len(self.saved_routes()) >= SAVED_ROUTE_LIMIT:
            self.status.set(f"本图已保存 {SAVED_ROUTE_LIMIT} 条路线，请先删除一些")
            return
        self.open_saved_editor(("new", self.region), f"我的路线 {len(self.saved_routes()) + 1}")

    def rename_saved_route(self, entry):
        self.open_saved_editor(("rename", entry["region"], entry["id"]), entry["name"])

    def open_saved_editor(self, editing, name):
        self.saved_editing = editing
        self.saved_name.set(name)
        self.saved_editor.pack(fill="x", after=self.saved_head)
        self.saved_field.entry.focus_set()
        self.saved_field.entry.selection_range(0, "end")

    def cancel_saved_name(self):
        self.saved_editing = None
        self.saved_editor.pack_forget()

    def commit_saved_name(self):
        editing = self.saved_editing
        if editing is None:
            return
        name = self.saved_name.get()
        data = self.store.data
        before = deepcopy((data["saved_routes"], data["shown_saved"]))
        try:
            if editing[0] == "new":
                region = editing[1]
                entry = save_route_snapshot(data, region, name, self.drawings(region))
                data["shown_saved"].setdefault(region, [])
                notice = f"已保存路线「{entry['name']}」（{len(entry['strokes'])} 条线）"
            else:
                _, region, route_id = editing
                entry = self.find_saved_route(region, route_id)
                from .store import clean_saved_name
                clean = clean_saved_name(name)
                if entry is None:
                    raise ValueError("路线已不存在")
                if not clean:
                    raise ValueError("名称不能为空")
                entry["name"] = clean
                notice = f"已重命名为「{clean}」"
            self.store.save()
        except ValueError as error:
            data["saved_routes"], data["shown_saved"] = before
            self.status.set(str(error))
            return
        except OSError as error:
            data["saved_routes"], data["shown_saved"] = before
            self.status.set(f"保存失败：{error}")
            return
        self.cancel_saved_name()
        self.saved_ui_key = None
        self.refresh_routes_ui()
        self.status.set(notice)

    def toggle_saved(self, route_id):
        toggle_saved_route(self.store.data, self.region, route_id)
        self.saved_routes_changed()

    def saved_routes_changed(self):
        try:
            self.store.save()
        except OSError as error:
            self.tracking_notice(f"保存失败：{error}")
        self.saved_ui_key = None
        self.refresh_saved_rows()
        self.sweep_lan_key = None
        self.drawings_changed()

    def delete_saved(self, entry):
        if not messagebox.askyesno("删除保存的路线", f"删除「{entry['name']}」？本图画的线不受影响。",
                                   parent=self.root):
            return
        removed = delete_saved_route(self.store.data, entry["region"], entry["id"])
        if removed is not None:
            self.saved_routes_changed()
            self.status.set(f"已删除保存的路线「{entry['name']}」")

    def share_saved(self, entry):
        try:
            code = encode_share_code(entry["region"], entry["strokes"], name=entry["name"])
        except ValueError as error:
            self.status.set(str(error))
            return
        self.write_route_clipboard(code)

    def export_saved(self, entry):
        path = filedialog.asksaveasfilename(
            parent=self.root, title="导出路线", initialfile=f"{entry['name']}{ROUTE_EXTENSION}",
            defaultextension=ROUTE_EXTENSION, filetypes=[("路线文件", f"*{ROUTE_EXTENSION}")])
        if not path:
            return
        try:
            write_route_file(path, entry["region"], entry["strokes"], name=entry["name"])
        except OSError:
            self.status.set("导出路线失败，请换个位置再试")
        except ValueError as error:
            self.status.set(f"导出路线失败：{error}")
        else:
            self.status.set(f"已导出「{entry['name']}」")

    def refresh_saved_rows(self):
        entries = self.saved_routes()
        shown = tuple(self.store.data["shown_saved"].get(self.region, ()))
        key = self.region, shown, tuple((e["id"], e["name"], len(e["strokes"])) for e in entries)
        if key == self.saved_ui_key:
            return
        self.saved_ui_key = key
        self.saved_info.configure(
            text=f"本图 {len(entries)} 条，点名称叠加显示" if entries
            else "画好路线后点「保存当前路线」，以后可随时显示、分享或载入编辑")
        for widget in self.saved_rows.winfo_children():
            widget.destroy()
        if not entries:
            ttk.Label(self.saved_rows, text="还没有保存的路线", style="Muted.TLabel").pack(anchor="w", padx=px(4))
        for entry in entries:
            selected = entry["id"] in shown
            background = C.SELECTED if selected else C.PANEL
            row = tk.Frame(self.saved_rows, bg=background, highlightthickness=1,
                           highlightbackground=C.BORDER, padx=px(6), pady=px(3))
            row.pack(fill="x", padx=px(3), pady=px(2))
            title = tk.Label(row, text=("✓ " if selected else "") + entry["name"],
                             font=("Microsoft YaHei UI", 10, "bold"), bg=background, fg=C.TEXT,
                             cursor="hand2", wraplength=px(252), takefocus=True, anchor="w", justify="left")
            title.pack(anchor="w")
            detail = tk.Label(row, text=f"{len(entry['strokes'])} 条线" + (f" · {entry['created']}" if entry["created"] else ""),
                              bg=background, fg=C.MUTED, cursor="hand2", wraplength=px(252))
            detail.pack(anchor="w")

            def highlight(active, widgets=(row, title, detail), selected=selected):
                fill = C.HOVER if active else C.SELECTED if selected else C.PANEL
                for widget in widgets:
                    widget.configure(bg=fill)

            for widget in (row, title, detail):
                widget.bind("<Enter>", lambda _, paint=highlight: paint(True))
                widget.bind("<Leave>", lambda _, paint=highlight: paint(False))
                widget.bind("<MouseWheel>", lambda event: self.scroll_canvas_by_wheel(self.saved_canvas, event))
                widget.bind("<Button-1>", lambda _, value=entry["id"]: self.toggle_saved(value))
            title.bind("<Return>", lambda _, value=entry["id"]: self.toggle_saved(value))
            if not selected:
                continue
            for actions_spec in ((("载入编辑", self.copy_preset_to_mine), ("重命名", self.rename_saved_route),
                                  ("删除", self.delete_saved)),
                                 (("复制分享码", self.share_saved), ("导出", self.export_saved))):
                actions = tk.Frame(row, bg=background)
                actions.pack(fill="x", pady=(px(2), 0))
                for label, command in actions_spec:
                    Pill(actions, lambda value=entry, command=command: command(value), label, compact=True,
                         kind="danger" if label == "删除" else "normal").pack(side="left", padx=(0, px(4)))

    def refresh_preset_rows(self):
        shown = tuple(self.store.data["shown_presets"].get(self.region, ()))
        key = self.region, shown
        if key == self.preset_ui_key:
            return
        self.preset_ui_key = key
        for widget in self.preset_rows.winfo_children():
            widget.destroy()
        available = [(pid, route) for pid, route in self.route_presets.items()
                     if route["region"] == self.region]
        if not available:
            ttk.Label(self.preset_rows, text="暂无预设路线", style="Muted.TLabel").pack(anchor="w")
        for pid, route in available:
            selected = pid in shown
            background = C.SELECTED if selected else C.PANEL
            row = tk.Frame(self.preset_rows, bg=background, highlightthickness=1,
                           highlightbackground=C.BORDER, padx=px(6), pady=px(3))
            row.pack(fill="x", padx=px(3), pady=px(2))
            name = ("✓ " if pid in shown else "") + route["name"]
            title = tk.Label(row, text=name, font=("Microsoft YaHei UI", 10, "bold"), bg=background,
                             fg=C.TEXT, cursor="hand2", wraplength=px(252), takefocus=True)
            title.pack(anchor="w")
            detail = tk.Label(row, text=f"{route['author']} · {len(route['strokes'])} 条",
                              bg=background, fg=C.MUTED, cursor="hand2", wraplength=px(252))
            detail.pack(anchor="w")
            def highlight(active, widgets=(row, title, detail), selected=selected):
                fill = C.HOVER if active else C.SELECTED if selected else C.PANEL
                for widget in widgets:
                    widget.configure(bg=fill)

            for widget in (row, title, detail):
                widget.bind("<Enter>", lambda _, paint=highlight: paint(True))
                widget.bind("<Leave>", lambda _, paint=highlight: paint(False))
                widget.bind("<MouseWheel>", lambda event: self.scroll_canvas_by_wheel(self.preset_canvas, event))
                widget.bind("<Button-1>", lambda _, value=pid: self.toggle_preset(value))
            title.bind("<Return>", lambda _, value=pid: self.toggle_preset(value))
            if pid not in shown:
                continue
            if description := route.get("description"):
                ttk.Label(row, text=description, style="Muted.TLabel", wraplength=px(250),
                          justify="left").pack(anchor="w", pady=(2, 0))
            actions = tk.Frame(row, bg=background)
            actions.pack(fill="x", pady=(px(2), px(4)))
            Pill(actions, lambda value=route: self.copy_preset_to_mine(value),
                 "复制到我的路线", compact=True).pack(side="left")
            if source := route.get("source"):
                Pill(actions, lambda url=source: webbrowser.open(url), "来源",
                     compact=True).pack(side="left", padx=4)

    def toggle_preset(self, preset_id):
        toggle_route_preset(self.store.data, self.region, preset_id)
        self.refresh_preset_rows()
        self.sweep_lan_key = None
        self.drawings_changed()

    def copy_preset_to_mine(self, preset):
        region = preset["region"]
        current = self.drawings(region)
        added = copy_preset_strokes(current, preset)
        if added:
            current.extend(added)
            self.remember_drawing(("import", region, {region: {stroke["id"] for stroke in added}}))
            self.drawings_changed()
        notice = f"已复制 {len(added)} 条"
        if blocked := len(preset["strokes"]) - len(added):
            notice += f"，{blocked} 条因上限未复制"
        self.status.set(notice)

    def sync_sweep_worker(self):
        flag = getattr(self.worker, "sweep_active", None)
        if flag is not None:
            (flag.set if self.sweep.enabled else flag.clear)()
        self.sync_mount_worker()

    def sync_mount_worker(self):
        worker = getattr(self, "worker", None)
        if worker is None:
            return
        mode = getattr(self, "move_mode", "auto")
        sweep = getattr(self, "sweep", None)
        sweep_on = bool(sweep.enabled) if sweep is not None else True
        tab_on = getattr(self, "current_tab", None) == "sweep"
        pending = bool(getattr(self, "mount_pending", False))
        worker.mount_detect_enabled = (mode == "auto") and (sweep_on or tab_on or pending)

    def sweep_stats(self, region):
        index = self.pois.get(region)
        key = self.sweep.version, index
        cached = self.sweep_stats_cache.get(region)
        if cached is None or cached[0] != key:
            cached = key, self.sweep.stats(region, index.points if index else ())
            self.sweep_stats_cache[region] = cached
        return cached[1]

    def explore_view(self, region):
        if region not in REGIONS or not self.sweep.visible:
            return None, None
        grid = self.sweep.grid(region)
        return self.sweep.version, grid.cells if grid.cells.any() else None

    def uncovered_view(self, region, zoom):
        if self.current_tab == "sweep" and zoom <= UNCOVERED_MAX_ZOOM:
            return self.sweep_stats(region)["uncovered"]
        return ()

    def map_catches(self, region):
        return [entry for entry in self.sweep.today_catches() if entry["region"] == region]

    def visible_catches(self, region):
        if region == self.region and self.search_allowed_ids is not None:
            return ()
        return self.map_catches(region)

    def refresh_sweep_ui(self):
        self.refresh_move_info()
        stats = self.sweep_stats(self.region)
        if self.sweep.can_undo_clear(self.region):
            self.sweep_undo_clear.pack(side="left", padx=px(4))
        else:
            self.sweep_undo_clear.pack_forget()
        self.sweep_record.update_label("扫图", self.sweep.enabled)
        self.sweep_show.update_label("已扫覆盖", self.sweep.visible)
        self.spawn_show.update_label("刷新区", self.store.data["show_spawn_range"])
        if hasattr(self, "overlay_sweep_button"):
            self.overlay_sweep_button.update_label("显示已扫区域", self.sweep.visible)
        for key, label in self.sweep_radii.items():
            mode = "步行" if key == "foot_radius" else "骑乘"
            label.configure(text=f"{mode} {getattr(self.sweep, key):g}米")
        covered = sum(stats[key][0] for key in ("kibo", "boss"))
        total = sum(stats[key][1] for key in ("kibo", "boss"))
        summary = self.sweep.catch_summary()
        fraction = self.sweep.area_fraction(self.region, self.source_pois.get(self.region))
        percentage = "—" if fraction is None else f"{fraction:.0%}"
        self.sweep_info.configure(text=f"已扫 {percentage} · 奇波/首领 {covered}/{total} · 北京时间 04:00 重置\n"
                                       f"今日特殊 {summary['total']}（异色 {summary['variant']} / "
                                       f"星彩 {summary['star']} / 闪光 {summary['shiny']}）")
        origin = (self.fix.x, self.fix.y) if self.fix else self.center
        distance = lambda p: math.hypot(p.x - origin[0], p.y - origin[1])
        points = sorted(stats["uncovered"], key=distance)
        self.set_list(self.sweep_list, points, [p.name for p in points],
                      [f"{distance(p) * METERS_PER_PIXEL[self.region]:.0f} 米" for p in points])

    def sweep_changed(self, *, save=True, coverage_only=False):
        self.sweep_lan_key = None
        if save:
            self.schedule_save()
        if not coverage_only:
            self.dirty_layers = True
            self.overlay_revision += 1
            if hasattr(self, "sweep") and hasattr(self.sweep, "_dirty_bounds"):
                self.sweep._dirty_bounds.clear()
        self.request_draw()
        if save:
            self.sweep_list_next = 0

    def toggle_sweep(self):
        self.sweep.set_enabled(not self.sweep.enabled)
        if self.sweep.enabled:
            self.resume_optional("刷奇波识别")
        self.sync_sweep_worker()
        self.sweep_changed()
        self.refresh_sweep_ui()

    def toggle_sweep_visibility(self):
        self.sweep.set_visible(not self.sweep.visible)
        self.sweep_changed()
        self.refresh_sweep_ui()

    def toggle_spawn_range(self):
        self.store.data["show_spawn_range"] = not self.store.data["show_spawn_range"]
        self.schedule_save()
        self.request_draw()
        self.refresh_sweep_ui()

    def build_spawn_layers(self, indexes):
        layers = {region: spawn_layer(region, index) for region, index in indexes.items()}
        self.worker.events.put(("spawn_ready", (indexes, layers)))

    def spawn_view(self, region):
        if self.store.data["show_spawn_range"] and region in self.spawn_layers:
            return self.spawn_revision, self.spawn_layers[region][0]
        return None, None

    def effective_mounted(self):
        return {"foot": False, "mount": True}.get(self.move_mode, self.detected_mounted)

    def refresh_move_info(self):
        if self.move_mode == "auto" and getattr(self, "mount_pending", False):
            self.move_info.configure(text="当前：识别中…（切回游戏后自动识别）")
            return
        state = "骑乘" if self.effective_mounted() else "步行"
        source = "自动识别" if self.move_mode == "auto" else "手动"
        self.move_info.configure(text=f"当前：{state}（{source}）")

    def update_detected_mount(self, mounted):
        self.mount_pending = False
        self.detected_mounted = mounted
        self.refresh_move_info()

    def set_move_mode(self, mode):
        self.move_mode = mode
        self.move_picker.set(mode)
        self.sync_mount_worker()
        self.refresh_move_info()

    def redetect_mount(self):
        # 不先假设成步行：等游戏回到前台、看清右下角按键后再更新（期间扫图沿用上一次的结果）。
        self.mount_pending = True
        reset = getattr(self.worker, "mount_reset", None)
        if reset is not None:
            reset.set()
        self.set_move_mode("auto")
        self.status.set("正在重新识别步行 / 骑乘，切回游戏画面即可")

    def change_sweep_radius(self, key, delta):
        current = getattr(self.sweep, key)
        setattr(self.sweep, key, clamp_sweep_radius(current + delta, current))
        self.sweep_changed()
        self.refresh_sweep_ui()

    def confirm_clear_sweep(self):
        region = self.region
        if messagebox.askyesno("刷奇波", "清空当前地图今天的扫图记录？", parent=self.root):
            self.clear_sweep(region)

    def clear_sweep(self, region=None):
        reset = self.sweep.ensure_fresh_day()
        if self.sweep.clear(region or self.region) or reset:
            self.sweep_changed()
            self.refresh_sweep_ui()

    def undo_clear_sweep(self, region=None):
        if self.sweep.ensure_fresh_day() or self.sweep.undo_clear(region or self.region):
            self.sweep_changed()
            self.refresh_sweep_ui()

    def manual_catch(self, prefix, shiny):
        x, y = (self.fix.x, self.fix.y) if self.fix else self.center
        self.sweep.add_catch(self.region, x, y, prefix=prefix, shiny=shiny, source="manual")
        self.sweep_changed()
        self.refresh_sweep_ui()
        self.refresh_catch_viewer()

    def undo_catch(self):
        entry = self.sweep.undo_catch()
        if entry:
            if entry["image"]:
                self.pending_catch_deletes.add(entry["image"])
            self.sweep_changed()
            self.refresh_catch_viewer()

    def record_catch(self, generation, fix, catch_id, action, result, frame):
        if generation != self.generation:
            return
        if action == "new":
            entry = self.sweep.add_catch(fix.region, fix.x, fix.y, result.name, result.prefix,
                                         result.shiny, catch_id=catch_id)
        else:
            entry = next((entry for entry in self.sweep.today_catches() if entry["id"] == catch_id), None)
            if entry is None:
                return
        try:
            image = save_catch_image(frame, entry["day"], catch_id, fix.region, result.name,
                                     self.catch_root, entry["image"])
        except OSError:
            logging.exception("抓捕截图保存失败")
            image = ""
        self.sweep.update_catch(catch_id, name=result.name, prefix=result.prefix,
                                shiny=result.shiny, image=image)
        self.sweep_changed()
        self.refresh_sweep_ui()
        self.refresh_catch_viewer()

    def open_catch_viewer(self):
        if self.catch_viewer is not None:
            return
        card = self.catch_viewer = self.floating_card()
        self.floating_header(card, "结算截图", self.close_catch_viewer)
        controls = tk.Frame(card, bg=C.CARD_ELEVATED)
        controls.pack(fill="x")
        self.catch_prev = Pill(controls, lambda: self.step_catch(-1), "‹ 上一张", compact=True,
                               background=C.CARD_ELEVATED)
        self.catch_next = Pill(controls, lambda: self.step_catch(1), "下一张 ›", compact=True,
                               background=C.CARD_ELEVATED)
        self.catch_prev.pack(side="left")
        self.catch_next.pack(side="left", padx=px(4))
        Pill(controls, self.jump_to_catch, "跳到位置", compact=True,
             background=C.CARD_ELEVATED).pack(side="right")
        self.catch_choice = ttk.Combobox(card, state="readonly")
        self.catch_choice.pack(fill="x", pady=5)
        self.catch_choice.bind("<<ComboboxSelected>>", lambda _: self.show_catch_image())
        self.catch_preview_size = None
        card.bind("<Configure>", self.resize_catch_viewer)
        self.catch_details = tk.Label(card, bg=C.CARD_ELEVATED, fg=C.MUTED, font=widgets.FONT)
        self.catch_details.bind("<Configure>", lambda event: self.catch_details.configure(wraplength=event.width))
        self.catch_details.pack(fill="x")
        self.catch_preview = ttk.Label(card, anchor="center", style="Elevated.TLabel")
        self.catch_preview.pack(fill="both", expand=True)
        card.place(relx=.5, rely=.5, relwidth=.92, relheight=.90, anchor="center")
        self.refresh_catch_viewer()

    def resize_catch_viewer(self, event):
        size = event.width, event.height
        if size != self.catch_preview_size:
            self.catch_preview_size = size
            self.show_catch_image()

    def close_catch_viewer(self):
        self.catch_viewer.destroy()
        self.catch_viewer = self.catch_photo = None
        self.catch_preview_pending = None
        self.catch_preview_token = object()

    def refresh_catch_viewer(self):
        if self.catch_viewer is None:
            return
        index = self.catch_choice.current()
        selected = self.gallery_catches[index]["id"] if index >= 0 else None
        self.gallery_catches = sorted(self.sweep.catches,
                                      key=lambda c: (c["day"], c["time"] < "04:00", c["time"]),
                                      reverse=True)
        self.catch_choice.configure(values=[f"{c['day']} {c['time']}  "
                                            f"{c['name'] or c['prefix'] or '闪光'} · {REGIONS[c['region']]}"
                                            for c in self.gallery_catches])
        if self.gallery_catches:
            self.catch_choice.current(next((i for i, c in enumerate(self.gallery_catches)
                                            if c["id"] == selected), 0))
        else:
            self.catch_choice.set("")
        self.show_catch_image()

    def step_catch(self, delta):
        target = self.catch_choice.current() + delta
        if 0 <= target < len(self.gallery_catches):
            self.catch_choice.current(target)
            self.show_catch_image()

    def show_catch_image(self):
        index = self.catch_choice.current()
        token = self.catch_preview_token = object()
        self.catch_photo = None
        self.catch_prev.set_enabled(index > 0)
        self.catch_next.set_enabled(0 <= index < len(self.gallery_catches) - 1)
        self.catch_details.configure(text="")
        if index < 0:
            self.catch_preview_pending = None
            self.catch_preview.configure(image="", text="暂无抓捕记录")
            return
        width, height = self.catch_preview_size or (self.canvas.winfo_width(), self.canvas.winfo_height())
        entry = self.gallery_catches[index]
        kind = " / ".join(part for part in (entry["prefix"], "闪光" if entry.get("shiny") else "") if part)
        self.catch_details.configure(text=f"{entry['day']} {entry['time']} · {REGIONS[entry['region']]} · {kind or entry['name']}")
        size = max(1, width - round(px(28))), max(1, height - round(px(142)))
        self.catch_preview_pending = token, entry["image"], size
        self.catch_preview.configure(image="", text="正在读取截图")
        self.start_catch_preview()

    def start_catch_preview(self):
        if getattr(self, "catch_preview_running", False) or self.catch_preview_pending is None:
            return
        token, relative, size = self.catch_preview_pending
        self.catch_preview_pending = None
        self.catch_preview_running = True
        root, events = self.catch_root, self.worker.events

        def load_preview():
            image, notice = None, "无本地截图"
            try:
                path = catch_image_path(relative, root)
                if path is not None:
                    with Image.open(path) as source:
                        source.draft("RGB", size)
                        source.thumbnail(size, Image.Resampling.LANCZOS)
                        image = source.convert("RGB")
                    notice = ""
            except FileNotFoundError:
                notice = "截图已移除"
            except Exception:
                logging.exception("读取抓捕截图失败")
                notice = "截图读取失败"
            finally:
                events.put(("catch_preview", (token, image, notice)))

        Thread(target=load_preview, daemon=True, name="抓捕截图预览").start()

    def finish_catch_preview(self, token, image, notice):
        self.catch_preview_running = False
        if self.catch_viewer is not None and token is self.catch_preview_token:
            self.catch_photo = ImageTk.PhotoImage(image, master=self.root) if image is not None else None
            self.catch_preview.configure(image=self.catch_photo or "", text=notice)
        self.start_catch_preview()

    def jump_to_catch(self):
        index = self.catch_choice.current()
        if index < 0:
            return
        entry = self.gallery_catches[index]
        self.close_catch_viewer()
        if entry["region"] != self.region:
            self.choose(entry["region"])
        self.jump(Point(entry["id"], entry["name"] or entry["prefix"] or "闪光", CATCH_CATEGORY,
                        entry["x"], entry["y"]))

    @staticmethod
    def pin_bitmap(category, done, style):
        image = pin(category, done, style)
        if widgets.SCALE > 1.05:
            size = round(image.width * widgets.SCALE)
            image = image.resize((size, size), resample=3)
        return image

    def pin_image(self, category, done=False):
        key = category, done
        if key not in self.pin_images:
            image = self.pin_bitmap(*key, self.pin_style())
            self.pin_images[key] = ImageTk.PhotoImage(image, master=self.root)
        return self.pin_images[key]

    def make_list(self, parent, empty_title="", empty_hint=""):
        listing = DarkList(parent, lambda i: self.jump(listing.points[i]), self.pin_image, empty_title, empty_hint)
        return listing

    def set_list(self, listing, points, labels, suffixes=None):
        selected = next((i for i, point in enumerate(points) if point == self.selected), None)
        listing.points = points
        suffixes = suffixes if suffixes is not None else ("",)*len(points)
        done = self.done
        listing.set_rows((Row(label, point.category, suffix, done=point.id in done)
                          for point, label, suffix in zip(points, labels, suffixes)), selected)

    def layout_sidebar(self):
        collapsed = self.store.data["collapsed"]
        self.sidebar_button.update_label("▶ 侧栏" if collapsed else "◀ 侧栏")
        if collapsed:
            self.sidebar.pack_forget()
            self.sidebar_edge.pack_forget()
        else:
            self.sidebar.pack(side="left", fill="y", before=self.canvas)
            self.sidebar_edge.pack(side="left", fill="y", before=self.canvas)

    def toggle_sidebar(self):
        self.store.data["collapsed"] = not self.store.data["collapsed"]
        self.layout_sidebar()
        self.schedule_save()

    def rebuild_filters(self):
        index = self.pois.get(self.region)
        points = (index.points if index else ()) + tuple(self.extra_points())
        totals = Counter(p.category for p in points)
        done = self.done
        completed = Counter(p.category for p in points if p.id in done)
        filters = self.store.data["filters"]
        categories = totals.keys() | {"自定义标记"}
        self.hide_done_button.update_label("隐藏已完成 (H)", self.hide_done.get())
        self.filter_actions = []
        rows = []
        for header, group in layer_groups(categories, totals, completed, lambda c: enabled(c, filters)):
            rows.append(Row(header.label, toggle=header.toggle, color=header.color, header=True,
                            suffix="全关" if header.toggle else "全开"))
            self.filter_actions.append(tuple(row.category for row in group))
            for row in group:
                rows.append(row)
                self.filter_actions.append((row.category,))
        self.filters.set_rows(rows, self.filters.selected)

    def click_filter(self, index):
        categories = self.filter_actions[index]
        value = not self.filters.rows[index].toggle
        self.store.data["filters"].update(dict.fromkeys(categories, value))
        self.layers_changed()

    def toggle_hide_done(self):
        self.hide_done.set(not self.hide_done.get())
        self.change_hide()

    def change_hide(self):
        self.store.data["hide_done"] = self.hide_done.get()
        if self.hide_done.get() and self.selected and self.selected.id in self.done:
            self.select_point(None)
        self.layers_changed()

    def region_layers(self):
        return tuple(self.store.data.get(key, True) for key in REGION_LAYER_KEYS)

    def pin_style(self):
        return GAME_PIN_STYLE if self.store.data.get("game_icons", True) else LEGACY_PIN_STYLE

    def refresh_pin_style(self):
        self.game_icons_button.update_label("游戏图标", self.store.data["game_icons"])
        pin.cache_clear()
        self.pin_images.clear()
        if self.lan:
            self.lan.pin_style = self.pin_style()
            self.lan.refresh_icons()
        self.overlay_revision += 1
        self.dirty_layers = True

    def toggle_game_icons(self):
        self.store.data["game_icons"] = not self.store.data["game_icons"]
        self.refresh_pin_style()
        self.schedule_save()
        self.rebuild_filters()
        self.refresh_search()
        self.select_point(self.selected)
        self.request_draw()

    def sync_region_buttons(self):
        for button, label, enabled in zip(self.region_buttons, ("边界", "地名", "外缘"), self.region_layers()):
            button.update_label(label, enabled)

    def toggle_region_layer(self, key):
        self.store.data[key] = not self.store.data[key]
        self.sync_region_buttons()
        self.schedule_save()
        self.request_draw()

    def layers_changed(self):
        self.overlay_revision += 1
        self.lan_dirty = True
        self.schedule_save()
        self.rebuild_filters()
        self.dirty_layers = True
        self.publish_minimap_done_targets()
        self.refresh_nearby()
        self.request_draw()

    def export_progress(self):
        """导出完成记录和自定义标记（用户点按钮才弹出保存对话框）。"""
        from tkinter import filedialog
        from .store import beijing_now
        name = f"APbetterMap进度-{beijing_now()[:10]}.json"
        path = filedialog.asksaveasfilename(parent=self.root, title="导出进度", initialfile=name,
                                            defaultextension=".json", filetypes=[("进度文件", "*.json")])
        if not path:
            return
        try:
            self.store.data["sweep"] = self.sweep.to_data()
            done, markers = self.store.export_to(path)
            self.status.set(f"已导出进度：{done} 个完成记录、{markers} 个自定义标记")
        except (OSError, ValueError):
            logging.exception("导出进度失败")
            self.status.set("导出进度失败，请换个位置再试")

    def import_progress(self):
        """导入并合并进度：只会新增，不会删掉现有记录；导入前自动另存一份当前存档。"""
        from tkinter import filedialog
        path = filedialog.askopenfilename(parent=self.root, title="导入进度",
                                          filetypes=[("进度文件", "*.json")])
        if not path:
            return
        try:
            done, markers = self.store.import_from(path, current_sweep=self.sweep.to_data())
        except OSError as error:
            logging.warning("导入进度失败：%s", error)
            self.status.set(self.store.notice if self.store.primary_unread else "导入失败：无法读取或保存进度")
            return
        except ValueError as error:
            logging.warning("导入进度失败：%s", error)
            self.status.set("导入失败：不是有效的进度文件")
            return
        self.refresh_import()
        if self.store.import_routes_full:
            self.show_route_limit()
            self.status.set("已导入进度，超出上限的路线未导入")
        else:
            self.status.set(f"已导入进度：新增 {done} 个完成记录、{markers} 个自定义标记")

    def refresh_import(self):
        for region in self.source_pois:
            self.update_poi_index(region)
        previous = self.sweep
        self.sweep = SweepTracker.from_data(self.store.data["sweep"], store=self.store)
        if self.sweep.day == previous.day:
            self.sweep._cleared_today.update(previous._cleared_today)
        self.cleanup_catch_images()
        self.sweep_stats_cache.clear()
        self.sync_sweep_worker()
        self.sync_auto_done()
        self.sync_special_kibo()
        self.sweep_changed()
        self.refresh_sweep_ui()
        self.refresh_catch_viewer()
        self.drawings_dirty = True
        self.refresh_extras()
        self.layers_changed()
        self.select_point(None)

    def report_migration(self, message):
        if self.migration_notice_timer is not None:
            self.root.after_cancel(self.migration_notice_timer)
        self.migration_notice.set(message)
        self.migration_notice_timer = self.root.after(6000, self.clear_migration_notice)

    def clear_migration_notice(self):
        self.migration_notice_timer = None
        self.migration_notice.set("")

    def search_migration(self, manual=False):
        if not manual and not migrate.should_discover(self.store, self.settings):
            return
        self.migration_manual = self.migration_manual or manual
        if self.migration_search is not None:
            return
        self.close_migration_card()
        future = self.migration_search = Future()

        def search():
            try:
                future.set_result(migrate.find_previous(self.store.path.parent.parent))
            except Exception as error:
                future.set_exception(error)

        Thread(target=search, daemon=True, name="查找旧版本进度").start()

    def poll_migration(self):
        future = self.migration_search
        if future is None or not future.done():
            return
        self.migration_search = None
        manual, self.migration_manual = self.migration_manual, False
        try:
            candidate = future.result()
        except Exception:
            logging.exception("查找旧版本进度失败")
            if manual:
                self.report_migration("查找旧版本进度失败")
            return
        if candidate and (manual or migrate.should_discover(self.store, self.settings)):
            self.show_migration_card(candidate, manual)
        elif manual:
            self.report_migration("没有找到旧版本的进度")

    def show_migration_card(self, candidate, manual):
        self.close_migration_card()
        card = self.migration_card = self.floating_card()
        self.migration_card_manual = manual
        self.floating_header(card, "发现旧版本的进度", self.close_migration_card)
        details = (f"{candidate.folder}\n{candidate.done} 个完成记录 · {candidate.markers} 个自定义标记"
                   f" · {candidate.routes} 条路线 · {candidate.catches} 条抓捕")
        self.migration_detail = tk.Label(card, text=details, bg=C.CARD_ELEVATED, fg=C.MUTED, justify="left",
                 font=("Microsoft YaHei UI", 10))
        self.migration_detail.pack(anchor="w", pady=(px(6), 0))
        actions = tk.Frame(card, bg=C.CARD_ELEVATED)
        actions.pack(anchor="w", pady=(8, 0))
        Pill(actions, lambda: self.import_previous(candidate), "导入", kind="primary",
             background=C.CARD_ELEVATED).pack(side="left")
        Pill(actions, self.dismiss_migration, "不用了", background=C.CARD_ELEVATED).pack(side="left", padx=6)
        self.place_migration_card()
        card.lift()

    def place_migration_card(self):
        self.migration_card.place(relx=.5, y=px(12), anchor="n")
        self.fit_floating_copy(self.migration_card, self.migration_detail)

    def close_migration_card(self):
        if self.migration_card is not None:
            self.migration_card.destroy()
            self.migration_card = None

    def dismiss_migration(self):
        try:
            migrate.finish(self.settings)
        except OSError:
            logging.exception("保存旧版本进度导入选择失败")
            self.report_migration("保存导入选择失败，请重试")
        else:
            self.close_migration_card()

    def import_previous(self, candidate):
        adopt = not self.store.has_progress()
        keys = {key: self.overlay.settings[key] for key in ("hotkey", "done_hotkey")}
        geometry = self.settings["geometry"]
        try:
            payload, old_settings = migrate.load_previous(candidate)
            done, markers = self.store.import_data(payload, adopt_settings=adopt,
                                                   current_sweep=self.sweep.to_data(),
                                                   migration_root=candidate.folder)
        except (OSError, ValueError):
            logging.exception("导入旧版本进度失败")
            self.report_migration("导入旧版本进度失败")
            return
        self.close_migration_card()
        try:
            migrate.finish(self.settings, old_settings if adopt else None)
        except OSError:
            logging.exception("保存旧版本设置失败")
            message = "已导入旧版本进度，但保存导入设置失败"
        else:
            message = f"已导入旧版本进度：新增 {done} 个完成记录、{markers} 个自定义标记"
        if adopt:
            self.apply_migrated_settings(keys, geometry)
        self.refresh_import()
        if self.store.import_routes_full:
            self.show_route_limit()
            message += " · " + ROUTE_LIMIT_NOTICE
        self.report_migration(message)

    def apply_migrated_settings(self, keys, geometry):
        data = self.store.data
        self.hide_done.set(data["hide_done"])
        self.sync_region_buttons()
        self.refresh_pin_style()
        self.layout_sidebar()
        if C.name != data["theme"]:
            self.toggle_theme()
        self.root.wm_attributes("-topmost", data["main_topmost"])
        self.topmost_button.update_label("📌", data["main_topmost"])
        self.apply_main_opacity()
        target = self.settings["geometry"]
        if target != geometry and geometry_on_screen(target):
            try:
                self.root.geometry(target)
            except tk.TclError:
                logging.warning("旧版本窗口尺寸无效：%s", target)
        choice = self.settings["region"]
        if choice not in REGIONS:
            choice = "auto"
        region = self.settings["last_region"] if choice == "auto" else choice
        if region not in REGIONS:
            region = self.region if self.region in REGIONS else next(iter(REGIONS))
        self.set_region(region, remember_zoom=False)
        self.region_picker.set(choice)
        self.choose(choice)
        self.zoom = data["zooms"]["main"].get(region, min(5, max(.08, self.settings["zoom"])))
        self.overlay.settings["zoom"] = data["zooms"]["overlay"].get(region, self.overlay.settings["zoom"])
        self.cancel_hotkey_capture()
        changed = {key: self.overlay.settings[key] for key in keys
                   if self.overlay.settings[key] != keys[key]}
        for key in changed:
            buttons, _, binding = self.hotkey_control(key)
            binding.stop()
            for button in buttons:
                button.update_label(changed[key])
        for key, combo in changed.items():
            self.apply_hotkey_combo(key, combo)
        self.overlay_changed()

    def schedule_save(self):
        if self.save_pending is None:
            self.save_pending = self.root.after(1200, self.flush_store)

    def flush_store(self):
        self.save_pending = None
        try:
            if self.sweep.ensure_fresh_day():
                self.sweep_changed(save=False)
            self.store.data["sweep"] = self.sweep.to_data()
            self.store.save()
        except OSError:
            logging.exception("保存用户数据失败")
            delays = (2000, 5000, 15000, 30000)
            delay = delays[min(self.save_failures, len(delays) - 1)]
            self.save_failures += 1
            self.save_pending = self.root.after(delay, self.flush_store)
            self.tracking_notice(self.store.notice if self.store.primary_unread else "保存失败，稍后自动重试")
            return False
        if self.save_failures:
            self.tracking_notice("进度已保存")
        self.save_failures = 0
        self.cleanup_catch_images()
        return True

    def cleanup_catch_images(self):
        referenced = {entry["image"] for entry in self.store.data["sweep"]["catches"]}
        self.pending_catch_deletes.difference_update(referenced)
        for image in tuple(self.pending_catch_deletes):
            if delete_catch_image(image, self.catch_root):
                self.pending_catch_deletes.remove(image)

    @property
    def done(self):
        return self.store.done(self.region)

    def extra_points(self, region=None):
        return [Point(entry["id"], entry["name"], "自定义标记", entry["x"], entry["y"])
                for entry in self.store.data["markers"].get(region or self.region, ())]

    def refresh_extras(self, refresh_search=True):
        self.overlay_revision += 1
        self.lan_dirty = True
        extras = self.extra_points()
        markers = [p for p in extras if p.category == "自定义标记"]
        self.set_list(self.marker_list, markers, (p.name for p in markers))
        if refresh_search:
            self.sync_hidden_button()
            self.rebuild_filters()
            self.refresh_search()

    def update_poi_index(self, region):
        index = self.source_pois.get(region)
        if index is not None:
            hidden = self.store.hidden(region)
            self.pois[region] = POIIndex(p for p in index.points if p.id not in hidden) if hidden else index

    def sync_hidden_button(self):
        count = len(self.store.hidden(self.region))
        if count:
            self.restore_hidden_button.update_label(f"恢复隐藏的点位 ({count})")
            self.restore_hidden_button.pack(side="left")
        else:
            self.restore_hidden_button.pack_forget()

    def hidden_points_changed(self):
        self.update_poi_index(self.region)
        self.publish_minimap_done_targets()
        self.select_point(None)
        self.refresh_extras()
        self.last_nearby = float("-inf")
        self.refresh_nearby()
        self.schedule_save()

    def hide_selected_point(self):
        point = self.selected
        if point and point.category not in ("自定义标记", CATCH_CATEGORY):
            self.store.hide_point(self.region, point.id)
            if self.done_flash == (self.region, point):
                self.cancel_done_feedback()
            self.hidden_points_changed()

    def restore_hidden_points(self):
        self.store.restore_hidden(self.region)
        self.hidden_points_changed()

    def schedule_search(self, *_):
        self.cancel_search_refresh()
        if self.query.get().strip():
            self.search_timer = self.root.after(150, self.refresh_search)
        else:
            self.refresh_search()

    def cancel_search_refresh(self):
        timer = getattr(self, "search_timer", None)
        if timer is not None:
            self.root.after_cancel(timer)
            self.search_timer = None

    def refresh_search(self):
        self.cancel_search_refresh()
        query = self.query.get().strip()
        index = self.pois.get(self.region)
        if query:
            extra = (p for p in self.extra_points() if query.casefold() in p.name.casefold()
                     or query.casefold() in p.category.casefold())
            results = list(extra)
            if index:
                results.extend(index.search(query))
        else:
            results = []
        visible = results[:200]
        self.search_list.empty_title = f"未找到「{query}」" if query else "搜索当前地图"
        self.search_list.empty_hint = "试试其他名称或切换地图" if query else "输入名称或分类，按回车定位"
        self.set_list(self.search_list, visible, (p.name for p in visible), (p.category for p in visible))
        if not visible:
            self.search_list.paint()
        self.search_count.configure(text=f"共 {len(results)} 项")
        self.search_map_filter.set_enabled(bool(results))
        if not results:
            self.search_map_only = False
        self.search_map_filter.update_label("仅地图显示", self.search_map_only)
        self.search_feedback.set(f"还有 {len(results) - len(visible)} 项，请细化搜索" if len(results) > len(visible) else "")
        allowed = {p.id for p in results} if self.search_map_only else None
        if allowed != self.search_allowed_ids:
            self.search_allowed_ids = allowed
            self.dirty_layers = True
            self.overlay_revision += 1
            self.request_draw()

    def toggle_search_map_filter(self):
        self.search_map_only = not self.search_map_only
        self.refresh_search()

    def refresh_nearby(self):
        if self.current_tab != "nearby":
            return
        now = perf_counter()
        if now-self.last_nearby < .5 or not self.nearby_tab.winfo_viewable():
            return
        self.last_nearby = now
        index = self.pois.get(self.region)
        located = self.fix is not None
        origin = (self.fix.x, self.fix.y) if located else self.center
        filters, done = self.store.data["filters"], self.done
        inputs = self.region, index, located, filters, done
        previous = getattr(self, "nearby_view", None)
        if previous and inputs == previous[0] and math.dist(origin, previous[1]) <= 8:
            return
        self.nearby_view = (self.region, index, located, filters.copy(), done), origin
        title = "按角色位置由近到远" if located else "未定位 · 按视野中心计算"
        hidden = sum(not enabled(category, filters) for category in {p.category for p in index.points}) if index else 0
        if hidden:
            title += f"\n图层已隐藏 {hidden} 类"
        self.nearby_label.configure(text=title)
        hits = index.nearby(*origin, filters, done) if index else []
        self.set_list(self.nearby_list, [p for p, _, _ in hits],
                      (p.name for p, _, _ in hits),
                      (f"{distance * METERS_PER_PIXEL[self.region]:.0f} 米 · {angle}"
                       if self.region in METERS_PER_PIXEL else f"{distance:.0f} 像素 · {angle}"
                       for _, distance, angle in hits))

    def ensure_sidebar(self):
        if self.store.data["collapsed"]:
            self.toggle_sidebar()

    def focus_search(self, _):
        self.ensure_sidebar()
        self.show_tab("search")
        self.search_entry.focus_set()
        return "break"

    def jump_first(self):
        if getattr(self, "search_timer", None) is not None:
            self.refresh_search()
        if self.search_list.points:
            self.jump(self.search_list.points[0])

    def jump(self, point):
        self.center = self.clamped(point.x, point.y)
        self.follow = False
        self.update_follow()
        if self.fix is None:
            self.preview_zoom = max(.4, self.view_zoom())
        else:
            self.zoom = max(.4, self.zoom)
        self.select_point(point)

    def select_point(self, point):
        self.selected = point
        self.detail_icon.pack_forget()
        for button in (self.done_button, self.center_button, self.rename_button, self.delete_button,
                       self.hide_point_button):
            button.pack_forget()
        if point is None:
            self.detail_title.configure(text="点击点位查看详情")
            self.detail_text.pack_forget()
            self.detail_actions.pack_forget()
        else:
            is_done = point.id in self.done
            self.detail_icon.configure(image=self.pin_image(point.category, is_done))
            self.detail_icon.pack(side="left", anchor="n", padx=(0, 8), before=self.detail_title)
            self.detail_title.configure(text=point.name)
            self.detail_text.pack(fill="x", padx=px(10), pady=(0, px(6)))
            self.detail_actions.pack(fill="x", padx=px(8), pady=(0, px(8)))
            state = "已完成" if is_done else "未完成"
            lines = []
            if self.fix is not None and self.fix.region == self.region:
                meters = METERS_PER_PIXEL.get(self.region)
                distance = math.hypot(point.x-self.fix.x, point.y-self.fix.y)
                lines.append(f"距离 {distance*meters:.0f} 米" if meters else f"距离 {distance:.0f}")
            lines.append(f"坐标 {point.x:.0f}, {point.y:.0f}")
            category = point.category if point.category in ("自定义标记", CATCH_CATEGORY) else f"{point.category} · {state}"
            self.detail.set(category + "\n" + " · ".join(lines))
            if point.category == "自定义标记":
                self.rename_button.pack(side="left")
                self.delete_button.pack(side="left", padx=6)
            elif point.category != CATCH_CATEGORY:
                self.done_button.kind = "normal" if is_done else "primary"
                self.done_button.update_label("取消完成" if is_done else "✓ 标记完成")
                self.done_button.pack(side="left")
            self.center_button.pack(side="left", padx=6 if point.category != "自定义标记" else 0)
            if point.category not in ("自定义标记", CATCH_CATEGORY):
                self.hide_point_button.pack(side="right")
        for listing in (self.search_list, self.nearby_list, self.marker_list):
            selected = next((i for i, candidate in enumerate(listing.points) if candidate == point), None)
            listing.set_rows((Row(row.label, row.category, row.suffix, done=candidate.id in self.done)
                              for row, candidate in zip(listing.rows, listing.points)), selected)
        self.dirty_layers = True
        self.request_draw()

    def toggle_selected(self):
        point = self.selected
        if point and point.category not in ("自定义标记", CATCH_CATEGORY):
            self.toggle_completion(point)

    def toggle_completion(self, point):
        is_done = point.id not in self.done
        self.store.set_done(self.region, point.id, is_done)
        if not is_done:
            self.remember_auto_undo(self.region, point.id)
        self.undo_stack.append((self.region, point.id, not is_done))
        self.schedule_save()
        self.refresh_completion(is_done and self.selected == point)

    def done_space(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, Pill, DarkList)):
            return None
        if self.selected and self.selected.category not in ("自定义标记", CATCH_CATEGORY):
            self.toggle_selected()
            return "break"
        return None

    def mark_nearby_done(self, now):
        if self.fix is None or self.fix.region != self.region:
            self.show_done_feedback("还没定位到角色", now)
            return
        candidate = nearest_done_candidate(self.pois.get(self.region), self.fix, self.region,
                                           self.store.data["filters"], self.done)
        if candidate:
            point, distance = candidate
            self.toggle_completion(point)
            self.last_hotkey_mark = now, self.undo_stack[-1], point
            self.show_done_feedback(f"✓ 已完成：{point.name}（{distance:.0f} 米）", now, point)
            return
        if self.undo_hotkey_mark(now):
            return
        self.show_done_feedback(f"附近 {DONE_RADIUS_METERS} 米内没有未完成的点", now)

    def mark_auto_done(self, generation, fix, hint, sampled):
        now = perf_counter()
        if (not self.store.data["auto_done"] or generation != self.generation
                or now - sampled > FIX_MAX_AGE):
            return
        excluded = self.done | self.auto_undone.get(self.region, set())
        candidate = nearest_auto_candidate(self.pois.get(self.region), fix, self.region,
                                           self.store.data["filters"], excluded, hint)
        if candidate is None:
            logging.debug("自动标记：附近没有匹配的未完成点（%s）", hint)
            return
        point, distance = candidate
        self.toggle_completion(point)
        self.auto_marked.add((self.region, point.id))
        self.last_hotkey_mark = now, self.undo_stack[-1], point
        self.show_done_feedback(f"✓ 自动标记：{point.name}（{distance:.0f} 米）", now, point)

    def mark_minimap_auto_done(self, generation, region, point_id, sampled):
        now = perf_counter()
        if (not self.store.data["auto_done"] or generation != self.generation
                or region != self.region or now - sampled > FIX_MAX_AGE):
            return False
        index = self.pois.get(region)
        if index is None or point_id in self.store.hidden(region):
            return False
        excluded = self.done | self.auto_undone.get(region, set())
        if point_id in excluded:
            return False
        point = next((p for p in index.points if p.id == point_id), None)
        if (point is None or point.category not in MINIMAP_AUTO_CATEGORIES
                or not enabled(point.category, self.store.data["filters"])):
            return False
        self.toggle_completion(point)
        self.auto_marked.add((region, point.id))
        self.last_hotkey_mark = now, self.undo_stack[-1], point
        batch = getattr(self, "minimap_feedback_batch", None)
        if batch is not None and batch[1] == region and now - batch[0] <= 0.8:
            points = [*batch[2], point]
            self.minimap_feedback_batch = batch[0], region, points
            message = f"✓ 自动标记：{points[0].name} 等 {len(points)} 处"
        else:
            self.minimap_feedback_batch = now, region, [point]
            meters = METERS_PER_PIXEL.get(region)
            if self.fix is not None and self.fix.region == region and meters is not None:
                distance = math.hypot(point.x - self.fix.x, point.y - self.fix.y) * meters
                message = f"✓ 自动标记：{point.name}（{distance:.0f} 米）"
            else:
                message = f"✓ 自动标记：{point.name}"
        self.show_done_feedback(message, now, point)
        return True

    def remember_auto_undo(self, region, point_id):
        if (region, point_id) in getattr(self, "auto_marked", ()):
            self.auto_undone.setdefault(region, set()).add(point_id)

    def undo_hotkey_mark(self, now):
        if self.last_hotkey_mark is None:
            return False
        marked_at, entry, point = self.last_hotkey_mark
        if now - marked_at > DONE_UNDO_SECONDS or entry[0] != self.region or point.id not in self.done:
            return False
        for index in range(len(self.undo_stack) - 1, -1, -1):
            change = self.undo_stack[index]
            if change is entry:
                del self.undo_stack[index]
                self.last_hotkey_mark = None
                self.minimap_feedback_batch = None
                self.store.set_done(self.region, point.id, False)
                self.remember_auto_undo(self.region, point.id)
                self.schedule_save()
                self.refresh_completion(False)
                self.show_done_feedback(f"已取消完成：{point.name}", now, point)
                return True
            if change[:2] == entry[:2]:
                break
        return False

    def show_done_feedback(self, message, now, point=None):
        if self.done_feedback_timer is not None:
            self.root.after_cancel(self.done_feedback_timer)
        self.done_feedback.set(message)
        self.overlay.show_toast(message, now + DONE_FEEDBACK_MS / 1000)
        self.done_flash = (self.region, point) if point else None
        self.request_draw()
        self.done_feedback_timer = self.root.after(DONE_FEEDBACK_MS, self.clear_done_feedback)

    def clear_done_feedback(self):
        self.done_feedback_timer = None
        self.minimap_feedback_batch = None
        self.done_feedback.set("")
        self.done_flash = None
        self.request_draw()

    def cancel_done_feedback(self):
        if self.done_feedback_timer is not None:
            self.root.after_cancel(self.done_feedback_timer)
        self.clear_done_feedback()

    def undo_last(self):
        """撤销最近一次完成记录操作；画线模式下撤销画线。"""
        if getattr(self, "deleted_marker", None) is not None:
            return self.undo_marker_delete()
        if self.draw_mode:
            return self.undo_drawing()
        if not self.undo_stack:
            self.status.set("没有可以撤销的操作")
            return "break"
        region, point_id, was_done = self.undo_stack[-1]
        if point_id is None:
            if self.save_region_done(region, self.store.done(region) | was_done):
                self.undo_stack.pop()
                self.last_nearby = float("-inf")
                self.refresh_completion(False)
                self.status.set(f"已恢复 {len(was_done)} 条完成记录")
            return "break"
        previous = point_id in self.store.done(region)
        self.store.set_done(region, point_id, was_done)
        try:
            self.store.save()
        except OSError as error:
            self.store.set_done(region, point_id, previous)
            self.tracking_notice(f"保存失败：{error}")
            return "break"
        self.undo_stack.pop()
        self.minimap_feedback_batch = None
        if not was_done:
            self.remember_auto_undo(region, point_id)
        index = self.pois.get(region)
        name = next((p.name for p in index.points if p.id == point_id), "点位") if index else "点位"
        self.refresh_completion(False)
        self.status.set(f"已撤销：{name} → {'已完成' if was_done else '未完成'}")
        return "break"

    def save_region_done(self, region, ids):
        previous = self.store.done(region)
        self.store.replace_done(region, ids)
        try:
            self.store.save()
        except OSError as error:
            self.store.replace_done(region, previous)
            self.tracking_notice(f"保存失败：{error}")
            return False
        return True

    def clear_region_done(self):
        region = self.region
        done = self.store.done(region)
        if not done:
            self.status.set("本图没有完成记录")
            return
        if not messagebox.askyesno(
                "清空本图完成记录",
                f"将清空「{REGIONS[region]}」的 {len(done)} 条完成记录。可先用「导出进度」备份。\n\n确定清空？",
                parent=self.root):
            return
        done = self.store.done(region)
        if done and self.save_region_done(region, ()):
            self.undo_stack.append((region, None, done))
            if self.draw_mode:
                self.set_draw_mode(None)
            self.last_hotkey_mark = None
            self.last_nearby = float("-inf")
            self.refresh_completion(False)
            self.cancel_done_feedback()
            self.status.set(f"已清空 {len(done)} 条完成记录，按 Ctrl+Z 可撤销")
            self.canvas.focus_set()

    def update_undo_button(self):
        if self.undo_stack:
            if not self.undo_button.winfo_manager():
                self.undo_button.pack(side="right", before=self.detail_title)
        else:
            self.undo_button.pack_forget()

    def refresh_completion(self, hide_selected):
        self.overlay_revision += 1
        self.lan_dirty = True
        self.publish_minimap_done_targets()
        self.update_undo_button()
        self.select_point(None if hide_selected and self.hide_done.get() else self.selected)
        self.rebuild_filters()
        self.refresh_nearby()

    # —— 自定义标记分享 / 导入导出 ——
    def copy_marker_code(self):
        try:
            code = encode_marker_code(self.region, self.store.markers(self.region))
        except ValueError as error:
            self.status.set(str(error))
            return
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(code)
        except tk.TclError:
            self.status.set("无法写入剪贴板")
        else:
            self.status.set(f"已复制 {len(self.store.markers(self.region))} 个标记的分享码")

    def paste_marker_code(self):
        try:
            text = self.root.clipboard_get()
        except tk.TclError:
            text = ""
        try:
            incoming = decode_marker_code(text)
        except ValueError:
            self.status.set("剪贴板里没有有效的标记分享码（以 APBM1: 开头），请先复制完整的分享码")
            return
        self.import_marker_items(*incoming)

    def export_markers(self):
        markers = self.store.markers(self.region)
        if not markers:
            self.status.set("本图没有自定义标记")
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, title="导出标记", initialfile=f"{REGIONS[self.region]}标记{MARKER_EXTENSION}",
            defaultextension=MARKER_EXTENSION, filetypes=[("标记文件", f"*{MARKER_EXTENSION}")])
        if not path:
            return
        try:
            write_marker_file(path, self.region, markers)
        except OSError:
            self.status.set("导出标记失败，请换个位置再试")
        except ValueError as error:
            self.status.set(f"导出标记失败：{error}")
        else:
            self.status.set(f"已导出 {len(markers)} 个标记")

    def import_markers(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="导入标记",
            filetypes=[("标记文件", f"*{MARKER_EXTENSION}"), ("JSON 文件", "*.json"), ("分享码文本", "*.txt")])
        if not path:
            return
        try:
            incoming = read_marker_file(path)
        except OSError:
            self.status.set("导入标记失败：无法读取文件")
            return
        except ValueError as error:
            self.status.set(f"导入标记失败：{error}")
            return
        self.import_marker_items(*incoming)

    def import_marker_items(self, region, items):
        if region != self.region:
            name = REGIONS[region]
            if not messagebox.askyesno("导入标记", f"这是{name}的标记，要切换到{name}并导入吗？", parent=self.root):
                return
            self.region_picker.set(region)
            self.choose(region)
        entries = self.store.markers(region)
        added, duplicates = merge_markers(entries, items)
        if added:
            entries.extend(added)
            try:
                self.store.save()
            except OSError as error:
                del entries[len(entries) - len(added):]
                self.tracking_notice(f"保存失败：{error}")
                return
            self.refresh_extras()
        notice = f"已导入 {len(added)} 个标记"
        if duplicates:
            notice += f"，{duplicates} 个重复已跳过"
        self.status.set(notice)

    def add_here(self):
        self.edit_marker(*self.context_coords)

    def edit_marker(self, x, y, point=None):
        self.ensure_sidebar()
        self.show_tab("markers")
        self.editing = self.region, x, y, point
        self.editor.pack(fill="x", pady=(0, 8), after=self.add_marker_button)
        self.marker_name.set(point.name if point else "新标记")
        self.marker_entry.focus_set()
        self.marker_entry.selection_range(0, "end")

    def cancel_marker(self):
        self.editing = None
        self.editor.pack_forget()

    def commit_marker(self):
        name = self.marker_name.get().strip()
        if not self.editing:
            return
        if not name:
            self.marker_error.configure(text="名称不能为空")
            self.marker_error.pack(anchor="w", after=self.marker_field)
            return
        region, x, y, point = self.editing
        entries = self.store.markers(region)
        previous = [entry.copy() for entry in entries]
        try:
            if point:
                entry = next(entry for entry in entries if entry["id"] == point.id)
                entry["name"] = name
                self.store.save()
            else:
                entry = self.store.add_marker(region, name, x, y)
        except OSError as error:
            entries[:] = previous
            self.tracking_notice(f"保存失败：{error}")
            return
        self.cancel_marker()
        self.refresh_extras()
        self.select_point(Point(entry["id"], name, "自定义标记", x, y))

    def rename_marker(self):
        if self.selected:
            self.edit_marker(self.selected.x, self.selected.y, self.selected)

    def delete_marker(self):
        if not self.selected or self.selected.category != "自定义标记":
            return
        entries = self.store.markers(self.region)
        previous = entries[:]
        found = next(((i, item) for i, item in enumerate(entries) if item["id"] == self.selected.id), None)
        if found is None:
            return
        index, entry = found
        entries.pop(index)
        try:
            self.store.save()
        except OSError as error:
            entries[:] = previous
            self.tracking_notice(f"保存失败：{error}")
            return
        if self.editing:
            self.cancel_marker()
        self.expire_marker_undo()
        self.deleted_marker = self.region, index, entry
        self.marker_feedback.set(f"已删除标记「{entry['name']}」")
        self.undo_marker_button.pack(side="right", before=self.status_label)
        self.marker_undo_timer = self.root.after(8000, self.expire_marker_undo)
        self.refresh_extras()
        self.select_point(None)

    def expire_marker_undo(self):
        if self.marker_undo_timer is not None:
            self.root.after_cancel(self.marker_undo_timer)
            self.marker_undo_timer = None
        self.deleted_marker = None
        self.marker_feedback.set("")
        self.undo_marker_button.pack_forget()

    def undo_marker_delete(self):
        if self.deleted_marker is None:
            return "break"
        region, index, entry = self.deleted_marker
        entries = self.store.markers(region)
        index = min(index, len(entries))
        if any(existing["id"] == entry["id"] for existing in entries):
            self.expire_marker_undo()
            return "break"
        entries.insert(index, entry)
        try:
            self.store.save()
        except OSError as error:
            entries.pop(index)
            self.marker_feedback.set(f"恢复标记失败：{error}")
            return "break"
        self.expire_marker_undo()
        self.refresh_extras()
        self.status.set(f"已恢复标记「{entry['name']}」")
        return "break"

    def show_startup_announcement(self):
        if not self.store.data.get("onboarding_done"):
            # 第一次打开先看新手提示，看完（或跳过）再弹公告
            self.root.after(800, self.start_tour)
            return
        if self.store.data.get("dismissed_announcement_version") == VERSION:
            return
        self.open_announcement()

    # —— 新手提示 ——
    def tour_steps(self):
        """(标题, 说明, 目标控件, 要切到的页签)。"""
        return (
            ("欢迎使用蓝原更好的地图", "打开游戏并保持左上角小地图可见，软件会自动定位并显示你的位置。"
             "下面用几步介绍各个功能在哪里，随时可以点「跳过」。", None, None),
            ("选择地图", "默认「自动」跟着你所在的地图切换；也可以手动选新芽山谷、弗利斯城邦或夏露露村。",
             self.region_picker, None),
            ("跟随角色", "拖动地图会暂停跟随；点这里或按 F 回到角色位置。旁边的 − / + 缩放地图。",
             self.follow_button, None),
            ("图层", "侧栏「图层」页：按分类显示 / 隐藏点位，隐藏已完成的点（H），开关区域边界和地名。",
             self.tab_bar, "layers"),
            ("搜索和附近", "「搜索」按名称或分类找点位；「附近」列出角色周围还没完成的点位，点一下跳过去。",
             self.tab_bar, "search"),
            ("标记", "「标记」页：在地图上右键或点「＋ 在视图中心添加标记」加自己的标记；"
             "可以复制分享码发给别人，或导出 / 导入标记文件。", self.tab_bar, "markers"),
            ("刷奇波", "「刷奇波」页：记录今天跑过的范围（北京时间 04:00 清空），自动识别步行 / 骑乘，"
             "特殊奇波提醒可以换成自己的提示音。", self.tab_bar, "sweep"),
            ("路线", "「路线」页：画线、保存路线并起名、复制分享码；还有内置的预设扫图路线，点名称叠加显示。",
             self.tab_bar, "routes"),
            ("画线", "点「✏ 画线」后按住左键在地图上画跟跑路线，按住 Shift 画直线，Ctrl+Z 撤销。",
             self.draw_button, None),
            ("悬浮窗", "单屏玩家可以开悬浮小地图，叠在游戏上显示，不抢焦点；Ctrl+Alt+M 显示 / 隐藏。",
             self.overlay_button, None),
            ("手机查看", "同一局域网下用手机扫码，在手机上看实时位置和标记。", self.lan_button, None),
            ("存档", "导出 / 导入进度（完成记录、标记、路线、保存的路线），换电脑或重装不丢进度。",
             self.quick_buttons["save"], None),
            ("快捷键和小地图位置", "设置快捷键；小地图找不到或找错时，在这里「手动选择小地图」框选位置。",
             self.quick_buttons["keys"], None),
            ("遇到问题", "状态栏右下角：「公告」里有反馈 QQ 群，「保存诊断」生成诊断文件方便反馈。"
             "新手提示以后可以在「公告」里重新打开。", self.announcement_button, None),
        )

    def start_tour(self, _event=None):
        self.close_tour(finished=False, save=False)
        if self.announcement_card is not None:
            self.announcement_card.destroy()
            self.announcement_card = None
        self.tour_index = 0
        card = self.tour_card = self.floating_card()
        header = tk.Frame(card, bg=C.CARD_ELEVATED)
        header.pack(fill="x")
        self.tour_step_label = tk.Label(header, bg=C.CARD_ELEVATED, fg=C.MUTED, font=widgets.FONT)
        self.tour_step_label.pack(side="right")
        self.tour_title = tk.Label(header, bg=C.CARD_ELEVATED, fg=C.TEXT, anchor="w",
                                   font=("Microsoft YaHei UI", 12, "bold"))
        self.tour_title.pack(side="left", fill="x", expand=True)
        self.tour_text = tk.Label(card, bg=C.CARD_ELEVATED, fg=C.TEXT, font=widgets.FONT, justify="left",
                                  anchor="w")
        self.tour_text.pack(fill="x", pady=(px(6), px(10)))
        footer = tk.Frame(card, bg=C.CARD_ELEVATED)
        footer.pack(fill="x")
        Pill(footer, self.skip_tour, "跳过新手提示", compact=True,
             background=C.CARD_ELEVATED).pack(side="left")
        self.tour_next = Pill(footer, lambda: self.tour_move(1), "下一步", kind="primary", compact=True,
                              background=C.CARD_ELEVATED)
        self.tour_next.pack(side="right")
        self.tour_back = Pill(footer, lambda: self.tour_move(-1), "上一步", compact=True,
                              background=C.CARD_ELEVATED)
        self.tour_back.pack(side="right", padx=px(4))
        self.tour_marks = [tk.Frame(self.root, bg=C.ACCENT) for _ in range(4)]
        self.show_tour_step()

    def show_tour_step(self):
        steps = self.tour_steps()
        title, text, target, tab = steps[self.tour_index]
        if tab is not None:
            self.ensure_sidebar()
            self.show_tab(tab)
        self.tour_target = target
        self.tour_title.configure(text=title)
        self.tour_text.configure(text=text)
        self.tour_step_label.configure(text=f"{self.tour_index + 1} / {len(steps)}")
        self.tour_back.set_enabled(self.tour_index > 0)
        self.tour_next.update_label("完成" if self.tour_index == len(steps) - 1 else "下一步")
        self.place_tour()
        self.tour_next.focus_set()

    def place_tour(self):
        card = getattr(self, "tour_card", None)
        if card is None or not card.winfo_exists():
            return
        width = max(1, min(round(px(400)), self.canvas.winfo_width() - round(px(16))))
        self.tour_text.configure(wraplength=max(1, width - round(px(28))))
        card.place(relx=.5, rely=1.0, y=-round(px(12)), anchor="s", width=width)
        card.lift()
        target = self.tour_target
        for mark in self.tour_marks:
            mark.place_forget()
        if target is None or not target.winfo_ismapped():
            return
        self.root.update_idletasks()
        x = target.winfo_rootx() - self.root.winfo_rootx()
        y = target.winfo_rooty() - self.root.winfo_rooty()
        w, h, t = target.winfo_width(), target.winfo_height(), max(2, round(px(2)))
        pad = t + 1
        x, y, w, h = x - pad, y - pad, w + 2 * pad, h + 2 * pad
        for mark, geometry in zip(self.tour_marks, ((x, y, w, t), (x, y + h - t, w, t),
                                                    (x, y, t, h), (x + w - t, y, t, h))):
            mark.place(x=geometry[0], y=geometry[1], width=geometry[2], height=geometry[3])
            mark.tk.call("raise", mark._w)

    def tour_move(self, step):
        index = self.tour_index + step
        if index >= len(self.tour_steps()):
            self.close_tour(finished=True)
            return
        self.tour_index = max(0, index)
        self.show_tour_step()

    def skip_tour(self):
        self.close_tour(finished=False)

    def close_tour(self, finished=False, save=True):
        card = getattr(self, "tour_card", None)
        if card is None:
            return
        self.tour_card = None
        card.destroy()
        for mark in self.tour_marks:
            mark.destroy()
        self.tour_marks = []
        if save:
            first = not self.store.data.get("onboarding_done")
            self.store.data["onboarding_done"] = True
            self.schedule_save()
            self.status.set("新手提示已完成，可在「公告」里重新打开" if finished
                            else "已跳过新手提示，可在「公告」里重新打开")
            if first and self.store.data.get("dismissed_announcement_version") != VERSION:
                self.open_announcement()

    def open_announcement(self):
        if self.announcement_card is not None:
            self.announcement_card.lift()
            return
        card = self.announcement_card = ttk.Frame(self.canvas, padding=(px(14), px(10)), relief="solid")
        ttk.Label(card, text=f"新版公告 · v{VERSION}",
                  font=("Microsoft YaHei UI", 11, "bold")).pack(anchor="w")
        actions = ttk.Frame(card)
        actions.pack(side="bottom", fill="x")
        content = ttk.Frame(card)
        content.pack(fill="both", expand=True, pady=(px(8), px(10)))
        scroll = ttk.Scrollbar(content, orient="vertical")
        message = tk.Text(content, height=9, width=1, wrap="word", borderwidth=0,
                          bg=C.CARD_ELEVATED, fg=C.TEXT, font=widgets.FONT,
                          padx=px(6), pady=px(4), yscrollcommand=scroll.set)
        scroll.configure(command=message.yview)
        scroll.pack(side="right", fill="y")
        message.pack(side="left", fill="both", expand=True)

        def scroll_announcement(event):
            if event.delta:
                lines = max(1, abs(event.delta) // 120) * 3
                message.yview_scroll(-lines if event.delta > 0 else lines, "units")
            return "break"

        for widget in (card, content, message, scroll, actions):
            widget.bind("<MouseWheel>", scroll_announcement)
        message.tag_configure("group", font=("Microsoft YaHei UI", 15, "bold"), foreground=C.ACCENT,
                              spacing1=px(2), spacing3=px(2))
        message.tag_configure("group_hint", foreground=C.MUTED)
        message.tag_configure("heading", font=("Microsoft YaHei UI", 10, "bold"), spacing1=px(4))
        message.insert("end", "反馈 QQ 群 697437136\n", "group")
        message.insert("end", "遇到问题请进群反馈，注明软件版本、游戏渠道、窗口模式和复现步骤。"
                              "可随时点击底部「保存诊断」并附上文件，发送前请检查个人信息。\n\n", "group_hint")
        for heading, lines in (
                ("更新内容", (
                    "手动选择小地图支持云游戏和任何手动选择的窗口，按窗口大小保存，最大化 / 还原后自动换算。",)),
                ("可能仍存在的问题", (
                    "部分网页云玩或独占全屏可能仍无法定位。",
                    "抓捕结算文字、宝箱自动标记和特殊奇波提醒在特效或遮挡下仍可能漏检。")),
                ("待实机验证", (
                    "云游戏窗口下的手动选择小地图效果。",))):
            message.insert("end", heading + "\n", "heading")
            message.insert("end", "".join(f"• {line}\n" for line in lines) + "\n")
        message.delete("end-3c", "end-1c")  # 去掉最后一节后多余的空行
        message.configure(state="disabled")
        hidden_version = self.store.data.get("dismissed_announcement_version")
        hide = tk.BooleanVar(master=card, value=hidden_version == VERSION)
        ttk.Checkbutton(actions, text="本版本以后不再显示", variable=hide).pack(side="left")

        def close():
            if hide.get():
                self.store.data["dismissed_announcement_version"] = VERSION
                self.schedule_save()
            elif hidden_version == VERSION:
                self.store.data["dismissed_announcement_version"] = ""
                self.schedule_save()
            self.announcement_card = None
            card.destroy()

        Pill(actions, close, "知道了", compact=True).pack(side="right")
        Pill(actions, lambda: (close(), self.start_tour()), "新手提示", compact=True).pack(side="right", padx=px(4))
        self.place_announcement()

    def place_announcement(self):
        card = self.announcement_card
        available = self.canvas.winfo_height()
        requested = card.winfo_reqheight()
        height = min(requested, max(1, available - px(12))) if min(available, requested) > 1 else ""
        card.place(relx=.5, rely=.5, relwidth=.94, height=height, anchor="center")

    def show_store_notice(self):
        if self.store.notice and self.notice_banner is None:
            banner = self.notice_banner = tk.Frame(self.canvas, bg=C.CARD_ELEVATED,
                                                   highlightthickness=1, highlightbackground=C.BORDER)
            Pill(banner, self.dismiss_store_notice, "×", compact=True,
                 background=C.CARD_ELEVATED).pack(side="right")
            label = tk.Message(banner, text=self.store.notice, bg=C.CARD_ELEVATED, fg=C.TEXT,
                               font=widgets.FONT, width=px(300))
            label.pack(side="left", fill="x", expand=True, padx=px(8), pady=px(4))
            banner.bind("<Configure>", lambda event: label.configure(width=max(1, event.width-px(50))))
            banner.place(relx=.5, y=px(8), relwidth=.95, anchor="n")

    def dismiss_store_notice(self):
        if self.notice_banner is not None:
            self.notice_banner.destroy()
            self.notice_banner = None

    def show(self, previous=None):
        previous = previous or foreground()
        with suppress_startup_activation():
            self.root.update_idletasks()
            child = self.root.winfo_id()
            hwnd = ancestor(child, 2)
            before_map = hwnd and hwnd != child
            if before_map:
                previous_style = set_noactivate(hwnd, True)
                dark_title(hwnd, C.name == "dark")
            self.root.deiconify()
            self.root.update_idletasks()
            hwnd = ancestor(child, 2)
            if not before_map:
                previous_style = set_noactivate(hwnd, True)
                dark_title(hwnd, C.name == "dark")
            show_window(hwnd, 4)  # SW_SHOWNOACTIVATE
        restored = []

        def restore_style():
            if not restored:
                restored.append(True)
                set_noactivate(hwnd, previous_style)

        self.startup_style_timer = self.root.after(1000, restore_style)
        # 兜底：启动后 3 秒内如果系统仍把前台给了本窗口（用户没点它），把前台还给原窗口（通常是游戏）。
        # 用户一旦在本窗口点鼠标或按键，就说明是主动来用地图，立刻停止兜底并让窗口正常获得焦点。
        deadline = perf_counter() + 3
        touched = []

        def on_user_input(_):
            if not touched:
                touched.append(True)
                restore_style()
                set_foreground(hwnd)

        for sequence in ("<ButtonPress>", "<KeyPress>"):
            self.root.bind_all(sequence, on_user_input, add="+")

        def guard():
            if touched:
                return
            if (previous and previous != hwnd and foreground() in (hwnd, None, 0)
                    and not mouse_down() and is_window(previous)):
                set_foreground(previous)
                logging.info("启动时把前台还给原窗口")
            if perf_counter() < deadline:
                self.startup_guard_timer = self.root.after(30, guard)
        guard()
        self.update_timer = self.root.after(8000, self.start_update_check)

    def start_update_check(self):
        def check():
            from .update import is_newer, latest_release
            try:
                release = latest_release()
            except Exception:  # noqa: BLE001 — 没网或 GitHub 不可用时静默跳过
                logging.info("检查新版本失败", exc_info=True)
                return
            if is_newer(release["tag"]):
                self.update_events.put(release)

        Thread(target=check, daemon=True, name="检查新版本").start()

    def poll_update(self):
        try:
            release = self.update_events.get_nowait()
        except Exception:  # noqa: BLE001 — 队列为空
            return
        self.update_page = release["page"]
        self.update_link.configure(text=f"🆕 有新版本 {release['tag']}，点此下载")
        self.update_link.pack(side="right", padx=(0, 6))

    def show_loading(self, text):
        """地图中央的加载卡片：首次打开生成缓存时让人知道软件在干什么。"""
        card = getattr(self, "loading_card", None)
        if text is None:
            if card is not None:
                card.place_forget()
            return
        if card is None:
            card = self.loading_card = self.floating_card()
            self.loading_title = self.floating_header(card, "", lambda: self.show_loading(None))
            self.loading_text = tk.Label(card, bg=C.CARD_ELEVATED, fg=C.MUTED, justify="left",
                                         font=("Microsoft YaHei UI", 10), wraplength=360)
            self.loading_text.pack(anchor="w", pady=(6, 0))
            self.loading_retry = Pill(card, self.worker.map_retry.set, "重试", background=C.CARD_ELEVATED)
        failed = text.startswith("地图文件读取失败")
        self.loading_title.configure(text="地图加载失败" if failed else "正在准备地图…")
        if failed:
            self.loading_retry.pack(anchor="w", pady=(6, 0))
        else:
            self.loading_retry.pack_forget()
        self.loading_text.configure(text=text)
        # 地图已经有一张能显示了，就把卡片挪到角落，不挡地图
        if self.maps or self.assets_card.winfo_manager():
            card.place(relx=1, rely=1, x=-12, y=-12, anchor="se")
        else:
            card.place(relx=.5, rely=.5, anchor="center")
        self.fit_floating_copy(card, self.loading_text)
        card.lift()

    def callback_error(self, error_type, error, traceback):
        logging.error("界面错误", exc_info=(error_type, error, traceback))
        self.status.set("界面错误，请查看日志")

    def choose(self, value):
        self.choice = value
        self.sweep.break_segment()
        self.searching_since = self.last_searching_frame = None
        self.diagnostic_buttons.pack_forget()
        self.generation += 1
        self.worker.selection.put((self.generation, None if self.choice == "auto" else self.choice))
        self.trail.clear()
        self.fix = self.heading = self.preview_zoom = None
        if self.follow:
            self.center = (SIZE/2, SIZE/2)
        if self.choice != "auto":
            self.set_region(self.choice)
        self.status.set(f"{REGIONS.get(self.region, '地图')}  ·  搜索中")
        self.update_tracker_status("搜索中", "wait")
        self.refresh_nearby()
        self.request_draw()

    def set_region(self, region, *, remember_zoom=True):
        if region in REGIONS and self.region != region:
            if remember_zoom:
                self.swap_region_zoom(self.region, region)
            self.preview_zoom = None
            self.region = region
            self.center = (SIZE/2, SIZE/2)
            self.trail.clear()
            self.cancel_marker()
            self.select_point(None)
            self.refresh_extras()

    # 夏露露村是建筑密集的小村子，同样缩放下显得太小；第一次进入时默认放大一些。
    REGION_ZOOM_FACTOR = {"xll": 2.0}

    def swap_region_zoom(self, old, new):
        """每张地图分别记住主窗口和悬浮窗的缩放；没调过的区域用按区域调整后的默认值。"""
        zooms = self.store.data["zooms"]
        kind = self.REGION_ZOOM_FACTOR.get

        def pick(table, current):
            if new in table:
                return table[new]
            # 第一次进入：优先沿用同类地图（野外对野外）最近一次的缩放，否则按比例从当前缩放推算
            same = [z for region, z in table.items() if kind(region, 1.0) == kind(new, 1.0)]
            if same:
                return same[-1]
            return min(5, max(.08, current * kind(new, 1.0) / kind(old, 1.0)))

        if old in REGIONS:
            zooms["main"].pop(old, None)
            zooms["main"][old] = self.zoom  # 重新插入，保证“最近一次”排在最后
        self.zoom = pick(zooms["main"], self.zoom)
        overlay = self.overlay.settings
        if old in REGIONS:
            zooms["overlay"].pop(old, None)
            zooms["overlay"][old] = overlay["zoom"]
        overlay["zoom"] = pick(zooms["overlay"], overlay["zoom"])
        self.schedule_save()
        self.overlay_changed()

    def recenter(self):
        self.follow = True
        if self.fix:
            self.center = self.fix.x, self.fix.y
        else:
            self.preview_zoom = None
            self.center = (SIZE/2, SIZE/2)
        self.update_follow()
        self.request_draw()

    def update_theme_button(self):
        self.theme_button.update_label("☀" if C.name == "dark" else "☾")
        self.theme_button.tip = "切换到浅色" if C.name == "dark" else "切换到深色"

    def toggle_theme(self):
        """深色 / 浅色切换：调色板换掉后，把已有控件原地改色，不重建界面。"""
        mapping = set_palette("light" if C.name == "dark" else "dark")
        apply_theme(self.root)
        recolor(self.root, mapping)
        if getattr(self, "game_window_card", None) is not None:
            self.draw_game_window_choices()
        self.menu.configure(bg=C.FIELD, fg=C.TEXT, activebackground=C.SELECTED, activeforeground=C.TEXT)
        try:
            dark_title(ancestor(self.root.winfo_id(), 2), C.name == "dark")
        except Exception:  # noqa: BLE001 — 标题栏改色失败不影响使用
            logging.exception("标题栏改色失败")
        self.update_theme_button()
        self.store.data["theme"] = C.name
        self.schedule_save()
        self.scale_key = None
        self.map_cache = None
        self.marker_view = None  # 让比例尺等覆盖层按新主题重画
        self.request_draw()

    def toggle_follow(self):
        if self.follow:
            self.follow = False
            self.update_follow()
        else:
            self.recenter()

    def update_follow(self):
        self.follow_button.update_label("⌖ 跟随中" if self.follow else "⌖ 回到角色", self.follow)

    def follow_key(self, event):
        if not isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)) and not event.state & 4:
            self.toggle_follow()

    def hide_key(self, event):
        if not isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)) and not event.state & 4:
            self.toggle_hide_done()

    def view_zoom(self):
        if self.preview_zoom is not None:
            return self.preview_zoom
        if self.fix is None:
            return max(1, min(self.canvas.winfo_width(), self.canvas.winfo_height()))/SIZE
        return self.zoom

    @staticmethod
    def clamped(x, y):
        return min(SIZE, max(0, x)), min(SIZE, max(0, y))

    def wheel(self, event):
        self.adjust_zoom(event.delta/120, (event.x, event.y))

    def _cancel_zoom_preview(self):
        timer = getattr(self, "zoom_settle_timer", None)
        if timer is not None:
            self.root.after_cancel(timer)
            self.zoom_settle_timer = None
        self._zoom_preview = False
        self._zoom_snap = None

    def _finish_zoom_preview(self):
        self._cancel_zoom_preview()
        self.marker_view = None
        if _should_defer_draw(self):
            self.draw_deferred = True
            return
        self.draw()

    def _draw_zoom_preview(self, width, height, zoom, layer_key):
        snap = getattr(self, "_zoom_snap", None)
        if (snap is None or snap[0] != self.region or snap[1] != layer_key
                or self.dirty_layers or self.drawings_dirty
                or getattr(self, "draw_mode", None) or self.map_view is None):
            self._cancel_zoom_preview()
            return False
        _, _, snap_rgb, snap_center, snap_zoom, snap_w, snap_h = snap
        scale = zoom / snap_zoom
        tx = (snap_center[0] - self.center[0]) * zoom + width / 2 - scale * snap_w / 2
        ty = (snap_center[1] - self.center[1]) * zoom + height / 2 - scale * snap_h / 2
        matrix = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)
        bg_rgb = _rgb_tuple(C.CANVAS)
        buf = getattr(self, "_zoom_buf", None)
        if buf is None or buf.shape != (height, width, 3):
            buf = self._zoom_buf = np.empty((height, width, 3), dtype=np.uint8)
        covers_all = (tx <= 0.5 and ty <= 0.5
                      and tx + scale * snap_w >= width - 0.5
                      and ty + scale * snap_h >= height - 0.5)
        if covers_all:
            cv2.warpAffine(snap_rgb, matrix, (width, height), dst=buf,
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg_rgb)
        else:
            data = self.maps.get(self.region)
            _, _, outer = self.region_layers()
            fast_terrain_rgb(data, self.center, zoom, width, height, bg_rgb, C.name,
                             region=self.region, outer=outer, dst=buf)
            cv2.warpAffine(snap_rgb, matrix, (width, height), dst=buf,
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
        self.map_view.show_preview(buf)
        if self.selected and self.map_view.contains(self.selected):
            x, y = screen_point(self.selected.x, self.selected.y, self.center, zoom, width, height)
            self.canvas.coords(self.ring, x - 13, y - 13, x + 13, y + 13)
            self.canvas.itemconfigure(self.ring, state="normal")
        else:
            self.canvas.itemconfigure(self.ring, state="hidden")
        return True

    def adjust_zoom(self, steps, anchor=None):
        old = self.view_zoom()
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        minimum = min(.08, width/SIZE, height/SIZE)
        zoom = min(5, max(minimum, old * 1.16**steps))
        if (zoom != old and not getattr(self, "draw_mode", None)
                and self.map_view is not None and self.map_view.tiles
                and min(width, height) > 1):
            if getattr(self, "_zoom_snap", None) is None:
                snap = self.map_view.snapshot_rgb(width, height, _rgb_tuple(C.CANVAS))
                if snap is not None:
                    self._zoom_snap = (self.region, self.sweep_draw_key, *snap)
            if getattr(self, "_zoom_snap", None) is not None:
                self._zoom_preview = True
                timer = getattr(self, "zoom_settle_timer", None)
                if timer is not None:
                    self.root.after_cancel(timer)
                self.zoom_settle_timer = self.root.after(ZOOM_SETTLE_MS, self._finish_zoom_preview)
        if self.fix is None:
            self.preview_zoom = zoom
        else:
            self.zoom = zoom
        self.follow = False
        self.update_follow()
        ax, ay = anchor if anchor is not None else (width/2, height/2)
        x, y = ax-width/2, ay-height/2
        scale = 1/old - 1/zoom
        self.center = self.clamped(self.center[0]+x*scale, self.center[1]+y*scale)
        self.hide_tooltip()
        self.request_draw()

    def press(self, event):
        if getattr(self, "_zoom_preview", False):
            self._finish_zoom_preview()
        if getattr(self, "quick_card_open", None):
            self.close_quick_card()
        self.canvas.focus_set()
        self.hide_tooltip()
        if self.draw_mode == "pen":
            if len(self.drawings()) >= MAX_STROKES:
                self.show_route_limit()
                return
            self.stroke = [list(self.map_coords(event))]
            self.straight_anchor = 0 if getattr(event, "state", 0) & 1 else None
            self.stroke_corners = set()
            return
        if self.draw_mode == "eraser":
            self.erase_at(event)
            return
        self.drag_origin = (event.x, event.y, *self.center, self.view_zoom())
        self.dragged = False

    def drag(self, event):
        if self.draw_mode == "pen" and self.stroke is not None:
            self.extend_stroke(event)
            return
        if self.draw_mode == "eraser":
            self.erase_at(event)
            return
        if self.drag_origin is None:
            return
        x, y, start_x, start_y, zoom = self.drag_origin
        if not self.dragged and math.hypot(event.x-x, event.y-y) < 4:
            return
        if not self.dragged:
            self.dragged = True
            self.follow = False
            self.update_follow()
            self.hide_tooltip()
        self.center = self.clamped(start_x-(event.x-x)/zoom, start_y-(event.y-y)/zoom)
        self.request_draw()

    def release(self, event):
        if self.draw_mode:
            if self.draw_mode == "pen" and self.stroke is not None:
                if self.straight_anchor is not None or getattr(event, "state", 0) & 1:
                    self.extend_stroke(event)
                self.finish_stroke()
            return
        if self.drag_origin is not None and not self.dragged:
            point = self.hit(event)
            if point:
                self.ensure_sidebar()
            self.select_point(point)
        self.drag_origin = None

    def hit(self, event):
        if getattr(self, "_zoom_preview", False):
            self._finish_zoom_preview()
        if self.pin_items:
            items = self.canvas.find_overlapping(event.x, event.y, event.x, event.y)
            for item in reversed(items):
                if item in self.pin_items:
                    return self.pin_items[item]
        if self.map_view:
            return self.map_view.hit(event.x, event.y)
        return None

    def double(self, event):
        self.drag_origin = None
        if self.draw_mode:
            return
        point = self.hit(event)
        if point:
            self.select_point(point)
            self.toggle_selected()

    def right_click(self, event):
        self.close_quick_card()
        self.hide_tooltip()
        if self.draw_mode:  # 画线模式：右键拖动 = 平移地图
            self.pan_origin = (event.x, event.y, *self.center, self.view_zoom())
            return
        point = self.hit(event)
        if point:
            self.select_point(point)
            self.toggle_selected()
        else:
            width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
            zoom = self.view_zoom()
            self.context_coords = self.clamped(self.center[0]+(event.x-width/2)/zoom,
                                               self.center[1]+(event.y-height/2)/zoom)
            try:
                self.menu.tk_popup(event.x_root, event.y_root)
            finally:
                self.menu.grab_release()

    def hover(self, event):
        point = self.hit(event)
        if not point:
            self.hide_tooltip()
            return
        c = self.canvas
        state = "已完成" if point.id in self.done else "未完成"
        origin = (self.fix.x, self.fix.y) if self.fix and self.fix.region == self.region else self.center
        meters = METERS_PER_PIXEL.get(self.region)
        distance = math.dist((point.x, point.y), origin)
        label = f"{distance * meters:.0f} 米" if meters else f"{distance:.0f} 像素"
        c.itemconfigure(self.tooltip, text=f"{point.name}\n{point.category} · {state} · {label}",
                        width=max(1, c.winfo_width()-px(20)), state="normal")
        c.coords(self.tooltip, event.x+px(14), event.y-px(48))
        bounds = c.bbox(self.tooltip)
        c.move(self.tooltip, max(px(8)-bounds[0], min(0, c.winfo_width()-bounds[2]-px(8))),
               max(px(5)-bounds[1], min(0, c.winfo_height()-bounds[3]-px(5))))
        x1, y1, x2, y2 = c.bbox(self.tooltip)
        c.coords(self.tooltip_box, *rounded_coords(x1-px(7), y1-px(4), x2+px(7), y2+px(4), px(widgets.RADIUS_MD)))
        c.itemconfigure(self.tooltip_box, state="normal")
        c.tag_raise(self.tooltip_box)
        c.tag_raise(self.tooltip)

    def hide_tooltip(self):
        self.canvas.itemconfigure(self.tooltip, state="hidden")
        self.canvas.itemconfigure(self.tooltip_box, state="hidden")

    def floating_card(self):
        return tk.Frame(self.canvas, bg=C.CARD_ELEVATED, highlightbackground=C.BORDER,
                        highlightthickness=1, padx=px(widgets.SPACE_LG), pady=px(widgets.SPACE_LG))

    def fit_floating_copy(self, card, label):
        width = max(1, min(round(px(380)), self.canvas.winfo_width() - round(px(16))))
        card.place_configure(width=width)
        label.configure(wraplength=max(1, width - round(px(28))))

    def floating_header(self, card, title, close):
        header = tk.Frame(card, bg=C.CARD_ELEVATED)
        header.pack(fill="x")
        Pill(header, close, "✕", compact=True, background=C.CARD_ELEVATED).pack(side="right")
        label = tk.Label(header, text=title, bg=C.CARD_ELEVATED, fg=C.TEXT, anchor="w",
                         font=("Microsoft YaHei UI", 12, "bold"))
        label.pack(side="left", fill="x", expand=True)
        return label

    def close_floating_card(self, _=None):
        cards = (
            (self.game_window_card, self.close_game_window_card),
            (self.minimap_picker, self.close_minimap_picker),
            (getattr(self, "tour_card", None), self.skip_tour),
            (self.catch_viewer, self.close_catch_viewer),
            (self.route_share_card, self.close_route_share_card),
            (getattr(self, "completed_share_card", None), self.close_completed_share_card),
            (self.quick_cards.get(self.quick_card_open) if getattr(self, "quick_card_open", None) else None,
             self.close_quick_card),
            (self.migration_card, self.close_migration_card),
            (self.assets_card, self.assets_card.place_forget),
            (getattr(self, "loading_card", None), lambda: self.show_loading(None)),
            (getattr(self, "draw_palette", None), lambda: self.set_draw_mode(None)),
        )
        for card, close in cards:
            if card is not None and card.winfo_manager():
                close()
                return "break"

    def build_assets_card(self):
        card = self.assets_card = self.floating_card()
        self.assets_title = self.floating_header(card, "", card.place_forget)
        self.assets_copy = tk.Label(card, bg=C.CARD_ELEVATED, fg=C.MUTED, justify="left", anchor="w",
                                    font=("Microsoft YaHei UI", 9))
        self.assets_copy.pack(fill="x", pady=(4, 8))
        self.assets_bar = ttk.Progressbar(card, mode="determinate")
        self.assets_note = tk.Label(card, bg=C.CARD_ELEVATED, fg=C.TEXT, anchor="w",
                                    font=("Microsoft YaHei UI", 9))
        self.assets_actions = tk.Frame(card, bg=C.CARD_ELEVATED)
        self.assets_actions.pack(fill="x")
        self.assets_download = Pill(self.assets_actions, self.start_assets, "下载素材", kind="primary")
        self.assets_download.pack(side="left")
        self.assets_readme = Pill(self.assets_actions, lambda: webbrowser.open(ASSETS_README),
                                  "打开说明")
        self.assets_readme.pack(side="left", padx=5)
        self.assets_cancel = Pill(self.assets_actions, self.cancel_assets, "取消")
        self.assets_later = Pill(self.assets_actions, card.place_forget, "稍后")
        card.bind("<Configure>", lambda event: self.assets_copy.configure(
            wraplength=max(1, event.width - 30)))

    def resize_canvas(self, _):
        if getattr(self, "tour_card", None) is not None:
            self.root.after_idle(self.place_tour)
        if getattr(self, "announcement_card", None) is not None:
            self.place_announcement()
        if getattr(self, "quick_card_open", None):
            self.place_quick_card(self.quick_cards[self.quick_card_open])
        if self.route_share_card is not None:
            self.place_route_share_card()
        if getattr(self, "completed_share_card", None):
            self.fit_floating_copy(self.completed_share_card, self.completed_share_title)
        if self.migration_card is not None:
            self.place_migration_card()
        if getattr(self, "loading_card", None) and self.loading_card.winfo_manager():
            self.fit_floating_copy(self.loading_card, self.loading_text)
        if self.assets_card.winfo_manager():
            self.place_assets_card()
        if self.lan_card.winfo_manager():
            self.place_lan_card()
        if getattr(self, "overlay_card", None) is not None and self.overlay_card.winfo_manager():
            self.place_overlay_card()
        if self.game_window_card is not None:
            self.place_game_window_card()
        self.request_draw()

    def build_lan_card(self):
        card = self.lan_card = tk.Frame(self.canvas, bg=C.PANEL, highlightbackground=C.BORDER,
                                        highlightthickness=1, padx=14, pady=10)
        self.lan_title = tk.Label(card, bg=C.PANEL, fg=C.TEXT, font=("Microsoft YaHei UI", 13, "bold"))
        self.lan_title.pack(anchor="w")
        self.lan_links = tk.Frame(card, bg=C.PANEL)
        self.lan_links.pack(fill="x", pady=6)
        note = tk.Label(card, text="需在同一局域网内（支持 Wi-Fi 和有线网络）。若防火墙询问，请选「专用网络」。",
                        bg=C.PANEL, fg=C.MUTED, justify="left")
        note.pack(anchor="w", pady=(0, 8))
        card.bind("<Configure>", lambda event: note.configure(wraplength=max(1, event.width - 30)))
        Pill(card, self.close_lan_card, "关闭", background=C.PANEL).pack(anchor="w")

    def place_lan_card(self):
        width = self.canvas.winfo_width()
        self.lan_card.place(relx=.5, rely=.5, anchor="center", width=min(460, max(1, width-16)))
        self.lan_card.lift()

    def close_lan_card(self):
        self.lan_card.place_forget()

    def build_overlay_card(self):
        card = self.overlay_card = tk.Frame(self.canvas, bg=C.PANEL, highlightbackground=C.BORDER,
                                            highlightthickness=1, padx=14, pady=10)
        scroll = tk.Canvas(card, bg=C.PANEL, highlightthickness=0,
                                                         takefocus=False)
        bar = ttk.Scrollbar(card, orient="vertical", command=scroll.yview)
        body = tk.Frame(scroll, bg=C.PANEL)
        body_window = scroll.create_window(0, 0, anchor="nw", window=body)
        scroll.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        close = Pill(card, self.close_overlay_card, "关闭", background=C.PANEL)
        close.pack(side="bottom", anchor="w", pady=(6, 0))
        scroll.pack(side="left", fill="both", expand=True)
        rows = []

        def layout(event):
            scroll.itemconfigure(body_window, width=event.width)
            for widget in wrapped_labels:
                widget.configure(wraplength=max(1, event.width))
            for frame in rows:
                children = frame.winfo_children()
                for child in children:
                    child.pack_forget()
                    child.grid_forget()
                fits = sum(child.winfo_reqwidth() + 4 for child in children) <= event.width
                for index, child in enumerate(children):
                    row, column = (0, index) if fits else (index, 0)
                    child.grid(row=row, column=column, sticky="w", padx=(0, 4))

        scroll.bind("<Configure>", layout)
        body.bind("<Configure>", lambda _: scroll.configure(scrollregion=scroll.bbox(body_window)))
        cfg = self.overlay.settings
        self.overlay_enabled = tk.BooleanVar(value=cfg["enabled"])
        self.overlay_excluded = tk.BooleanVar(value=cfg["exclude_capture"])
        self.done_key_notice = getattr(self, "done_key_notice", None) or tk.StringVar()
        self.hotkey_capture = self.hotkey_capture_button = None
        self.overlay_opacity = tk.StringVar()
        self.overlay_zoom_text = tk.StringVar()
        self.overlay_key_notice = getattr(self, "overlay_key_notice", None) or tk.StringVar()
        self.overlay_notice = tk.StringVar()
        self.overlay_banner = ttk.Label(self.root, textvariable=self.overlay_notice, style="Status.TLabel",
                                        wraplength=310, justify="left")

        def label(parent, text=None, variable=None, muted=False, bold=False):
            return tk.Label(parent, text=text, textvariable=variable, bg=C.PANEL,
                            fg=C.MUTED if muted else C.TEXT, anchor="w", justify="left",
                            font=("Microsoft YaHei UI", 13 if bold else 9, "bold" if bold else "normal"))

        def row():
            frame = tk.Frame(body, bg=C.PANEL)
            frame.pack(fill="x", pady=3)
            rows.append(frame)
            return frame

        label(body, "悬浮小地图", bold=True).pack(anchor="w")
        intro = label(body, "打开此卡时持续预览；关闭后仅在游戏处于前台时显示。",
                      muted=True)
        intro.pack(anchor="w", pady=(2, 6))
        line = row()
        self.overlay_toggle = Pill(line, lambda: self.set_overlay_enabled(not self.overlay.settings["enabled"]),
                                   "显示悬浮窗", background=C.PANEL)
        self.overlay_toggle.pack(side="left")
        self.overlay_edit = Pill(line, self.toggle_overlay_edit, "调整位置", kind="primary", background=C.PANEL)
        self.overlay_edit.pack(side="left", padx=6)
        Pill(line, self.reset_overlay, "恢复默认位置", background=C.PANEL).pack(side="left")
        tip = label(body, "拖动移位，拖右下角缩放，滚轮调透明度。完成后点「锁定」。", muted=True)
        tip.pack(anchor="w", pady=(0, 4))

        line = row()
        label(line, variable=self.overlay_zoom_text).pack(side="left")
        for text, multiplier in (("−", 1/1.25), ("+", 1.25)):
            Pill(line, lambda n=multiplier: self.zoom_overlay(n), text, compact=True,
                 background=C.PANEL).pack(side="left", padx=(6, 0))
        line = row()
        label(line, variable=self.overlay_opacity).pack(side="left")
        for text, delta in (("−", -.05), ("+", .05)):
            Pill(line, lambda n=delta: self.change_overlay_opacity(n), text, compact=True,
                 background=C.PANEL).pack(side="left", padx=(6, 0))
        line = row()
        self.overlay_exclude_button = Pill(line, self.toggle_overlay_exclusion, "对截屏隐身",
                                           background=C.PANEL)
        self.overlay_exclude_button.pack(side="left")
        exclusion_tip = label(body, "开启后可在支持的录屏或直播中隐藏悬浮窗，效果取决于捕获方式。", muted=True)
        exclusion_tip.pack(anchor="w")
        wrapped_labels = [intro, tip, exclusion_tip]
        self.overlay_sweep_button = Pill(row(), self.toggle_sweep_visibility, "显示已扫区域",
                                         background=C.PANEL)
        self.overlay_sweep_button.pack(side="left")
        self.overlay_sweep_button.update_label("显示已扫区域", self.sweep.visible)
        self.overlay_auto_hide_button = Pill(row(), self.toggle_overlay_auto_hide, background=C.PANEL)
        self.overlay_auto_hide_button.pack(side="left")
        self.hotkey_footer_button = Pill(row(), self.toggle_hotkey_footer, background=C.PANEL)
        self.hotkey_footer_button.pack(side="left")
        for title, key, notice in (
            ("开关快捷键", "hotkey", self.overlay_key_notice),
            ("标记完成快捷键", "done_hotkey", self.done_key_notice),
        ):
            line = row()
            label(line, title).pack(side="left")
            self.add_hotkey_button(line, key, background=C.PANEL).pack(side="left", padx=6)
            label(body, variable=notice, muted=True).pack(anchor="w")
        self.sync_overlay_controls()

    def toggle_quick_card(self, kind):
        """顶栏「💾 存档」「⌨ 快捷键」：地图右上角的小卡片，再点一次收起。"""
        cards = self.__dict__.setdefault("quick_cards", {})
        current = getattr(self, "quick_card_open", None)
        if current is not None:
            self.close_quick_card()
            if current == kind:
                return
        if self.overlay.preview:
            self.close_overlay_card()
        if kind not in cards:
            cards[kind] = self.build_quick_card(kind)
        self.place_quick_card(cards[kind])
        cards[kind].lift()
        self.quick_card_open = kind

    def place_quick_card(self, card):
        width = max(1, min(round(px(360)), self.canvas.winfo_width() - round(px(16))))
        card.place(relx=1, x=-px(8), y=px(8), anchor="ne", width=width)
        for label, reserve in card.wrap_labels:
            label.configure(wraplength=max(1, width - round(px(28)) - reserve))

    def close_quick_card(self):
        current = getattr(self, "quick_card_open", None)
        if current is not None:
            self.cancel_hotkey_capture()
            self.quick_cards[current].place_forget()
            self.quick_card_open = None

    def build_quick_card(self, kind):
        card = self.floating_card()

        card.wrap_labels = []

        def text(parent, value=None, variable=None, muted=False, reserve=0):
            label = tk.Label(parent, text=value, textvariable=variable, bg=C.CARD_ELEVATED,
                             fg=C.MUTED if muted else C.TEXT, justify="left",
                             font=("Microsoft YaHei UI", 9 if muted else 10))
            card.wrap_labels.append((label, reserve))
            return label

        def done(action):
            def run():
                self.toggle_quick_card(kind)
                action()
            return run

        if kind == "save":
            self.floating_header(card, "存档", self.close_quick_card)
            text(card, "导入只会新增记录，不会删掉现有进度", muted=True).pack(anchor="w", pady=(2, 8))
            for label, action in (("⇩ 导出进度", self.export_progress),
                                  ("⇧ 导入进度文件", self.import_progress),
                                  ("从旧版本导入", lambda: self.search_migration(manual=True))):
                Pill(card, done(action), label, background=C.CARD_ELEVATED).pack(fill="x", pady=2)
        else:
            self.floating_header(card, "快捷键", self.close_quick_card)
            text(card, "点按钮后按下新组合（须含 Ctrl 或 Alt），Esc 取消", muted=True).pack(
                anchor="w", pady=(2, 8))
            for title, key, notice in (("悬浮窗开关", "hotkey", self.overlay_key_notice),
                                       ("标记完成（20 米内最近的点）", "done_hotkey", self.done_key_notice)):
                line = tk.Frame(card, bg=C.CARD_ELEVATED)
                line.pack(fill="x", pady=2)
                button = self.add_hotkey_button(line, key, background=C.CARD_ELEVATED)
                button.pack(side="right")
                text(line, title, reserve=button.winfo_reqwidth()).pack(side="left")
                text(card, variable=notice, muted=True).pack(anchor="w")
            text(card, "主窗口里选中点位后按空格也能标记完成", muted=True).pack(anchor="w", pady=(6, 0))
            self.add_auto_done_button(card, C.CARD_ELEVATED).pack(anchor="w", pady=(6, 0))
            tk.Frame(card, height=1, bg=C.BORDER).pack(fill="x", pady=(px(10), px(6)))
            text(card, "小地图位置").pack(anchor="w")
            text(card, "自动找不到或找错小地图时，可以在游戏截图上手动框选（按窗口大小保存；云游戏和手动选择的窗口也能用）",
                 muted=True).pack(anchor="w")
            line = tk.Frame(card, bg=C.CARD_ELEVATED)
            line.pack(fill="x", pady=(4, 0))
            Pill(line, done(self.start_manual_minimap), "手动选择小地图", compact=True,
                 background=C.CARD_ELEVATED).pack(side="left")
            Pill(line, done(self.reset_minimap_calibration), "恢复自动识别", compact=True,
                 background=C.CARD_ELEVATED).pack(side="left", padx=px(4))
        return card

    def open_overlay_card(self):
        """只打开设置卡片（不再顺手切换开关）；卡片开着时悬浮窗作为预览一直显示。"""
        self.close_quick_card()
        if not self.overlay.settings["enabled"]:
            self.set_overlay_enabled(True)
        self.overlay.preview = True
        self.place_overlay_card()
        self.overlay_changed()

    def place_overlay_card(self):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.overlay_card.place(relx=.5, rely=.5, anchor="center",
                                width=min(470, max(1, width - 16)),
                                height=min(460, max(1, height - 16)))
        self.overlay_card.lift()

    def close_overlay_card(self):
        self.cancel_hotkey_capture()
        self.overlay.preview = False
        self.overlay_card.place_forget()
        self.overlay_changed()

    def sync_overlay_controls(self):
        cfg = self.overlay.settings
        enabled = cfg["enabled"]
        self.overlay_enabled.set(enabled)
        self.overlay_button.update_label("🗗 悬浮窗", enabled)
        self.overlay_toggle.update_label("● 已显示" if enabled else "○ 已隐藏", enabled)
        self.overlay_edit.update_label("锁定" if self.overlay.editing else "调整位置")
        self.overlay_exclude_button.update_label(("● " if cfg["exclude_capture"] else "○ ") + "对截屏隐身",
                                                 cfg["exclude_capture"])
        auto_hide = cfg.get("hide_when_unreadable", True)
        self.overlay_auto_hide_button.update_label(("● " if auto_hide else "○ ") + "小地图不可见时自动隐藏", auto_hide)
        footer = cfg["hotkey_footer"]
        self.hotkey_footer_button.update_label(("● " if footer else "○ ") + "悬浮窗显示快捷键提示", footer)
        self.overlay_opacity.set(f"透明度 {cfg['opacity']:.0%}")
        self.overlay_zoom_text.set(f"缩放 {cfg['zoom']:.2f}")

    def overlay_changed(self):
        self.schedule_save()
        cfg = self.overlay.settings
        state = (cfg["enabled"], self.overlay.editing, cfg["opacity"], cfg["zoom"],
                 cfg["exclude_capture"], cfg["hotkey_footer"], cfg.get("hide_when_unreadable", True))
        if state != getattr(self, "overlay_controls_state", None):
            self.overlay_controls_state = state
            self.sync_overlay_controls()

    def set_overlay_enabled(self, enabled):
        self.overlay.settings["enabled"] = enabled
        if not enabled and self.overlay.editing:
            self.overlay.set_editing(False, perf_counter())
        self.overlay_changed()

    def toggle_overlay_edit(self):
        if not self.overlay.editing:
            self.set_overlay_enabled(True)
        self.overlay.set_editing(not self.overlay.editing, perf_counter())

    def zoom_overlay(self, multiplier):
        cfg = self.overlay.settings
        cfg["zoom"] = min(5, max(.08, cfg["zoom"]*multiplier))
        self.overlay_changed()

    def change_overlay_opacity(self, delta):
        cfg = self.overlay.settings
        cfg["opacity"] = round(min(1, max(.3, cfg["opacity"]+delta)), 2)
        if self.overlay.editing:
            self.overlay.last_input = perf_counter()
        self.overlay_changed()

    def toggle_overlay_exclusion(self):
        cfg = self.overlay.settings
        cfg["exclude_capture"] = not cfg["exclude_capture"]
        self.overlay_excluded.set(cfg["exclude_capture"])
        self.overlay_changed()

    def reset_overlay(self):
        defaults = overlay_defaults()
        self.overlay.settings.update({key: defaults[key] for key in ("x", "y", "w", "h")})
        self.overlay.drag = None
        self.overlay_changed()

    def toggle_hotkey_footer(self):
        cfg = self.overlay.settings
        cfg["hotkey_footer"] = not cfg["hotkey_footer"]
        self.overlay_changed()

    def toggle_overlay_auto_hide(self):
        cfg = self.overlay.settings
        cfg["hide_when_unreadable"] = not cfg.get("hide_when_unreadable", True)
        self.overlay_changed()

    def hotkey_control(self, key):
        """快捷键按钮可出现在多处（悬浮窗卡片、标记页），共用一条提示。"""
        controls = self.__dict__.setdefault("hotkey_controls", {})
        if key not in controls:
            notice, binding = ((self.overlay_key_notice, self.hotkey) if key == "hotkey"
                               else (self.done_key_notice, self.done_hotkey))
            controls[key] = [], notice, binding
        return controls[key]

    def add_hotkey_button(self, parent, key, background=None):
        tag = "HotkeyCapture"
        if not getattr(self, "hotkey_tag_bound", False):
            self.root.bind_class(tag, "<KeyPress>", self.capture_hotkey_event)
            self.hotkey_tag_bound = True
        kwargs = {"background": background} if background else {}
        button = Pill(parent, lambda: self.begin_hotkey_capture(key, button),
                      self.overlay.settings[key], compact=True, **kwargs)
        button.bindtags((tag, *button.bindtags()))
        button.bind("<FocusOut>", lambda _: self.cancel_hotkey_capture(key)
                    if self.hotkey_capture_button is button else None, add="+")
        self.hotkey_control(key)[0].append(button)
        return button

    def begin_hotkey_capture(self, key, button=None):
        self.cancel_hotkey_capture()
        self.hotkey_capture = key
        buttons, notice, _ = self.hotkey_control(key)
        notice.set("请按下新的快捷键…")
        self.hotkey_capture_button = button or buttons[0]
        self.hotkey_capture_button.focus_set()

    def cancel_hotkey_capture(self, key=None):
        active = self.hotkey_capture
        if active and (key is None or active == key):
            self.hotkey_capture = None
            self.hotkey_capture_button = None
            self.hotkey_control(active)[1].set("")

    def capture_hotkey_event(self, event):
        if self.hotkey_capture is None:
            return
        if event.keysym == "Escape":
            self.cancel_hotkey_capture()
        elif event.keysym not in ("Control_L", "Control_R", "Alt_L", "Alt_R", "Shift_L", "Shift_R"):
            self.apply_hotkey_combo(self.hotkey_capture, event_hotkey(event.keycode, event.state))
        return "break"

    def apply_hotkey_combo(self, key, combo):
        cfg = self.overlay.settings
        buttons, notice, binding = self.hotkey_control(key)
        if combo is None:
            notice.set("请使用 Ctrl 或 Alt 搭配字母、数字或 F1–F12")
            return
        self.hotkey_capture = None
        self.hotkey_capture_button = None
        other = "done_hotkey" if key == "hotkey" else "hotkey"
        if combo == cfg[other] or not binding.start(combo):
            notice.set("快捷键被占用")
            return
        cfg[key] = combo
        for button in buttons:
            button.update_label(combo)
        notice.set("")
        self.overlay_changed()

    def toggle_topmost(self):
        enabled = not self.store.data["main_topmost"]
        self.root.wm_attributes("-topmost", enabled)
        self.store.data["main_topmost"] = enabled
        self.topmost_button.update_label("📌", enabled)
        if enabled and getattr(self, "draw_deferred", False):
            self.request_draw()
        self.schedule_save()

    def apply_main_opacity(self):
        value = clamp_main_opacity(self.store.data["main_opacity"])
        self.root.attributes("-alpha", value / MAIN_OPACITY_MAX)
        self.main_opacity.update_label(f"◐ {value}%", value < MAIN_OPACITY_MAX)

    def step_main_opacity(self, direction, wrap=False):
        value = clamp_main_opacity(self.store.data["main_opacity"]) + direction * MAIN_OPACITY_STEP
        if wrap and value < MAIN_OPACITY_MIN:
            value = MAIN_OPACITY_MAX
        self.store.data["main_opacity"] = clamp_main_opacity(value)
        self.apply_main_opacity()
        self.schedule_save()

    def update_tracker_status(self, state, level):
        if state != self.chip.text:
            self.overlay.tracker_status = short_tracker_status(state)
        self.chip.update_state(state, level)
        if isinstance(self.chip, StatusChip):
            self.chip.set_command(self.choose_game_window if state == "未找到游戏" else None)
            if state == "未找到游戏":
                self.chip.tip = "未找到游戏，点击手动选择窗口"
            else:
                self.chip.tip = "绿灯：已定位 · 黄灯：定位中 · 灰灯：未定位"

    def add_auto_done_button(self, parent, background=None):
        button = Pill(parent, self.toggle_auto_done, compact=True, background=background)
        button.tip = "识别拾取提示或检测小地图完成状态（无图标 / 挑战右下角绿勾），自动标记宝箱/解谜/挑战/乌咪/星律"
        self.auto_done_buttons.append(button)
        button.update_label(AUTO_DONE_LABEL, self.store.data["auto_done"])
        return button

    def toggle_auto_done(self):
        self.store.data["auto_done"] = not self.store.data["auto_done"]
        if self.store.data["auto_done"]:
            self.resume_optional("自动标记")
        self.sync_auto_done()
        self.schedule_save()

    def sync_auto_done(self):
        active = self.store.data["auto_done"]
        for button in self.auto_done_buttons:
            button.update_label(AUTO_DONE_LABEL, active)
        self.publish_auto_done_options()
        self.publish_minimap_done_targets()

    def publish_minimap_done_targets(self):
        worker = getattr(self, "worker", None)
        store = getattr(self, "store", None)
        if worker is None or store is None:
            return
        pois = getattr(self, "pois", None) or {}
        filters = store.data.get("filters", {})
        auto_enabled = bool(store.data.get("auto_done", True))
        done_by_region = {region: store.done(region) for region in pois}
        hidden_by_region = {region: store.hidden(region) for region in pois}
        undone = getattr(self, "auto_undone", None) or {}
        worker.minimap_done_targets = build_target_snapshot(
            pois, filters, done_by_region, undone, hidden_by_region,
            auto_enabled=auto_enabled,
        )
        if not auto_enabled:
            worker.auto_mark_targets = {}
        elif getattr(self, "source_pois", None) or pois:
            worker.auto_mark_targets = build_target_snapshot(
                pois, filters, done_by_region, undone, hidden_by_region,
                auto_enabled=True, categories=ALL_AUTO_CATEGORIES,
            )
        else:
            worker.auto_mark_targets = None

    def toggle_special_kibo(self, key):
        self.store.data[key] = not self.store.data[key]
        refresh = getattr(self.worker, "special_kibo_refresh", None)
        if key == "special_kibo" and refresh is not None:
            refresh.set()
        self.sync_special_kibo()
        self.schedule_save()

    def sync_special_kibo(self):
        self.worker.special_kibo_enabled = self.store.data["special_kibo"]
        for key, label in SPECIAL_KIBO_OPTIONS:
            button = self.special_kibo_buttons.get(key)
            if button is not None:
                button.update_label(label, self.store.data[key])

    def show_special_kibo(self, sampled):
        deadline = sampled + SPECIAL_KIBO_NOTICE_SECONDS
        if not self.store.data["special_kibo"] or perf_counter() >= deadline:
            return
        self.special_kibo_until = deadline
        self.tracking_notice(SPECIAL_KIBO_MESSAGE)
        self.overlay.show_toast(SPECIAL_KIBO_MESSAGE, deadline)
        if self.store.data["special_kibo_sound"]:
            self.play_alert_sound()

    # —— 自定义提示音 ——
    def alert_sound_dir(self):
        return Path(self.store.path).parent / "sounds"

    def alert_sound_path(self):
        name = self.store.data.get("alert_sound")
        return self.alert_sound_dir() / name if name else None

    def refresh_alert_sound_tip(self):
        button = getattr(self, "alert_sound_button", None)
        if button is not None:
            button.tip = ("特殊奇波提醒声音：自定义 WAV" if self.alert_sound_path()
                          else "特殊奇波提醒声音：系统默认（可换成自己的 WAV）")

    def play_alert_sound(self):
        try:
            import winsound
        except ImportError:
            return
        path = self.alert_sound_path()
        if path is not None and path.is_file():
            try:
                winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)
                return
            except RuntimeError:
                logging.warning("无法播放自定义提示音，改用默认提示音", exc_info=True)
        try:
            winsound.MessageBeep(winsound.MB_OK)
        except RuntimeError:
            logging.debug("无法播放特殊奇波提醒声音", exc_info=True)

    def choose_alert_sound(self):
        path = filedialog.askopenfilename(parent=self.root, title="选择提示音（WAV）",
                                          filetypes=[("WAV 音频", "*.wav")])
        if not path:
            return
        try:
            with open(path, "rb") as file:
                content = file.read(ALERT_SOUND_LIMIT + 1)
        except OSError:
            self.status.set("无法读取这个音频文件")
            return
        if len(content) > ALERT_SOUND_LIMIT:
            self.status.set("提示音文件太大，请选择 5 MB 以内的 WAV")
            return
        if len(content) < 44 or content[:4] != b"RIFF" or content[8:12] != b"WAVE":
            self.status.set("只支持 WAV 格式的提示音")
            return
        import uuid
        folder = self.alert_sound_dir()
        name = f"custom-{uuid.uuid4().hex[:8]}.wav"
        previous = self.alert_sound_path()
        try:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(content)
            self.store.data["alert_sound"] = name
            self.store.save()
        except OSError as error:
            self.store.data["alert_sound"] = previous.name if previous else ""
            (folder / name).unlink(missing_ok=True)
            self.status.set(f"保存提示音失败：{error}")
            return
        if previous is not None:
            previous.unlink(missing_ok=True)
        self.refresh_alert_sound_tip()
        self.status.set("已换成自定义提示音")
        self.play_alert_sound()

    def reset_alert_sound(self):
        previous = self.alert_sound_path()
        if previous is None:
            self.status.set("已经是系统默认提示音")
            return
        self.store.data["alert_sound"] = ""
        try:
            self.store.save()
        except OSError as error:
            self.store.data["alert_sound"] = previous.name
            self.status.set(f"保存失败：{error}")
            return
        previous.unlink(missing_ok=True)
        self.refresh_alert_sound_tip()
        self.status.set("已恢复系统默认提示音")

    def publish_auto_done_options(self):
        overlay = self.overlay
        occludes = overlay.shown and (not overlay.settings["exclude_capture"] or overlay.affinity_error)
        # A dragged overlay can cross the minimap between capture samples.
        rect = overlay.client if overlay.drag else overlay.rect
        self.worker.auto_done_options = self.store.data["auto_done"], rect if occludes else None

    def overlay_drag_started(self):
        self.publish_auto_done_options()
        self.schedule_overlay_tick()

    def schedule_overlay_tick(self):
        overlay = self.overlay
        if self.overlay_timer is None and overlay.shown and (overlay.drag or overlay.motion):
            delay = 16 if overlay.drag else round(1000 * OVERLAY_FRAME_INTERVAL)
            self.overlay_timer = self.root.after(delay, self.overlay_tick)

    def overlay_tick(self):
        self.overlay_timer = None
        overlay = self.overlay
        if not overlay.shown:
            return
        now = perf_counter()
        if overlay.drag:
            if overlay.drag[-1]:
                overlay.update(now, self.overlay_snapshot, self.fix, self.heading, self.maps,
                               self.overlay_pins, self.overlay_revision)
            else:
                overlay.move_drag(now)
            self.publish_auto_done_options()
        elif overlay.motion:
            overlay.draw(now, *overlay.rect[2:], self.fix is None, self.maps,
                         self.overlay_pins, self.overlay_revision)
        self.schedule_overlay_tick()

    def poll_overlay(self, now):
        while True:
            try:
                self.hotkey.events.get_nowait()
            except Empty:
                break
            if self.hotkey_capture:
                self.apply_hotkey_combo(self.hotkey_capture, self.overlay.settings["hotkey"])
            elif self.overlay.editing:
                self.overlay.set_editing(False, now)
            else:
                self.set_overlay_enabled(not self.overlay.settings["enabled"])
        while True:
            try:
                self.done_hotkey.events.get_nowait()
            except Empty:
                break
            if self.hotkey_capture:
                self.apply_hotkey_combo(self.hotkey_capture, self.overlay.settings["done_hotkey"])
            else:
                self.mark_nearby_done(now)
        self.overlay.update(now, self.overlay_snapshot, self.fix, self.heading, self.maps,
                            self.overlay_pins, self.overlay_revision)
        self.publish_auto_done_options()
        self.schedule_overlay_tick()
        if self.startup_hotkey_pending:
            self.startup_hotkey_pending = False
            if not self.overlay.shown:
                self.startup_hotkey_hint.set(hotkey_hint(self.overlay.settings))
                self.hotkey_hint_timer = self.root.after(5000, lambda: self.startup_hotkey_hint.set(""))
        notices = []
        if self.overlay.overlap:
            notices.append(WARNING)
        if self.overlay.affinity_error and self.overlay.settings["exclude_capture"]:
            notices.append("无法开启对截屏隐身")
        if self.overlay.failed:
            notices.append("无法创建悬浮窗")
        if "快捷键被占用" in (self.overlay_key_notice.get(), self.done_key_notice.get()):
            notices.append("快捷键被占用")
        notice = " · ".join(notices)
        if notice != self.overlay_notice.get():
            self.overlay_notice.set(notice)
            if notice:
                self.overlay_banner.pack(side="bottom", fill="x", before=self.body)
            else:
                self.overlay_banner.pack_forget()

    def lan_settings(self):
        value = self.store.data.get("lan")
        return value if isinstance(value, dict) else {}

    def toggle_lan(self):
        if self.lan_start is not None:
            return
        if self.lan or self.lan_retry_at is not None:
            self.stop_lan()
        else:
            self.start_lan(show_card=True)

    def stop_lan(self):
        if self.lan:
            self.lan.stop(wait=False)
            self.drain_lan_actions(128)
            self.lan_stopping, self.lan = self.lan, None
        self.lan_retry_at = None
        self.lan_retry_delay = .5
        self.lan_status.set("")
        self.close_lan_card()
        self.lan_link_button.pack_forget()
        self.lan_button.update_label("📱")
        self.store.data["lan"]["enabled"] = False
        self.schedule_save()

    def start_lan(self, show_card):
        port = self.lan_settings().get("port", 8765)
        if type(port) is not int or not 1 <= port <= 65535:
            port = 8765
        future = self.lan_start = Future()
        stopping, self.lan_stopping = self.lan_stopping, None
        self.lan_show_card = show_card
        if self.lan_retry_at is None:
            self.lan_button.update_label("正在开启")

        def start():
            server = None
            try:
                if stopping:
                    stopping.stop()
                server = self.lan_factory(lambda: self.maps)
                server.start(port)
                urls = server.urls()
            except Exception as error:
                if server:
                    server.stop(wait=False)
                future.set_exception(error)
            else:
                future.set_result((server, urls))

        Thread(target=start, name="开启手机同步", daemon=True).start()

    def copy_lan_url(self, url):
        self.root.clipboard_clear()
        self.root.clipboard_append(url)
        self.lan_title.configure(text="手机同步已开启 · 链接已复制")

    def open_lan_card(self):
        if self.lan:
            self.show_lan_links(self.lan_urls)
            self.lan_discover_at = 0
        else:
            self.show_lan_links((), self.lan_status.get())

    def poll_lan_discovery(self, now):
        if self.lan_discovery is not None:
            server, future = self.lan_discovery
            if not future.done():
                return
            self.lan_discovery = None
            if server is self.lan and self.lan_card.winfo_manager():
                try:
                    urls = future.result()
                except OSError:
                    logging.exception("刷新手机同步地址失败")
                else:
                    if urls != self.lan_urls:
                        self.lan_urls = urls
                        self.show_lan_links(urls)
        if not self.lan_card.winfo_manager() or now < self.lan_discover_at:
            return
        server, future = self.lan, Future()
        self.lan_discovery = server, future
        self.lan_discover_at = now + 30

        def discover():
            try:
                future.set_result(server.urls())
            except OSError as error:
                future.set_exception(error)

        Thread(target=discover, name="刷新手机同步地址", daemon=True).start()

    def show_lan_links(self, urls, title="手机同步已开启"):
        self.lan_title.configure(text=title)
        for child in self.lan_links.winfo_children():
            child.destroy()
        if urls:
            selected = getattr(self, "lan_selected_url", None)
            picker = ttk.Combobox(self.lan_links, values=urls, state="readonly", width=1)
            picker.current(urls.index(selected) if selected in urls else 0)
            picker.pack(fill="x", pady=2)
            picker.bind("<<ComboboxSelected>>", lambda _: self.select_lan_url(picker.get()))
            Pill(self.lan_links, lambda: self.copy_lan_url(picker.get()), "复制链接",
                 background=C.PANEL).pack(anchor="w", pady=2)
            self.lan_qr = tk.Frame(self.lan_links, bg=C.PANEL)
            self.lan_qr.pack(fill="x")
            self.select_lan_url(picker.get())
        elif self.lan:
            tk.Label(self.lan_links, text="未找到局域网地址", bg=C.PANEL, fg=C.MUTED).pack(anchor="w")
        self.place_lan_card()

    def select_lan_url(self, url):
        self.lan_selected_url = url
        for child in self.lan_qr.winfo_children():
            child.destroy()
        self.draw_qr(url)

    def draw_qr(self, url):
        from .qr import cached_matrix
        try:
            matrix = cached_matrix(url)
        except ValueError:
            return
        cell, quiet = 4, 4
        size = (len(matrix) + quiet * 2) * cell
        canvas = tk.Canvas(self.lan_qr, width=size, height=size, bg="white", highlightthickness=0)
        canvas.pack(side="left")
        for r, line in enumerate(matrix):
            for c, dark in enumerate(line):
                if dark:
                    x, y = (c + quiet) * cell, (r + quiet) * cell
                    canvas.create_rectangle(x, y, x + cell, y + cell, fill="#000000", width=0)
        tk.Label(self.lan_qr, text="用手机相机或微信\n扫一扫打开", bg=C.PANEL, fg=C.MUTED,
                 justify="left").pack(side="left", padx=12)

    @staticmethod
    def lan_sweep_revision(sweep, region):
        # Grid changes may precede the batched sweep version bump.
        return f"{sweep.version}:{sweep.grid(region).version}"

    def apply_lan_sweep_action(self, item):
        region, action, *details = item
        if action in ("clear", "undo_clear"):
            day, revision, result = details
            if not result.set_running_or_notify_cancel():
                return
            status = 503
            try:
                if self.sweep.ensure_fresh_day():
                    self.sweep_changed()
                    self.refresh_sweep_ui()
                if (day, revision) != (self.sweep.day, self.lan_sweep_revision(self.sweep, region)):
                    status = 409
                    return
                change = self.sweep.clear if action == "clear" else self.sweep.undo_clear
                if change(region):
                    self.sweep_changed()
                    self.refresh_sweep_ui()
                status = 200
            finally:
                result.set_result(status)
            return
        current, change = {
            "toggle": (lambda: self.sweep.enabled, self.toggle_sweep),
            "visibility": (lambda: self.sweep.visible, self.toggle_sweep_visibility),
            "spawn": (lambda: self.store.data["show_spawn_range"], self.toggle_spawn_range),
        }[action]
        if not details or details[0] != current():
            change()

    def sync_lan_sweep(self, *, background=False):
        for _ in range(32):
            try:
                item = self.lan.next_sweep_action()
            except Empty:
                break
            self.apply_lan_sweep_action(item)
        show_spawn = self.store.data["show_spawn_range"]
        drawings = {region: tuple(strokes) for region, strokes in self.store.data.get("drawings", {}).items()}
        key = (self.lan, self.sweep.version, C.name, tuple(self.pois.items()),
               show_spawn, self.spawn_revision, drawings)
        if key == self.sweep_lan_key:
            return
        # During a build the live state is the pending revision. Snapshot it only
        # once the builder is free, even if several poll ticks changed it.
        job = getattr(self, "sweep_lan_job", None)
        if job is not None and not job.done():
            return
        self.sweep_lan_key = key
        sweep = self.sweep
        lan, color, accent = self.lan, C.EXPLORED, C.ACCENT
        layers = dict(self.spawn_layers) if show_spawn else {}
        revision = str(self.spawn_revision)
        source_indexes = dict(self.source_pois)
        presets = {region: self.shown_presets(region) for region in REGIONS}
        if background:
            sweep = copy(sweep)
            sweep.store = None
            sweep.catches = [dict(catch) for catch in self.sweep.catches]
            sweep._area_cache = {}
            previous_grids = getattr(self, "sweep_lan_grids", {})
            grids = {}
            for region in REGIONS:
                live = self.sweep.grid(region)
                previous = previous_grids.get(region)
                if previous and previous[0] is live and previous[1].version == live.version:
                    grids[region] = previous
                else:
                    grid = copy(live)
                    grid.cells = live.cells.copy()
                    grid.cells.flags.writeable = False
                    grids[region] = live, grid
            self.sweep_lan_grids = grids
            sweep.grids = {region: pair[1] for region, pair in grids.items()}
            sweep._cleared_today = dict(self.sweep._cleared_today)
            indexes = dict(self.pois)
            if not hasattr(self, "sweep_lan_stats"):
                self.sweep_lan_stats = {}
            stats_cache = self.sweep_lan_stats

            def stats_for(region):
                index = indexes.get(region)
                source_index = source_indexes.get(region)
                signature = sweep.grids[region], index, source_index
                cached = stats_cache.get(region)
                if cached is None or cached[0] != signature:
                    stats = sweep.stats(region, index.points if index else ())
                    fraction = sweep.area_fraction(region, source_index)
                    cached = stats_cache[region] = signature, stats, fraction
                return cached[1], cached[2]

            def catches_for(region):
                return (catch for catch in sweep.today_catches() if catch["region"] == region)
        else:
            catches_for = self.map_catches

            def stats_for(region):
                return self.sweep_stats(region), sweep.area_fraction(region, source_indexes.get(region))

        def publish():
            summary = sweep.catch_summary()
            for region in REGIONS:
                stats, fraction = stats_for(region)
                layer = layers.get(region)
                grid = sweep.grid(region)
                coverage_key = lan.publish_explore(region, grid.version, grid.cells, color)
                lan.publish_sweep(region, dict(
                    show_spawn_range=show_spawn, spawn_key=revision if layer else None,
                    presets=presets[region], drawings=drawings.get(region, ()),
                    enabled=sweep.enabled, visible=sweep.visible,
                    revision=self.lan_sweep_revision(sweep, region),
                    catch_color=accent, coverage_key=coverage_key,
                    can_undo_clear=sweep.can_undo_clear(region), day=sweep.day,
                    area_fraction=fraction,
                    stats={name: stats[name] for name in ("kibo", "boss")},
                    uncovered=[(p.x, p.y, p.category == "地区首领") for p in stats["uncovered"]],
                    catches=[{k: c[k] for k in ("x", "y", "name", "prefix", "shiny", "time")}
                             for c in catches_for(region)], catch_summary=summary),
                    layer[1] if layer else None)

        if not background:
            publish()
            return
        job = self.sweep_lan_job = Future()
        events = self.worker.events

        def run():
            try:
                publish()
            except Exception:
                logging.exception("生成手机扫图数据失败")
                events.put(("lan_sweep_failed", key))
            finally:
                job.set_result(None)

        Thread(target=run, daemon=True, name="手机扫图同步").start()

    def schedule_lan_restart(self, now):
        self.lan_retry_at = now + self.lan_retry_delay
        self.lan_retry_delay = min(30, self.lan_retry_delay * 2)
        notice = "手机同步已断开，正在重新启动…"
        self.lan_status.set(notice)
        self.lan_urls = ()
        if self.lan_card.winfo_manager():
            self.show_lan_links((), notice)

    def poll_lan(self, now):
        if self.lan and getattr(self.lan, "failed", False) is True:
            self.lan_stopping, self.lan = self.lan, None
            self.schedule_lan_restart(now)
        retry_at = getattr(self, "lan_retry_at", None)
        if self.lan_start is None and retry_at is not None and now >= retry_at:
            self.start_lan(show_card=bool(self.lan_card.winfo_manager()))
        if self.lan_start is not None and self.lan_start.done():
            future, self.lan_start = self.lan_start, None
            try:
                self.lan, self.lan_urls = future.result()
            except Exception:
                logging.exception("开启手机同步失败")
                if self.lan_retry_at is not None:
                    self.schedule_lan_restart(now)
                    return
                self.lan_button.update_label("📱")
                self.lan_status.set("· 手机同步启动失败")
                if self.lan_show_card:
                    self.show_lan_links((), "手机同步启动失败")
            else:
                recovering = self.lan_retry_at is not None
                self.lan_retry_at = None
                self.lan_retry_delay = .5
                self.lan_discover_at = now + 30
                self.lan_button.update_label("📱", True)
                self.lan.pin_style = self.pin_style()
                self.lan_link_button.pack(side="left", padx=(4, 0))
                self.store.data["lan"] = {"enabled": True, "port": self.lan.port}
                self.schedule_save()
                self.lan_dirty = True
                self.lan_state = None
                self.lan_published = 0
                self.lan_status.set("")
                if (self.lan_show_card and not recovering) or self.lan_card.winfo_manager():
                    self.show_lan_links(self.lan_urls)
        if self.lan is None:
            return

        if hasattr(self, "lan_card"):
            self.poll_lan_discovery(now)
        self.drain_lan_actions(32)
        self.sync_lan_sweep(background=True)
        if self.lan_dirty:
            # Phone follows desktop category and completion filters, while desktop search is local.
            for region in REGIONS:
                index = self.pois.get(region)
                markers = (Point(m["id"], m["name"], "自定义标记", m["x"], m["y"])
                           for m in self.store.markers(region))
                points = chain(index.points if index else (), markers)
                self.lan.publish_pois(region, points, self.store.data["filters"],
                                      self.store.done(region), self.hide_done.get())
            self.lan_dirty = False
        if now - self.lan_published >= .2:
            fix = self.fix
            state = dict(region=self.region, region_name=REGIONS.get(self.region, "地图"),
                         x=float(fix.x) if fix else None, y=float(fix.y) if fix else None,
                         heading=float(self.heading) if self.heading is not None else None,
                         score=float(fix.score) if fix else None, state=self.chip.text,
                         fix=fix is not None, trail=[(float(x), float(y)) for x, y in self.trail],
                         m_per_px=METERS_PER_PIXEL[self.region], map_ready=self.region in self.maps,
                         tiles=self.lan.tile_revision, icons=self.lan.icon_revision,
                         game_icons=self.lan.pin_style == GAME_PIN_STYLE,
                         region_layers=self.region_layers(), region_revision=region_revision())
            if now < getattr(self, "special_kibo_until", 0):
                state["notice"] = SPECIAL_KIBO_MESSAGE
            if state != self.lan_state:
                self.lan_state = state
                self.lan.publish_state({**state, "t": time()})
            self.lan_published = now
        with self.lan.lock:
            clients = self.lan.clients
        suffix = f"· 手机已连接 {clients}" if clients else ""
        if suffix != self.lan_status.get():
            self.lan_status.set(suffix)

    def drain_lan_actions(self, limit):
        changed = False
        for _ in range(limit):
            try:
                region, point_id, done = self.lan.next_action()
            except Empty:
                break
            if point_id not in self.store.hidden(region) and self.store.set_done(region, point_id, done):
                self.undo_stack.append((region, point_id, not done))
                if not done:
                    self.remember_auto_undo(region, point_id)
                changed = True
        if changed:
            self.schedule_save()
            self.refresh_completion(self.selected is not None and self.selected.id in self.done)

    def place_assets_card(self):
        width = self.canvas.winfo_width()
        self.assets_card.place(relx=.5, rely=.5, anchor="center", width=min(round(px(400)), max(1, width-round(px(16)))))
        self.assets_card.lift()
        loading = getattr(self, "loading_card", None)
        if loading and loading.winfo_manager():
            loading.place_configure(relx=1, rely=1, x=-12, y=-12, anchor="se")

    def show_assets(self, summary):
        tiles = any(tile["missing"] for tile in summary["tiles"].values())
        poi = bool(summary["poi"]["missing"])
        self.assets_title.configure(text="需要下载地图素材" if tiles else "可下载地图点位")
        sources = []
        if tiles:
            sources.append("底图：B站 Wiki 社区地图，约 60 MB")
        if poi:
            sources.append("点位：星原档案室，约 2 MB")
        self.assets_copy.configure(text="；".join(sources) + "。素材版权归原作者，仅供个人使用，"
                                        "详见 README 免责声明。" + ("" if tiles else "可先使用底图。")
                                        + "\n" + GAME_ICON_CREDIT)
        if not tiles:
            self.assets_later.pack(side="left")
            self.assets_offer.pack(side="left")
        self.place_assets_card()

    def offer_region_assets(self):
        if self.maps and not self.assets_busy and not self.assets_offer.winfo_manager() and regions_if_ready() == {}:
            self.assets_title.configure(text="可下载区域边界")
            self.assets_copy.configure(text="区域边界：星原档案室，约 300 KB。可先使用底图。\n" + GAME_ICON_CREDIT)
            self.assets_later.pack(side="left")
            self.assets_offer.update_label("下载区域边界")
            self.assets_offer.pack(side="left")

    def start_assets(self):
        if self.assets_busy or not self.worker.start_asset_download():
            return
        self.assets_busy = True
        self.assets_download.pack_forget()
        self.assets_later.pack_forget()
        self.assets_cancel.update_label("取消")
        self.assets_cancel.pack(side="left")
        self.assets_bar.configure(value=0, maximum=1)
        self.assets_bar.pack(fill="x", before=self.assets_actions)
        self.assets_note.configure(text="正在准备下载")
        self.assets_note.pack(fill="x", pady=(3, 6), before=self.assets_actions)

    def cancel_assets(self):
        self.worker.cancel_asset_download()
        self.assets_cancel.update_label("正在取消")
        self.assets_note.configure(text="正在取消下载")

    def asset_progress(self, done, total, label):
        self.assets_bar.configure(value=done, maximum=max(total, 1))
        if self.assets_cancel.label == "正在取消":
            return
        if done == total:
            self.assets_cancel.pack_forget()
        percent = min(100, round(100 * done / total)) if total else 0
        action = label if done < total else "正在加载地图素材"
        self.assets_note.configure(text=f"{percent}% · 已下载 {done}/{total} · {action}")

    def asset_error(self, message):
        if not self.assets_busy:
            return
        self.assets_busy = False
        self.assets_bar.pack_forget()
        self.assets_cancel.pack_forget()
        self.assets_note.configure(text=message)
        self.assets_download.update_label("重试")
        self.assets_download.pack(side="left", before=self.assets_readme)
        if self.assets_offer.winfo_manager():
            self.assets_later.pack(side="left")

    def tracking_notice(self, message):
        self.status_notice_until = perf_counter() + 12
        self.status.set(message)

    def retry_worker(self):
        if self.worker.retry():
            self.retry_tracking.pack_forget()
        else:
            self.tracking_notice("定位尚未退出，请稍后重试")

    def reset_minimap_calibration(self):
        self.worker.calibration_reset.set()

    # —— 手动选择小地图位置 ——
    def start_manual_minimap(self):
        self.close_minimap_picker()
        self.minimap_shot_waiting = True
        self.worker.minimap_shot.set()
        self.tracking_notice("请切回游戏画面：会自动截一张图，然后回到这里框选小地图（不会操作游戏）")

    def show_minimap_picker(self, size, frame):
        from .theme import C as palette
        self.close_minimap_picker()
        cloud, _, plain = size.rpartition(":")
        width, height = map(int, plain.split("x"))
        card = self.minimap_picker = self.floating_card()
        self.floating_header(card, "手动选择小地图", self.close_minimap_picker)
        hint = tk.Label(card, bg=C.CARD_ELEVATED, fg=C.MUTED, font=widgets.FONT, justify="left",
                        text="在截图上从小地图圆圈的左上角拖到右下角，框住整个圆。"
                             "方向键微调位置，+ / - 调大小，右边小图可以看准不准。")
        hint.pack(anchor="w", fill="x", pady=(px(2), px(6)))
        body = tk.Frame(card, bg=C.CARD_ELEVATED)
        body.pack(fill="both", expand=True)
        avail_w = max(200, self.canvas.winfo_width() - round(px(250)))
        avail_h = max(150, self.canvas.winfo_height() - round(px(170)))
        scale = min(avail_w / width, avail_h / height, 1.0)
        shown_w, shown_h = max(1, round(width * scale)), max(1, round(height * scale))
        rgb = Image.fromarray(frame[:, :, ::-1].copy())
        view = tk.Canvas(body, width=shown_w, height=shown_h, highlightthickness=1,
                         highlightbackground=C.BORDER, cursor="crosshair", takefocus=True, bg="#000000")
        view.pack(side="left")
        photo = ImageTk.PhotoImage(rgb.resize((shown_w, shown_h), Image.BILINEAR), master=self.root)
        view.create_image(0, 0, image=photo, anchor="nw")
        side = tk.Frame(body, bg=C.CARD_ELEVATED, padx=px(8))
        side.pack(side="left", fill="y")
        zoom_size = round(px(170))
        zoom = tk.Canvas(side, width=zoom_size, height=zoom_size, highlightthickness=1,
                         highlightbackground=C.BORDER, bg="#000000")
        zoom.pack(anchor="n")
        info = tk.Label(side, bg=C.CARD_ELEVATED, fg=C.MUTED, font=widgets.FONT, justify="left",
                        wraplength=zoom_size)
        info.pack(anchor="w", pady=(px(6), 0))
        state = {"circle": None, "start": None, "photo": photo, "zoom_photo": None}

        def redraw():
            view.delete("mark")
            zoom.delete("all")
            circle = state["circle"]
            if circle is None:
                info.configure(text="还没有框选")
                return
            x, y, r = circle
            view.create_oval((x - r) * scale, (y - r) * scale, (x + r) * scale, (y + r) * scale,
                             outline="#38D9F5", width=2, tags="mark")
            view.create_line(x * scale - 4, y * scale, x * scale + 4, y * scale, fill="#38D9F5", tags="mark")
            view.create_line(x * scale, y * scale - 4, x * scale, y * scale + 4, fill="#38D9F5", tags="mark")
            half = r * 1.25
            box = (round(x - half), round(y - half), round(x + half), round(y + half))
            crop = rgb.crop(box).resize((zoom_size, zoom_size), Image.BILINEAR)
            state["zoom_photo"] = ImageTk.PhotoImage(crop, master=self.root)
            zoom.create_image(0, 0, image=state["zoom_photo"], anchor="nw")
            k = zoom_size / (2 * half)
            zoom.create_oval((half - r) * k, (half - r) * k, (half + r) * k, (half + r) * k,
                             outline="#38D9F5", width=2)
            info.configure(text=f"中心 {x:.0f}, {y:.0f}\n半径 {r:.0f} 像素")
            confirm.set_enabled(self.manual_circle_ok(width, height, circle))

        def clamp(circle):
            x, y, r = circle
            r = max(8, min(r, height / 2, width / 2))
            return min(max(x, r), width - r), min(max(y, r), height - r), r

        def press(event):
            view.focus_set()
            state["start"] = event.x / scale, event.y / scale

        def drag(event):
            if state["start"] is None:
                return
            x0, y0 = state["start"]
            x1, y1 = event.x / scale, event.y / scale
            side_len = max(abs(x1 - x0), abs(y1 - y0))
            if side_len * scale < 4:
                return
            r = side_len / 2
            cx = x0 + (r if x1 >= x0 else -r)
            cy = y0 + (r if y1 >= y0 else -r)
            state["circle"] = clamp((cx, cy, r))
            redraw()

        def release(_event):
            state["start"] = None

        def nudge(dx=0, dy=0, dr=0):
            if state["circle"] is not None:
                x, y, r = state["circle"]
                state["circle"] = clamp((x + dx, y + dy, r + dr))
                redraw()
            return "break"

        view.bind("<ButtonPress-1>", press)
        view.bind("<B1-Motion>", drag)
        view.bind("<ButtonRelease-1>", release)
        for key, delta in (("<Left>", (-1, 0, 0)), ("<Right>", (1, 0, 0)), ("<Up>", (0, -1, 0)),
                           ("<Down>", (0, 1, 0)), ("<plus>", (0, 0, 1)), ("<equal>", (0, 0, 1)),
                           ("<KP_Add>", (0, 0, 1)), ("<minus>", (0, 0, -1)), ("<KP_Subtract>", (0, 0, -1))):
            view.bind(key, lambda _e, d=delta: nudge(*d))
        view.bind("<Escape>", lambda _e: self.close_minimap_picker())

        def apply():
            circle = state["circle"]
            if circle is None or not self.manual_circle_ok(width, height, circle):
                info.configure(text="请先框住小地图圆圈")
                return
            self.worker.manual_minimap.put((size, tuple(round(v, 1) for v in circle)))
            self.close_minimap_picker()

        def restore_auto():
            self.worker.manual_minimap.put((size, None))
            self.close_minimap_picker()

        footer = tk.Frame(card, bg=C.CARD_ELEVATED)
        footer.pack(fill="x", pady=(px(8), 0))
        confirm = Pill(footer, apply, "使用这个位置", kind="primary", compact=True, background=C.CARD_ELEVATED)
        confirm.pack(side="left")
        confirm.set_enabled(False)
        Pill(footer, self.start_manual_minimap, "重新截图", compact=True,
             background=C.CARD_ELEVATED).pack(side="left", padx=px(4))
        Pill(footer, restore_auto, "恢复自动识别", compact=True,
             background=C.CARD_ELEVATED).pack(side="left")
        tk.Label(footer, text=(f"窗口 {plain}，按这个窗口大小保存" if cloud
                               else f"分辨率 {plain}，只对这个分辨率生效"), bg=C.CARD_ELEVATED, fg=C.MUTED,
                 font=widgets.FONT).pack(side="right")
        card.picker_state = state
        card.picker_view = view
        card.place(relx=.5, rely=.5, anchor="center")
        hint.configure(wraplength=shown_w + zoom_size)
        card.lift()
        redraw()
        view.focus_set()

    @staticmethod
    def manual_circle_ok(width, height, circle):
        x, y, r = circle
        return 8 <= r <= height / 2 and r <= x <= width - r and r <= y <= height - r

    def close_minimap_picker(self, _event=None):
        self.minimap_shot_waiting = False
        if self.minimap_picker is not None:
            self.minimap_picker.destroy()
            self.minimap_picker = None
            self.canvas.focus_set()
            return "break"

    def update_game_window_buttons(self, state, now):
        if state == "已定位":
            self.close_game_window_card()
        if state != "未找到游戏":
            self.game_missing_since = None
            self.game_window_buttons.pack_forget()
        elif self.game_missing_since is None:
            self.game_missing_since = now
        elif now - self.game_missing_since >= 5 and not self.game_window_buttons.winfo_manager():
            self.game_window_buttons.pack(side="right", before=self.status_label)

    def set_game_window(self, preference, *, hwnd=None):
        previous = self.store.data.get("game_window")
        self.store.data["game_window"] = preference
        try:
            self.store.save()
        except (OSError, ValueError):
            self.store.data["game_window"] = previous
            logging.exception("保存游戏窗口设置失败")
            self.tracking_notice("保存游戏窗口设置失败")
            return False
        self.worker.game_window = GameWindowPreference(preference) if preference else None
        if preference:
            self.worker.game_window.picked_hwnd = hwnd
            self.restore_game_window.pack(side="right", before=self.status_label)
        else:
            self.restore_game_window.pack_forget()
        if preference and preference["class"] not in ENGINE_CLASSES:
            self.tracking_notice("已保存云游戏窗口")
        else:
            self.tracking_notice("已保存游戏窗口" if preference else "已恢复自动识别")
        return True

    def choose_game_window(self):
        if self.game_window_card is not None:
            self.game_window_card.lift()
            return
        card = self.game_window_card = self.floating_card()
        family = "Microsoft YaHei UI"
        self.game_window_title_font = font.Font(card, family=family, size=10, weight="bold")
        self.game_window_detail_font = font.Font(card, family=family, size=9)
        self.game_window_title = self.floating_header(card, "选择游戏窗口", self.close_game_window_card)
        header = self.game_window_header = tk.Frame(card, bg=C.CARD_ELEVATED)
        header.pack(fill="x")
        self.game_window_hint = tk.Label(header, text="未识别到游戏时，请选择游戏或云游戏窗口，软件会记住该窗口。",
                                        bg=C.CARD_ELEVATED, fg=C.MUTED, font=(family, 9), justify="left")
        self.game_window_hint.pack(anchor="w")
        footer = self.game_window_footer = tk.Frame(card, bg=C.CARD_ELEVATED)
        footer.pack(side="bottom", fill="x", pady=(6, 0))
        Pill(footer, self.refresh_game_window_choices, "刷新", compact=True).pack(side="left")
        self.game_window_auto = Pill(footer, self.restore_game_window_choice, "恢复自动识别", compact=True)
        if self.store.data.get("game_window"):
            self.game_window_auto.pack(side="left", padx=4)
        self.game_window_toggle = Pill(footer, self.toggle_other_game_windows, "显示其他窗口", compact=True)
        self.game_window_toggle.pack(side="right")
        rows, scrollbar = self.scroll_canvas(card)
        self.game_window_rows = rows
        scrollbar.pack(side="right", fill="y")
        rows.pack(fill="both", expand=True)
        rows.bind("<Configure>", lambda _: self.draw_game_window_choices())
        self.show_other_game_windows = False
        self.refresh_game_window_choices()
        card.after_idle(lambda: self.place_game_window_card() if self.game_window_card is card else None)

    def close_game_window_card(self, _event=None):
        if self.game_window_card is not None:
            self.game_window_card.destroy()
            self.game_window_card = None
            return "break"

    def restore_game_window_choice(self):
        if self.set_game_window(None):
            self.close_game_window_card()

    def select_game_window_choice(self, window):
        hwnd, stem, kind, title, _, _ = window
        if self.set_game_window({"exe_stem": stem, "class": kind, "title": title}, hwnd=hwnd):
            self.close_game_window_card()

    def refresh_game_window_choices(self):
        self.game_window_choices = game_window_choices()
        self.game_window_rows.yview_moveto(0)
        self.place_game_window_card()
        self.draw_game_window_choices()

    def toggle_other_game_windows(self):
        self.show_other_game_windows = not self.show_other_game_windows
        self.game_window_toggle.update_label("隐藏其他窗口" if self.show_other_game_windows else "显示其他窗口",
                                             self.show_other_game_windows)
        self.game_window_rows.yview_moveto(0)
        self.place_game_window_card()
        self.draw_game_window_choices()

    def game_window_sections(self):
        likely, other = self.game_window_choices
        if self.show_other_game_windows and other:
            return ([("可能是游戏", likely)] if likely else []) + [("其他窗口", other)]
        return [("可能是游戏", likely)]

    def place_game_window_card(self):
        card = self.game_window_card
        if card is None:
            return
        width = max(1, min(widgets.px(510), self.canvas.winfo_width() - 16))
        self.game_window_hint.configure(wraplength=max(1, width - 24))
        sections = self.game_window_sections()
        rows_height = sum(widgets.px(26) + len(windows) * widgets.px(46) for _, windows in sections)
        if not sections[0][1]:
            rows_height += widgets.px(48)
        chrome = (self.game_window_title.master.winfo_reqheight() + self.game_window_header.winfo_reqheight()
                  + self.game_window_footer.winfo_reqheight() + px(28))
        limit = max(chrome + widgets.px(48), round(self.canvas.winfo_height() * .6))
        height = max(1, min(chrome + rows_height, limit, self.canvas.winfo_height() - 16))
        card.place(relx=.5, y=8, anchor="n", width=width, height=height)

    def scroll_game_window_choices(self, event):
        return self.scroll_canvas_by_wheel(self.game_window_rows, event)

    def draw_game_window_choices(self):
        rows = self.game_window_rows
        rows.delete("all")
        width = rows.winfo_width()
        left = widgets.px(10)
        title_font = self.game_window_title_font
        detail_font = self.game_window_detail_font
        saved = getattr(self.worker, "game_window", None) or self.store.data.get("game_window")
        current_window = preferred_game_window(chain.from_iterable(self.game_window_choices), saved)
        y = 0
        for heading, windows in self.game_window_sections():
            rows.create_text(left, y + widgets.px(13), text=heading, fill=C.MUTED, font=detail_font, anchor="w")
            y += widgets.px(26)
            if not windows:
                rows.create_text(left, y + widgets.px(4), text="未检测到游戏窗口，打开游戏后点「刷新」",
                                 fill=C.MUTED, font=detail_font, anchor="nw", width=max(1, width - 2 * left))
                y += widgets.px(48)
            for window in windows:
                _, stem, kind, title, w, h = window
                current = window == current_window
                tag = f"window-{y}"
                background = C.SELECTED if current else C.FIELD
                box = rows.create_rectangle(2, y, width - 2, y + widgets.px(46), fill=background,
                                            outline="", tags=(tag,))
                if current:
                    rows.create_text(width - left, y + widgets.px(13), text="当前", fill=C.ACCENT,
                                     font=detail_font, anchor="e", tags=(tag,))
                label = " ".join(title.split())
                available = width - 2 * left - (widgets.px(38) if current else 0)
                if title_font.measure(label) > available:
                    while label and title_font.measure(label + "…") > available:
                        label = label[:-1]
                    label += "…"
                rows.create_text(left, y + widgets.px(13), text=label, fill=C.TEXT, font=title_font,
                                 anchor="w", tags=(tag,))
                detail = f"{stem}.exe · {w}×{h}"
                if web_browser(stem):
                    detail += " · 网页"
                rows.create_text(left, y + widgets.px(33), text=detail, fill=C.MUTED,
                                 font=detail_font, anchor="w", tags=(tag,))
                def highlight(hover, item=box, selected=current):
                    rows.configure(cursor="hand2" if hover else "")
                    rows.itemconfigure(item, fill=C.HOVER if hover else C.SELECTED if selected else C.FIELD)

                rows.tag_bind(tag, "<Enter>", lambda _, paint=highlight: paint(True))
                rows.tag_bind(tag, "<Leave>", lambda _, paint=highlight: paint(False))
                rows.tag_bind(tag, "<Button-1>", lambda _, choice=window: self.select_game_window_choice(choice))
                y += widgets.px(46)
        rows.configure(scrollregion=(0, 0, width, y))

    def resume_optional(self, feature):
        self.worker.resume_sampling.put(feature)
        self.sampling_notices[:] = [notice for notice in self.sampling_notices
                                    if not notice.startswith(feature)]
        self.status.set(self.status.get())

    def save_diagnostic(self):
        if getattr(self, "diagnostic_running", False):
            return
        snapshot = self.worker.diagnostic_snapshot
        if snapshot is None:
            # Startup and asset-loading failures can occur before the first capture.
            snapshot = (None, False, False, {"tracker_state": "尚未生成抓屏快照"})
        frame, foreground, visible, metadata = snapshot
        frame = frame.copy() if frame is not None else None
        if frame is not None:
            frame.flags.writeable = False
        snapshot = frame, foreground, visible, deepcopy(metadata)
        events = self.worker.events
        self.diagnostic_running = True

        def write():
            try:
                from .diagnose import export
                folder = export(snapshot)
            except Exception:
                logging.exception("保存诊断失败")
                folder = None
            events.put(("diagnostic_saved", (folder, frame is not None)))

        Thread(target=write, daemon=True, name="保存定位诊断").start()

    def finish_diagnostic(self, folder, has_frame):
        self.diagnostic_running = False
        if folder is None:
            self.tracking_notice("保存诊断失败，请查看日志")
            return
        screenshot = "只含小地图截图，不含 UID" if has_frame else "无小地图截图"
        self.tracking_notice(f"已保存诊断到 {folder}（{screenshot}），可以发给作者")

    def expire_search_hint(self, now):
        if self.last_searching_frame is not None and now - self.last_searching_frame >= 60:
            self.searching_since = self.last_searching_frame = None
            self.diagnostic_buttons.pack_forget()

    def search_hint(self, fix, state, now):
        self.expire_search_hint(now)
        snapshot = getattr(self.worker, "diagnostic_snapshot", None)
        if snapshot is not None and snapshot[3].get("capture_hint"):
            return snapshot[3]["capture_hint"]
        if state == FOG_STATE:
            self.searching_since = self.last_searching_frame = None
            self.diagnostic_buttons.pack_forget()
            return "小地图未开图区域，探索后方可定位"
        foreground = snapshot is not None and snapshot[1]
        waiting = state == "搜索中" or (state == "小地图不可见" and foreground)
        if fix or state == "未找到游戏":
            self.searching_since = self.last_searching_frame = None
        elif waiting:
            if self.searching_since is None:
                self.searching_since = now
            self.last_searching_frame = now
        elif (self.searching_since is not None
              and self.last_searching_frame - self.searching_since < 15
              and now - self.last_searching_frame > .65):
            self.searching_since = None
        stuck = (self.searching_since is not None
                 and self.last_searching_frame - self.searching_since >= 15)
        if not stuck:
            self.diagnostic_buttons.pack_forget()
            return None
        if not self.diagnostic_buttons.winfo_manager():
            self.diagnostic_buttons.pack(side="right", padx=4, before=self.status_label)
        if self.choice != "auto":
            hint = "请切回「自动」"
        elif snapshot is None or not snapshot[2] or snapshot[3].get("circle") is None:
            hint = "请露出小地图"
        else:
            hint = "请关闭 HDR/滤镜并恢复缩放"
        return f"{hint}；仍不行请点「保存诊断」发给作者"

    def poll(self):
        try:
            for event, payload in self.worker.drain():
                if event == "roi":
                    self.overlay_snapshot = payload
                elif event == "assets_missing":
                    self.show_assets(payload)
                    if self.maps:
                        # Local maps remain usable while the download is offered.
                        self.assets_later.pack(side="left")
                        tiles_missing = any(tile["missing"] for tile in payload["tiles"].values())
                        self.assets_offer.update_label("下载地图素材" if tiles_missing else "下载点位")
                        self.assets_offer.pack(side="left")
                elif event == "assets_progress":
                    self.asset_progress(*payload)
                elif event == "assets_error":
                    self.asset_error(payload)
                elif event == "assets_ready":
                    clear_tiles()
                    clear_region_render_cache()
                    refresh = getattr(self.worker, "minimap_done_refresh", None)
                    if refresh is not None:
                        refresh.set()
                    self.map_cache = self.sweep_draw_key = None
                    self.overlay_revision += 1
                    if payload:
                        self.asset_error(payload)
                        self.tracking_notice(payload)
                    else:
                        self.assets_busy = False
                        self.assets_card.place_forget()
                        self.assets_offer.pack_forget()
                        self.assets_bar.pack_forget()
                        self.assets_note.pack_forget()
                        self.assets_cancel.pack_forget()
                        self.assets_download.update_label("下载素材")
                        self.assets_download.pack(side="left", before=self.assets_readme)
                    pin.cache_clear()
                    if self.lan:
                        self.lan.refresh_tiles()
                        self.lan.refresh_icons()
                    self.pin_images.clear()
                    self.dirty_layers = True
                    self.request_draw()
                    self.offer_region_assets()
                elif event == "regions_ready":
                    self.map_cache = None
                    self.overlay_revision += 1
                    self.dirty_layers = True
                    self.request_draw()
                    self.offer_region_assets()
                elif event == "maps":
                    clear_tiles()
                    self.maps = payload
                    self.offer_region_assets()
                    if self.lan:
                        self.lan.refresh_tiles()
                    self.marker_view = None
                    self.map_cache = None
                    if self.choice == "auto" and self.region not in self.maps and self.maps:
                        self.set_region(next(iter(self.maps)))
                    self.request_draw()
                elif event == "spawn_ready":
                    indexes, layers = payload
                    if indexes is self.source_pois:
                        self.spawn_layers = layers
                        self.spawn_revision += 1
                        self.request_draw()
                elif event == "pois":
                    self.source_pois = payload
                    self.spawn_layers = {}
                    self.spawn_revision += 1
                    Thread(target=lambda indexes=payload: self.build_spawn_layers(indexes), daemon=True).start()
                    self.pois = {}
                    for region in payload:
                        self.update_poi_index(region)
                    self.publish_minimap_done_targets()
                    self.refresh_extras()
                    self.dirty_layers = True
                    self.request_draw()
                elif event == "status":
                    if payload != "正在校准小地图" or perf_counter() >= self.status_notice_until:
                        self.status.set(payload)
                elif event == "worker_failed":
                    self.status.set(payload)
                    self.retry_tracking.pack(side="right", padx=4)
                elif event == "tracking_notice":
                    self.tracking_notice(payload)
                elif event == "minimap_shot":
                    if self.minimap_shot_waiting:
                        self.minimap_shot_waiting = False
                        self.show_minimap_picker(*payload)
                elif event == "special_kibo":
                    self.show_special_kibo(payload)
                elif event == "region_unavailable":
                    generation, region = payload
                    if generation == self.generation and self.choice == region:
                        self.region_picker.set("auto")
                        self.choose("auto")
                        if self.region not in self.maps and self.maps:
                            self.set_region(next(iter(self.maps)))
                        self.tracking_notice(f"「{REGIONS.get(region, region)}」地图未加载，已切回「自动」")
                elif event == "sampling_paused":
                    self.sampling_notices.append(payload)
                    self.status.set(self.status.get())
                elif event == "ocr_capability":
                    self.sampling_notices[:] = [notice for notice in self.sampling_notices
                                                if not notice.startswith("文字识别不可用")]
                    if payload:
                        self.sampling_notices.append(payload)
                    self.status.set(self.status.get())
                elif event == "diagnostic_saved":
                    self.finish_diagnostic(*payload)
                elif event == "catch_preview":
                    self.finish_catch_preview(*payload)
                elif event == "lan_sweep_failed":
                    if payload == self.sweep_lan_key:
                        self.sweep_lan_key = None
                elif event == "sweep_break":
                    if payload == self.generation:
                        self.sweep.break_segment()
                elif event == "loading":
                    self.show_loading(payload)
                elif event == "sweep_fix":
                    generation, fix, mounted, sampled = payload
                    if generation != self.generation:
                        continue
                    mounted = self.effective_mounted()
                    day = self.sweep.day
                    if self.sweep.record(
                            fix.region, fix.x, fix.y, mono=sampled, mounted=mounted):
                        if day != self.sweep.day:
                            self.sweep_changed()
                        else:
                            self.sweep_changed(save=False, coverage_only=True)
                elif event == "mount_state":
                    generation, mounted = payload
                    if generation == self.generation:
                        self.update_detected_mount(mounted)
                elif event == "sweep_catch":
                    self.record_catch(*payload)
                elif event == "auto_done":
                    self.mark_auto_done(*payload)
                elif event == "minimap_auto_done":
                    self.mark_minimap_auto_done(*payload)
                elif event == "frame":
                    generation, fix, state, elapsed, fps, heading = payload
                    if generation != self.generation:
                        continue
                    old_position = (self.fix.region, self.fix.x, self.fix.y) if self.fix else None
                    new_position = (fix.region, fix.x, fix.y) if fix else None
                    if old_position != new_position or self.heading != heading:
                        self.request_draw()
                    if fix:
                        previous = self.fix
                        self.set_region(fix.region)
                        if previous is None and self.follow:
                            self.center = (fix.x, fix.y)
                        if previous is None and self.preview_zoom and not self.follow:
                            self.zoom = self.preview_zoom
                            self.preview_zoom = None
                        if state == "已定位" and (not self.trail or self.trail[-1] != (fix.x, fix.y)):
                            self.trail.append((fix.x, fix.y))
                            self.request_draw()
                    elif self.fix:
                        self.preview_zoom = self.zoom
                        self.trail.clear()
                    self.fix, self.heading = fix, heading
                    if fix and self.follow:
                        self.preview_zoom = None
                    level = "ok" if state == "已定位" else (
                        "wait" if state == FOG_STATE or state.startswith(("跟踪中", "搜索中")) else "off")
                    self.update_tracker_status(state, level)
                    score = f"匹配 {fix.score:.2f}  ·  " if fix else ""
                    now = perf_counter()
                    if state == "小地图不可见":
                        self.overlay.set_minimap_readable(False, now)
                    elif state != "正在校准小地图":
                        self.overlay.set_minimap_readable(True, now)
                    self.update_game_window_buttons(state, now)
                    hint = self.search_hint(fix, state, now)
                    if now >= max(self.route_limit_until, self.status_notice_until):
                        self.status.set(hint or f"{REGIONS.get(self.region, '地图')}  ·  {score}{fps:.1f} 帧/秒")
            now = perf_counter()
            self.expire_search_hint(now)
            self.refresh_daily_explore(now)
            self.poll_overlay(now)
            self.poll_lan(now)
            self.poll_update()
            self.poll_migration()
            if (self.migration_card is not None and not self.migration_card_manual
                    and self.store.has_progress()):
                self.close_migration_card()
            deferred = _should_defer_draw(self)
            was_deferred = bool(getattr(self, "draw_deferred", False))
            if deferred:
                self.draw_deferred = True
                if self.fix and self.follow:
                    self.center = self.fix.x, self.fix.y
            else:
                if was_deferred:
                    self.draw_deferred = False
                    self.sweep_list_next = 0
                    if self.fix and self.follow:
                        self.center = self.fix.x, self.fix.y
                    self.request_draw()
                elif self.fix and self.follow:
                    dx, dy = self.fix.x-self.center[0], self.fix.y-self.center[1]
                    if dx or dy:
                        if math.hypot(dx, dy)*self.view_zoom() < .8:
                            self.center = self.fix.x, self.fix.y
                        else:
                            self.center = self.center[0]+dx*.33, self.center[1]+dy*.33
                        self.request_draw()
                if self.current_tab == "sweep" and now >= self.sweep_list_next:
                    self.sweep_list_next = now + 1
                    self.refresh_sweep_ui()
                elif self.current_tab == "routes" and now >= self.sweep_list_next:
                    self.sweep_list_next = now + 1
                    self.refresh_routes_ui()
                if self.current_tab == "nearby":
                    self.refresh_nearby()
        finally:
            self.poll_timer = self.root.after(40, self.poll)

    def refresh_daily_explore(self, now):
        if self.sweep.ensure_fresh_day():
            self.sweep_changed()
        elif self.sweep.flush_coverage(now):
            self.sweep_changed(save=False, coverage_only=True)
        if any(grid.save_due is not None and now >= grid.save_due for grid in self.sweep.grids.values()):
            self.schedule_save()

    def request_draw(self):
        if _should_defer_draw(self):
            self.draw_deferred = True
            return
        if not self.draw_pending:
            self.draw_pending = True
            self.draw_timer = self.root.after_idle(self.draw)

    def draw_tiles(self, width, height, zoom, layer_key):
        editing = bool(getattr(self, "draw_mode", None))
        region = self.region
        data = self.maps.get(region)
        key = region, data, zoom, layer_key, editing
        if self.map_view is None:
            self.map_view = MapTiles(self.canvas, self.map_item)
        view = self.map_view
        if self.map_cache != key or self.dirty_layers or self.drawings_dirty:
            coverage_only_update = (
                self.map_cache is not None
                and not self.dirty_layers
                and not self.drawings_dirty
                and isinstance(layer_key, tuple)
                and len(layer_key) == 5
                and isinstance(self.map_cache[3], tuple)
                and len(self.map_cache[3]) == 5
                and self.map_cache[0] == region
                and self.map_cache[1] is data
                and self.map_cache[2] == zoom
                and self.map_cache[4] == editing
                and self.map_cache[3][1:] == layer_key[1:]
                and not layer_key[1]
            )
            sweep = getattr(self, "sweep", None)
            if coverage_only_update:
                cells = self.explore_view(region)[1]
                dirty_box = sweep.consume_dirty_bounds(region) if hasattr(sweep, "consume_dirty_bounds") else None
                if view.cells is None and cells is None:
                    pass
                elif dirty_box is not None and cells is not None:
                    view.cells = cells
                    view.invalidate_bounds(dirty_box, zoom)
                else:
                    view.clear()
                    view.cells = cells
                self.map_cache = key
            else:
                view.clear()
                if hasattr(sweep, "consume_dirty_bounds"):
                    sweep.consume_dirty_bounds(region)
                self.map_cache = key
                view.catches = self.visible_catches(region)

                def bounds(strokes):
                    points = [p for stroke in strokes for p in stroke["points"]]
                    if not points:
                        return 0, 0, 0, 0
                    xs, ys = zip(*points)
                    return min(xs)*zoom, min(ys)*zoom, max(xs)*zoom, max(ys)*zoom

                view.presets = [(p, bounds(p["strokes"])) for p in self.shown_presets(region)]
                view.strokes = [] if editing else [(s, bounds([s])) for s in self.drawings()]
                view.cells = self.explore_view(region)[1]
                view.uncovered = self.uncovered_view(region, zoom)
                view.spawn = self.spawn_view(region)[1]
                view.layers = self.region_layers()
                view.style = self.pin_style()
        size = MAP_TILE_SIZE

        def paint(left, top):
            center = (left + size/2) / zoom, (top + size/2) / zoom
            image = Image.new("RGB", (size, size), C.CANVAS)
            if data:
                # Supply neighbors for exploration and spawn outlines at tile seams.
                pad = 8
                span = size + 2 * pad
                visible = viewport_image(data, center, zoom, span, span, view.cells, C.name,
                                         view.uncovered, region=region, region_layers=view.layers,
                                         spawn=view.spawn, spawn_cache=self.spawn_cache)
                if visible:
                    crop, x, y = visible
                    image.paste(crop, (x - pad, y - pad))

            def touches(box):
                return (box[2] >= left - 32 and box[3] >= top - 32
                        and box[0] < left + size + 32 and box[1] < top + size + 32)

            presets = [p for p, box in view.presets if touches(box)]
            if presets:
                layer = preset_route_layer(presets, center, zoom, size, size, allow_empty=True)
                if layer is not None:
                    image.paste(layer, (0, 0), layer)
            if view.strokes:
                draw_lines(image, (s for s, box in view.strokes if touches(box)),
                           center, zoom, size, size)
            if editing:
                return image, []
            # Include the entire spacing cell of every icon touching the edge.
            extent = size + 2 * (28 + px(16))
            points, done = self.visible_pins(region, center, zoom, extent, extent,
                                             self.selected, max_points=None)
            hits = []
            for p in points:
                icon_key = p.category, p.id in done
                icon = view.icons.get(icon_key)
                if icon is None:
                    icon = view.icons[icon_key] = self.pin_bitmap(*icon_key, view.style)
                x = round(p.x * zoom) - left - icon.width // 2
                y = round(p.y * zoom) - top - icon.height // 2
                if x >= size or y >= size or x + icon.width <= 0 or y + icon.height <= 0:
                    continue
                image.paste(icon, (x, y), icon)
                hits.append((x, y, x + icon.width, y + icon.height, p))
            if view.catches:
                painter = ImageDraw.Draw(image)
                for entry in view.catches:
                    x = round(entry["x"] * zoom) - left
                    y = round(entry["y"] * zoom) - top
                    painter.polygon(((x, y-7), (x+7, y), (x, y+7), (x-7, y)),
                                    fill=C.ACCENT, outline=C.CANVAS)
            return image, hits

        view.pan(self.center, zoom, width, height, paint)
        if not editing:
            if self.dirty_layers or self.pin_items:
                self.canvas.delete("pin")
                self.canvas.delete("catch-marker")
                self.pin_items.clear()
            if self.drawing_items:
                self.canvas.delete("drawing")
                self.drawing_items.clear()
                self.route_geometry = None
            self.drawings_dirty = False
            if self.selected and view.contains(self.selected):
                x = round(self.selected.x * zoom) - view.left
                y = round(self.selected.y * zoom) - view.top
                self.canvas.coords(self.ring, x-13, y-13, x+13, y+13)
                self.canvas.itemconfigure(self.ring, state="normal")
            else:
                self.canvas.itemconfigure(self.ring, state="hidden")

    def draw(self):
        self.draw_pending = False
        # Keep the invalidation pending until the window can paint again.
        self.draw_deferred = _should_defer_draw(self)
        if self.draw_deferred:
            return
        c = self.canvas
        width, height = c.winfo_width(), c.winfo_height()
        if min(width, height) <= 1:
            return
        zoom = self.view_zoom()
        hint_key = (width, height, C.name) if self.current_tab == "sweep" and zoom > UNCOVERED_MAX_ZOOM else None
        hint_changed = hint_key != getattr(self, "uncovered_hint_key", None)
        if hint_changed:
            c.delete("uncovered-hint")
            self.uncovered_hint_key = hint_key
        if hint_changed and hint_key:
            hint = c.create_text(width-px(12), height-px(12), anchor="se", fill=C.TEXT,
                                 text="缩小地图查看未扫点位", font=widgets.FONT, tags="uncovered-hint")
            x1, y1, x2, y2 = c.bbox(hint)
            base = rounded(c, x1-px(5), y1-px(3), x2+px(5), y2+px(3),
                           px(widgets.RADIUS_MD), fill=C.FIELD, outline=C.BORDER, tags="uncovered-hint")
            c.tag_lower(base, hint)
        view = self.region, self.center, zoom, width, height
        changed_view = view != self.marker_view
        layer_key = (self.sweep.version, self.current_tab == "sweep", self.spawn_view(self.region)[0],
                     C.name, self.region_layers())
        if changed_view or layer_key != self.sweep_draw_key or self.drawings_dirty or self.dirty_layers:
            if not (getattr(self, "_zoom_preview", False)
                    and self._draw_zoom_preview(width, height, zoom, layer_key)):
                self.draw_tiles(width, height, zoom, layer_key)
                self.sweep_draw_key = layer_key

        def screen(x, y):
            return screen_point(x, y, self.center, zoom, width, height)

        if changed_view or self.dirty_layers:
            if self.draw_mode:
                self.draw_pins(screen, width, height, zoom)
                c.delete("catch-marker")
                for entry in self.map_view.catches:
                    x, y = screen(entry["x"], entry["y"])
                    c.create_polygon(x, y-7, x+7, y, x, y+7, x-7, y,
                                     fill=C.ACCENT, outline=C.CANVAS, tags="catch-marker")
            self.marker_view = view
            self.dirty_layers = False
            scale_key = self.region, zoom, C.name
            if self.scale_key != scale_key:
                self.scale_photo = ImageTk.PhotoImage(scale_pill(*scale_key), master=self.root)
                c.itemconfigure(self.scale_item, image=self.scale_photo)
                self.scale_key = scale_key
            c.coords(self.scale_item, 10, height-9)
            c.tag_raise("scale")
            c.tag_raise(self.tooltip_box)
            c.tag_raise(self.tooltip)

        if self.draw_mode and (changed_view or self.drawings_dirty):
            self.draw_drawings(screen, view)
        self.draw_trail(screen)
        if self.done_flash and self.done_flash[0] == self.region:
            _, point = self.done_flash
            x, y = screen(point.x, point.y)
            c.coords(self.done_ring, x-18, y-18, x+18, y+18)
            c.itemconfigure(self.done_ring, outline=C.ACCENT, state="normal")
            c.tag_raise(self.done_ring)
        else:
            c.itemconfigure(self.done_ring, state="hidden")
        if self.fix and self.fix.region == self.region:
            x, y = screen(self.fix.x, self.fix.y)
            step = None if self.heading is None else round(self.heading/5) % 72
            if step not in self.player_photos:
                self.player_photos[step] = ImageTk.PhotoImage(player_marker(step), master=self.root)
            c.itemconfigure(self.player, image=self.player_photos[step], state="normal")
            c.coords(self.player, x, y)
            c.tag_raise(self.player)
            c.tag_raise("scale")
            c.tag_raise(self.tooltip_box)
            c.tag_raise(self.tooltip)
        else:
            c.itemconfigure(self.player, state="hidden")

    # —— 画线（玩家自己的跟跑路线）——
    def map_coords(self, event):
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = self.view_zoom()
        return self.clamped(self.center[0]+(event.x-width/2)/zoom, self.center[1]+(event.y-height/2)/zoom)

    def drawings(self, region=None):
        return self.store.data["drawings"].setdefault(region or self.region, [])

    def export_route(self):
        region = self.region
        strokes = self.store.data["drawings"].get(region)
        if not strokes:
            self.status.set("本图没有可导出的路线")
            return
        path = filedialog.asksaveasfilename(
            parent=self.root, title="导出路线", initialfile=f"{REGIONS[region]}路线{ROUTE_EXTENSION}",
            defaultextension=ROUTE_EXTENSION, filetypes=[("路线文件", f"*{ROUTE_EXTENSION}")])
        if not path:
            return
        try:
            write_route_file(path, region, strokes)
        except OSError:
            self.status.set("导出路线失败，请换个位置再试")
        except ValueError as error:
            self.status.set(f"导出路线失败：{error}")
        else:
            self.status.set(f"已导出 {len(strokes)} 条路线")

    def import_route(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="导入路线",
            filetypes=[("路线文件", f"*{ROUTE_EXTENSION}"), ("JSON 文件", "*.json"), ("分享码文本", "*.txt")])
        if not path:
            return
        try:
            incoming = read_route_file(path)
        except OSError:
            self.status.set("导入路线失败：无法读取文件")
            return
        except ValueError as error:
            self.status.set(f"导入路线失败：{error}")
            return
        self.import_route_strokes(incoming)

    def import_route_strokes(self, incoming):
        incoming = {region: strokes for region, strokes in incoming.items() if strokes}
        if len(incoming) == 1 and self.region not in incoming:
            region = next(iter(incoming))
            name = REGIONS[region]
            if not messagebox.askyesno("导入路线", f"这是{name}的路线，要切换到{name}并导入吗？",
                                       parent=self.root):
                return
            self.region_picker.set(region)
            self.choose(region)
        batch = {}
        count = full = duplicates = 0
        for region, strokes in incoming.items():
            added, blocked, skipped = merge_route_strokes(
                self.store.data["drawings"].get(region, ()), strokes)
            full += blocked
            duplicates += skipped
            if added:
                self.drawings(region).extend(added)
                batch[region] = {stroke["id"] for stroke in added}
                count += len(added)
        if batch:
            self.remember_drawing(("import", self.region, batch))
            self.drawings_changed()
        notice = f"已导入 {count} 条"
        if full:
            notice += f"，{full} 条因上限未导入"
        if duplicates:
            notice += f"，{duplicates} 条重复"
        self.status.set(notice)

    def copy_route_share_code(self):
        if self.route_share_job is not None:
            return
        region = self.region
        strokes = self.drawings(region)
        if not strokes:
            self.status.set("本图没有可分享的路线")
            return
        if sum(len(stroke["points"]) for stroke in strokes) <= MAX_POINTS:
            try:
                self.write_route_clipboard(encode_share_code(region, strokes))
            except ValueError as error:
                self.status.set(str(error))
            return
        # Existing strokes are immutable after being added; only the drawing list changes.
        snapshot = list(strokes)
        clipboard = self.route_clipboard_state()
        self.route_share_context = region, snapshot, clipboard
        future = self.route_share_job = Future()

        def encode():
            try:
                future.set_result(encode_share_code(region, snapshot))
            except Exception as error:
                future.set_exception(error)

        Thread(target=encode, name="生成路线分享码", daemon=True).start()
        self.status.set("正在生成路线分享码…")
        self.root.after(SHARE_POLL_MS, self.finish_route_share_code)

    def finish_route_share_code(self):
        future = self.route_share_job
        if not future.done():
            self.root.after(SHARE_POLL_MS, self.finish_route_share_code)
            return
        self.route_share_job = None
        try:
            code = future.result()
            region, strokes, clipboard = self.route_share_context
            if (region == self.region and list(self.drawings(region)) == strokes
                    and clipboard == self.route_clipboard_state()):
                self.write_route_clipboard(code)
            else:
                self.show_completed_share_code(region, code)
        except ValueError as error:
            self.status.set(str(error))
        except Exception:
            logging.exception("生成路线分享码失败")
            self.status.set("生成路线分享码失败")

    def route_clipboard_state(self):
        from . import capture
        get_sequence = getattr(getattr(capture, "user", None), "GetClipboardSequenceNumber", None)
        sequence = get_sequence() if get_sequence else None
        try:
            text = self.root.clipboard_get()
        except tk.TclError:
            text = None
        return sequence, text

    def show_completed_share_code(self, region, code):
        previous = getattr(self, "completed_share_card", None)
        if previous is not None:
            previous.destroy()
        card = self.completed_share_card = self.floating_card()
        title = f"分享码已生成（{REGIONS[region]} 地图）"
        self.completed_share_title = self.floating_header(card, title, self.close_completed_share_card)

        def copy_code():
            self.write_route_clipboard(code)
            self.close_completed_share_card()

        Pill(card, copy_code, "复制", background=C.CARD_ELEVATED).pack(anchor="w", pady=(px(4), 0))
        card.place(relx=.5, rely=1, y=-px(12), anchor="s")
        self.fit_floating_copy(card, self.completed_share_title)
        card.lift()
        self.status.set(title)

    def close_completed_share_card(self):
        if self.completed_share_card is not None:
            self.completed_share_card.destroy()
            self.completed_share_card = None

    def write_route_clipboard(self, code):
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(code)
        except tk.TclError:
            self.status.set("无法写入剪贴板")
        else:
            self.status.set("已复制路线分享码")

    def paste_route_share_code(self):
        try:
            incoming = decode_share_code(self.root.clipboard_get())
        except (tk.TclError, ValueError):
            self.show_route_share_card()
        else:
            self.close_route_share_card()
            self.import_route_strokes(incoming)

    def show_route_share_card(self):
        if self.route_share_card is not None:
            self.route_share_entry.focus_set()
            return
        card = self.route_share_card = self.floating_card()
        self.floating_header(card, "粘贴路线分享码", self.close_route_share_card)
        entry = self.route_share_entry = ttk.Entry(card, width=32)
        entry.pack(fill="x", pady=5)
        hint = ttk.Label(card, style="Muted.TLabel", background=C.CARD_ELEVATED)
        hint.pack(anchor="w")

        def submit(_event=None):
            try:
                incoming = decode_share_code(entry.get())
            except ValueError as error:
                hint.configure(text=str(error))
            else:
                self.close_route_share_card()
                self.import_route_strokes(incoming)
            return "break"

        footer = tk.Frame(card, bg=C.CARD_ELEVATED)
        footer.pack(fill="x")
        Pill(footer, submit, "导入", compact=True, background=C.CARD_ELEVATED).pack(side="left")
        entry.bind("<Return>", submit)
        entry.bind("<Escape>", self.close_route_share_card)
        self.route_share_hint = hint
        self.place_route_share_card()
        card.lift()
        entry.focus_set()

    def place_route_share_card(self):
        self.route_share_card.place(relx=.5, rely=.5, anchor="center")
        self.fit_floating_copy(self.route_share_card, self.route_share_hint)

    def close_route_share_card(self, _event=None):
        if self.route_share_card is not None:
            self.route_share_card.destroy()
            self.route_share_card = None
            self.canvas.focus_set()
            return "break"

    def toggle_draw_mode(self):
        if self.draw_mode:
            self.set_draw_mode(None)
        else:
            self.set_draw_mode("pen")

    def set_draw_mode(self, mode):
        if bool(self.draw_mode) != bool(mode):
            self.dirty_layers = self.drawings_dirty = True
            self.request_draw()
        self.draw_mode = mode
        self.stroke = self.straight_anchor = None
        self.stroke_corners = set()
        self.clear_stroke_preview()
        self.draw_button.update_label("✏ 画线中" if mode else "✏ 画线", bool(mode))
        self.route_draw_button.update_label("画线 / 编辑", bool(mode))
        if mode:
            self.hide_tooltip()
            self.build_draw_palette()
            self.draw_palette.place(x=10, y=10)
            self.draw_palette.lift()
            self.canvas.configure(cursor="pencil" if mode == "pen" else "X_cursor")
            self.status.set("画线模式：按住左键拖动画线，右键拖动平移，滚轮缩放；Ctrl+Z 撤销")
        else:
            self.close_route_share_card()
            if getattr(self, "draw_palette", None) is not None:
                self.draw_palette.place_forget()
            self.canvas.configure(cursor="")
        self.paint_palette()

    def build_draw_palette(self):
        if getattr(self, "draw_palette", None) is not None:
            return
        bar = self.draw_palette = self.floating_card()
        top = tk.Frame(bar, bg=C.CARD_ELEVATED)
        top.pack(fill="x")
        Pill(top, lambda: self.set_draw_mode(None), "✕", compact=True,
             background=C.CARD_ELEVATED).pack(side="right")
        ttk.Label(top, text="按住 Shift 画直线", style="Muted.TLabel",
                  background=C.CARD_ELEVATED).pack(side="left")
        colors = tk.Frame(bar, bg=C.CARD_ELEVATED)
        colors.pack(anchor="w")
        self.swatches = []
        for color in DRAW_COLORS:
            swatch = tk.Canvas(colors, width=px(26), height=px(26), bg=C.CARD_ELEVATED,
                               highlightthickness=0, cursor="hand2")
            swatch.pack(side="left", padx=px(1))
            swatch.bind("<Button-1>", lambda _, value=color: self.pick_color(value))
            self.swatches.append((swatch, color))
        tools = tk.Frame(bar, bg=C.CARD_ELEVATED)
        tools.pack(anchor="w")
        self.eraser_button = Pill(tools, lambda: self.set_draw_mode("pen" if self.draw_mode == "eraser" else "eraser"),
                                  "橡皮擦", compact=True, background=C.CARD_ELEVATED)
        self.eraser_button.pack(side="left")
        Pill(tools, self.undo_drawing, "↶ 撤销", compact=True, background=C.CARD_ELEVATED).pack(side="left", padx=px(3))
        Pill(tools, self.clear_drawings, "清空本图", compact=True, kind="danger", background=C.CARD_ELEVATED).pack(side="left")
        Pill(tools, lambda: self.set_draw_mode(None), "完成", compact=True, kind="primary", background=C.CARD_ELEVATED).pack(
            side="left", padx=px(3))
        for commands in (((self.export_route, "导出路线"), (self.import_route, "导入路线")),
                         ((self.copy_route_share_code, "复制分享码"), (self.paste_route_share_code, "粘贴分享码"))):
            files = tk.Frame(bar, bg=C.CARD_ELEVATED)
            files.pack(anchor="w", pady=(px(3), 0))
            for command, label in commands:
                Pill(files, command, label, compact=True, background=C.CARD_ELEVATED).pack(side="left", padx=(0, px(3)))

    def paint_palette(self):
        for swatch, color in getattr(self, "swatches", ()):
            swatch.delete("all")
            selected = color == self.pen_color and self.draw_mode == "pen"
            if selected:
                swatch.create_oval(px(1), px(1), px(25), px(25), outline=C.TEXT, width=2)
            swatch.create_oval(px(5), px(5), px(21), px(21), fill=color, outline="#10151F", tags=("fixed-color",))
        if getattr(self, "eraser_button", None) is not None:
            self.eraser_button.update_label("橡皮擦", self.draw_mode == "eraser")

    def pick_color(self, color):
        self.pen_color = color
        self.set_draw_mode("pen")

    def pan_drag(self, event):
        if not self.pan_origin:
            return
        x, y, start_x, start_y, zoom = self.pan_origin
        if self.follow:
            self.follow = False
            self.update_follow()
        self.center = self.clamped(start_x-(event.x-x)/zoom, start_y-(event.y-y)/zoom)
        self.request_draw()

    def start_straight_segment(self, _):
        if self.stroke is not None and self.straight_anchor is None:
            self.straight_anchor = len(self.stroke) - 1

    def end_straight_segment(self, _=None):
        if self.stroke is not None and self.straight_anchor is not None:
            self.stroke_corners.update((self.straight_anchor, len(self.stroke) - 1))
            self.straight_anchor = None

    def extend_stroke(self, event):
        if not self.stroke:
            return
        point = list(self.map_coords(event))
        if getattr(event, "state", 0) & 1:
            self.start_straight_segment(event)
            self.stroke[self.straight_anchor + 1:] = [point]
        else:
            self.end_straight_segment()
            if math.dist(point, self.stroke[-1]) * self.view_zoom() < 2:
                return
            self.stroke.append(point)
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        zoom = self.view_zoom()
        coords = [v for p in self.stroke for v in screen_point(*p, self.center, zoom, width, height)]
        c = self.canvas
        if not self.stroke_items:
            self.stroke_items = [c.create_line(*coords, fill="#10151F", width=7, capstyle="round",
                                               joinstyle="round"),
                                 c.create_line(*coords, fill=self.pen_color, width=4, capstyle="round",
                                               tags=("fixed-color",),
                                               joinstyle="round")]
        else:
            for item in self.stroke_items:
                c.coords(item, *coords)

    def clear_stroke_preview(self):
        for item in self.stroke_items:
            self.canvas.delete(item)
        self.stroke_items = []

    def show_route_limit(self):
        self.route_limit_until = perf_counter() + 3
        self.status.set(ROUTE_LIMIT_NOTICE)

    def remember_drawing(self, action):
        self.drawing_undo.append(action)
        if len(self.drawing_undo) > 50:
            del self.drawing_undo[0]

        def points(entry):
            kind, _, payload, *_ = entry
            if kind == "import":
                return sum(map(len, payload.values()))
            if kind == "clear":
                return sum(len(stroke["points"]) for stroke in payload)
            return len(payload["points"])

        retained = sum(map(points, self.drawing_undo))
        while retained > MAX_STROKES * MAX_POINTS:
            retained -= points(self.drawing_undo[0])
            del self.drawing_undo[0]

    def finish_stroke(self):
        self.end_straight_segment()
        points, self.stroke = self.stroke, None
        self.clear_stroke_preview()
        if len(self.drawings()) >= MAX_STROKES:
            self.show_route_limit()
            return
        stroke = new_stroke(points, self.pen_color, self.view_zoom(), self.stroke_corners)
        if stroke:
            self.drawings().append(stroke)
            self.remember_drawing(("add", self.region, stroke))
            self.drawings_changed()

    def erase_at(self, event):
        items = self.canvas.find_overlapping(event.x-4, event.y-4, event.x+4, event.y+4)
        hit = {item for item in items}
        for stroke_id, (shadow, line) in list(self.drawing_items.items()):
            if shadow in hit or line in hit:
                strokes = self.drawings()
                index = next((i for i, s in enumerate(strokes) if s["id"] == stroke_id), None)
                if index is not None:
                    self.remember_drawing(("delete", self.region, strokes[index], index))
                    del strokes[index]
                    self.drawings_changed()
                return

    def clear_drawings(self):
        strokes = self.drawings()
        if not strokes:
            return
        self.remember_drawing(("clear", self.region, list(strokes)))
        strokes.clear()
        self.drawings_changed()
        self.status.set("已清空本图的线；Ctrl+Z 可撤销")

    def undo_drawing(self):
        if not self.drawing_undo:
            self.status.set("没有可以撤销的画线操作")
            return "break"
        action = self.drawing_undo.pop()
        kind, region = action[0], action[1]
        if kind == "import":
            for imported_region, ids in action[2].items():
                strokes = self.drawings(imported_region)
                strokes[:] = [stroke for stroke in strokes if stroke["id"] not in ids]
            self.drawings_changed()
            return "break"
        strokes = self.drawings(region)
        if kind == "add":
            strokes[:] = [s for s in strokes if s["id"] != action[2]["id"]]
        else:
            ids = {stroke["id"] for stroke in strokes}
            candidates = action[2] if kind == "clear" else [action[2]]
            missing = [stroke for stroke in candidates if stroke["id"] not in ids]
            capacity = max(0, MAX_STROKES - len(strokes))
            index = min(action[3], len(strokes)) if kind == "delete" else 0
            strokes[index:index] = missing[:capacity]
            if len(missing) > capacity:
                self.show_route_limit()
                self.status.set(f"路线已达上限，{len(missing) - capacity} 条路线未恢复")
        self.drawings_changed()
        return "break"

    def drawings_changed(self):
        if getattr(self, "current_tab", None) == "routes":
            self.refresh_routes_ui()
        self.drawings_dirty = True
        self.route_geometry = None
        self.overlay_revision += 1
        self.schedule_save()
        self.request_draw()

    def draw_drawings(self, screen, view=None):
        """把本区域的线画到画布上：深色描边 + 彩色主线 + 末端箭头，位于底图之上、点位之下。"""
        c = self.canvas
        cached = getattr(self, "route_geometry", None)
        if view is not None and cached and cached[0] == view and not self.drawings_dirty:
            return
        bounds_cache = getattr(self, "route_bounds", None)
        if self.drawings_dirty or not bounds_cache or bounds_cache[0] != self.region:
            bounds = []
            for stroke in self.drawings():
                points = stroke.get("points", ())
                if len(points) >= 2:
                    xs, ys = zip(*points)
                    bounds.append((stroke, (min(xs), min(ys)), (max(xs), max(ys))))
            bounds_cache = self.route_bounds = self.region, bounds
        width, height = view[-2:] if view is not None else (c.winfo_width(), c.winfo_height())
        strokes = {}
        for stroke, low, high in bounds_cache[1]:
            left, top = screen(*low)
            right, bottom = screen(*high)
            if right < -20 or bottom < -20 or left >= width + 20 or top >= height + 20:
                continue
            for i, (coords, arrow) in enumerate(clipped_route(stroke["points"], screen, width, height)):
                item_key = stroke["id"] if i == 0 else (stroke["id"], i)
                strokes[item_key] = coords, arrow, stroke["color"]
        if view is not None:
            self.route_geometry = view, strokes
        for stroke_id in list(self.drawing_items):
            if stroke_id not in strokes:
                for item in self.drawing_items.pop(stroke_id):
                    c.delete(item)
        for stroke_id, (coords, arrow, color) in strokes.items():
            if stroke_id not in self.drawing_items:
                shadow = c.create_line(*coords, fill="#10151F", width=7, capstyle="round", joinstyle="round",
                                       arrow=arrow, arrowshape=(14, 16, 7), tags=("drawing",))
                line = c.create_line(*coords, fill=color, width=4, capstyle="round",
                                     joinstyle="round", arrow=arrow, arrowshape=(12, 14, 5),
                                     tags=("drawing", "fixed-color"))
                self.drawing_items[stroke_id] = (shadow, line)
            else:
                for item in self.drawing_items[stroke_id]:
                    c.coords(item, *coords)
                    c.itemconfigure(item, arrow=arrow)
        for shadow, line in self.drawing_items.values():
            c.tag_raise(shadow, self.map_item)
            c.tag_raise(line, shadow)
        self.drawings_dirty = False

    def draw_trail(self, screen):
        """用深色描边提高轨迹在亮底图上的可见度。"""
        c = self.canvas
        key = (self.region, self.view_zoom(), self.canvas.winfo_width(), self.canvas.winfo_height(),
               C.name, tuple(self.trail))
        origin = screen(0, 0)
        cached = getattr(self, "trail_view", None)
        self.trail_view = key, origin
        if cached and cached[0] == key:
            if cached[1] != origin and self.trail_items:
                c.move("trail", origin[0] - cached[1][0], origin[1] - cached[1][1])
            return
        points = [screen(*p) for p in self.trail]
        segments = max(0, len(points)-1)
        while len(self.trail_items) < segments:
            under = c.create_line(0, 0, 0, 0, width=px(5), capstyle="round", tags="trail")
            item = c.create_line(0, 0, 0, 0, width=px(3), capstyle="round", tags="trail")
            c.tag_lower(under, self.trail_items[0] if self.trail_items else self.ring)
            c.tag_lower(item, self.ring)
            self.trail_under_items.append(under)
            self.trail_items.append(item)
        for i, (under, item) in enumerate(zip(self.trail_under_items, self.trail_items)):
            shade = C.TRAIL[min(len(C.TRAIL) - 1, (i + 1) * len(C.TRAIL) // max(1, segments))]
            for line, fill in ((under, C.TRAIL_UNDER), (item, shade)):
                if i < segments:
                    c.coords(line, *points[i], *points[i+1])
                c.itemconfigure(line, fill=fill, state="normal" if i < segments else "hidden")

    def visible_pins(self, region, center, zoom, width, height, selected=None, *, hide_done=None, max_points=400):
        index = self.pois.get(region)
        extras = self.extra_points(region)
        done = self.store.done(region)
        filters = self.store.data["filters"]
        allowed = self.search_allowed_ids if region == self.region else None
        hide = self.hide_done.get() if hide_done is None else hide_done
        if index is None and allowed is not None:
            index = POIIndex(())
        if index:
            points = index.visible(center, zoom, width, height, filters, done,
                                   hide, extras, selected, allowed, max_points=max_points)
        else:
            points = [p for p in extras if enabled(p.category, filters) or p == selected]
        return points, done

    def overlay_pins(self, region, center, zoom, width, height):
        # 悬浮额外小地图不保留已完成的灰标+绿勾，直接移除已完成点位（同时避免遮挡邻近未完成点）。
        return self.visible_pins(region, center, zoom, width, height, hide_done=True)

    def draw_pins(self, screen, width, height, zoom):
        c = self.canvas
        points, done = self.visible_pins(self.region, self.center, zoom, width, height, self.selected)
        existing = {p.id: item for item, p in self.pin_items.items()}
        self.pin_items = {}
        for p in points:
            photo = self.pin_image(p.category, p.id in done)
            item = existing.pop(p.id, None)
            x, y = screen(p.x, p.y)
            if item is None:
                item = c.create_image(x, y, image=photo, tags=("pin",))
                c.tag_lower(item, self.ring)
            else:
                c.coords(item, x, y)
                if c.itemcget(item, "image") != str(photo):
                    c.itemconfigure(item, image=photo)
            self.pin_items[item] = p
        for item in existing.values():
            c.delete(item)
        if self.selected in points:
            x, y = screen(self.selected.x, self.selected.y)
            c.coords(self.ring, x-13, y-13, x+13, y+13)
            c.itemconfigure(self.ring, state="normal")
        else:
            c.itemconfigure(self.ring, state="hidden")

    def cancel_timers(self, event):
        if event.widget is not self.root:
            return
        for name in ("poll_timer", "overlay_timer", "draw_timer", "zoom_settle_timer", "save_pending",
                     "migration_notice_timer", "done_feedback_timer", "hotkey_hint_timer", "startup_style_timer",
                     "startup_guard_timer", "update_timer", "search_timer", "marker_undo_timer"):
            timer = getattr(self, name, None)
            if timer is not None:
                self.root.after_cancel(timer)
                setattr(self, name, None)

    def close(self):
        if self.lan:
            self.drain_lan_actions(128)
        # 记下当前区域的缩放（主窗口 + 悬浮窗），下次进入该区域时沿用
        if self.region in REGIONS:
            self.store.data["zooms"]["main"][self.region] = self.zoom
            self.store.data["zooms"]["overlay"][self.region] = self.overlay.settings["zoom"]
        if self.save_pending is not None:
            self.root.after_cancel(self.save_pending)
        if not self.flush_store() and not messagebox.askyesno(
                "退出", "进度还没保存成功（文件可能被占用）。仍然退出？", parent=self.root):
            return
        if self.lan:
            self.lan.stop(wait=False)
        if self.lan_start is not None:
            def stop_after_start(future):
                if not future.cancelled() and future.exception() is None:
                    future.result()[0].stop(wait=False)
            self.lan_start.add_done_callback(stop_after_start)
        try:
            save({**self.settings, "geometry": self.root.geometry(),
                  "zoom": round(self.zoom, 4), "region": self.choice, "last_region": self.region})
        except OSError:
            logging.exception("保存设置失败")
        self.worker.stop.set()
        self.worker.cancel_asset_download()
        self.root.destroy()
