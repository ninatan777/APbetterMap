"""Player-centered Windows overlay and physical-pixel placement."""
import re
import ctypes as c
import math
from ctypes import wintypes as w
import logging
from time import perf_counter
import tkinter as tk
from tkinter import font

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from . import capture
from .explore import compose_coverage_box, coverage_dirty_box, coverage_mask
from .hotkey import hotkey_hint
from .locator import MAX_SPEED
from .mapdata import REGIONS
from .render import (LEGACY_PIN_STYLE, PresetOverlayViewport, SpawnViewport, pin,
                     player_marker, screen_point, viewport_image)
from .theme import C

TRANSPARENT, TOPMOST, TOOLWINDOW, LAYERED, NOACTIVATE = 0x20, 0x8, 0x80, 0x80000, 0x08000000
NO_ACTIVATE_POS = 0x0010 | 0x0200  # SWP_NOACTIVATE | SWP_NOOWNERZORDER
WARNING = "悬浮窗挡住了游戏小地图，请挪开或开启「对截屏隐身」"
OVERLAY_MARGIN = 96
OVERLAY_FRAME_INTERVAL = .030
OVERLAY_MOTION_DURATION = .16
OVERLAY_IDLE_INTERVAL = 0.20
AUTO_HIDE_DELAY = 0.50
AUTO_HIDE_SEARCH_MISSES = 3
AUTO_HIDE_SEARCH_FALLBACK = 6.0


def draw_lines(image, strokes, center, zoom, width, height):
    """把玩家画的线画进悬浮窗底图：深色描边 + 彩色主线 + 末端箭头。"""
    from PIL import ImageDraw
    draw = ImageDraw.Draw(image)
    for stroke in strokes:
        pts = [screen_point(x, y, center, zoom, width, height) for x, y in stroke["points"]]
        if len(pts) < 2:
            continue
        draw.line(pts, fill="#10151F", width=6)
        draw.line(pts, fill=stroke["color"], width=3, joint="curve")
        (x1, y1), (x2, y2) = pts[-2], pts[-1]
        angle = math.atan2(y2 - y1, x2 - x1)
        head = [(x2 + 9 * math.cos(angle), y2 + 9 * math.sin(angle)),
                (x2 + 7 * math.cos(angle + 2.4), y2 + 7 * math.sin(angle + 2.4)),
                (x2 + 7 * math.cos(angle - 2.4), y2 + 7 * math.sin(angle - 2.4))]
        draw.polygon(head, fill=stroke["color"], outline="#10151F")


def overlay_style(style, editing):
    required = style | TOPMOST | TOOLWINDOW | LAYERED | NOACTIVATE
    return required & ~TRANSPARENT if editing else required | TRANSPARENT


def relative_to_screen(position, client):
    x, y, width, height = client
    return x + round(position[0]*width), y + round(position[1]*height)


def screen_to_relative(position, client):
    x, y, width, height = client
    return (position[0]-x)/width, (position[1]-y)/height


def monitor_work_area(hwnd):
    if not hasattr(capture, "monitor_from_window"):
        return None
    monitor = capture.monitor_from_window(hwnd, 2)
    if monitor:
        info = capture.MonitorInfo(c.sizeof(capture.MonitorInfo))
        if capture.get_monitor_info(monitor, c.byref(info)):
            work = info.work
            return work.left, work.top, work.right - work.left, work.bottom - work.top
    return None


def clamp_rect(rect, client, work_area=None):
    x, y, width, height = rect
    left, top, cw, ch = client
    if work_area:
        wx, wy, ww, wh = work_area
        right, bottom = min(left + cw, wx + ww), min(top + ch, wy + wh)
        left, top = max(left, wx), max(top, wy)
        cw, ch = right - left, bottom - top
        if min(cw, ch) <= 0:
            return None
    width = min(cw, 600, max(160, width))
    height = min(ch, 600, max(160, height))
    return (max(left, min(x, left+cw-width)), max(top, min(y, top+ch-height)),
            width, height)


def intersects_roi(rect, roi, margin=12):
    if not roi:
        return False
    x, y, width, height = rect
    left, top, rw, rh = roi
    return (x < left+rw+margin and left-margin < x+width
            and y < top+rh+margin and top-margin < y+height)


STATUS_TEXT_LIMIT = 8


STATUS_SEPARATORS = re.compile(r"\s*[·，,；;：:（(]\s*")


def short_tracker_status(text):
    # 只取第一段（「搜索中 · 宽范围」→「搜索中」），避免在词中间截断；仍过长才硬截。
    head = STATUS_SEPARATORS.split(text.strip(), maxsplit=1)[0]
    return (head or text)[:STATUS_TEXT_LIMIT]


class OverlayWindow:
    def __init__(self, master, settings, changed):
        self.master, self.settings, self.changed = master, settings, changed
        self.editing = self.shown = False
        self.preview = False  # 主窗口里打开了悬浮窗设置卡片：显示出来方便边看边调
        self.presets = lambda region: ()
        self.preset_viewport = PresetOverlayViewport()
        self.lines = lambda region: ()  # 玩家画的线（由主窗口提供）
        self.coverage = lambda region: (None, None)
        self.spawn = lambda region: (None, None)
        self.spawn_cache = SpawnViewport()
        self.catches = lambda region: ()
        self.region_layers = lambda: (False, False, False)
        self.pin_style = lambda: LEGACY_PIN_STYLE
        self.tracker_status = "等待地图"
        self.hwnd = self.window = self.rect = self.client = self.drag = None
        self.failed = False
        self.overlap = self.affinity_error = False
        self.last_input = 0
        self.drag_cursor = None
        self.opacity = self.affinity = None
        self.wheel_delta = 0
        self.last_fix = self.fix_received = self.motion = None
        self.player_item = None
        self.player_photos = {}
        self.drag_started = None
        self.base = self.base_qpos = None
        self._terrain_rgb = self._fg_rgba = self._base_rgb = self._cov_mask = None
        self._base_anchor = self._cov_key = None
        self.photo = self.stale_photo = None
        self.draw_key = self.crop_key = self.chrome_key = self.toast_key = None
        self.next_draw = 0
        self.toast = None
        self.hotkey_hint_until = 0
        self.shown_game = None
        self.unreadable_since = self.searching_since = None
        self.search_misses = 0
        self.auto_hidden = False

    def create(self):
        window = self.window = tk.Toplevel(self.master, takefocus=False)
        window.withdraw()
        window.overrideredirect(True)
        window.title("APbetterMap · 悬浮小地图")
        window.wm_attributes("-toolwindow", True, "-topmost", True, "-alpha", .85)
        canvas = self.canvas = tk.Canvas(window, bg=C.CANVAS, highlightthickness=0, takefocus=False)
        canvas.pack(fill="both", expand=True)
        self.map_item = canvas.create_image(0, 0, anchor="nw")
        self.border = canvas.create_rectangle(0, 0, 0, 0, width=2)
        self.status_bg = canvas.create_rectangle(0, 0, 0, 0, width=0)
        self.status = canvas.create_text(0, 0, anchor="nw", font=("Microsoft YaHei UI", 9))
        self.hint_bg = canvas.create_rectangle(0, 0, 0, 0, width=0)
        self.hint = canvas.create_text(0, 0, anchor="sw", justify="left", font=("Microsoft YaHei UI", 9))
        self.grip = canvas.create_line(0, 0, 0, 0, width=2)
        self.keys_bg = canvas.create_rectangle(0, 0, 0, 0, width=0)
        self.keys_font = font.Font(canvas, family="Microsoft YaHei UI", size=8)
        self.keys_text = canvas.create_text(0, 0, anchor="sw", font=self.keys_font)

        self.toast_bg = canvas.create_rectangle(0, 0, 0, 0, width=0, state="hidden")
        self.toast_text = canvas.create_text(0, 0, anchor="s", justify="center", state="hidden",
                                             font=("Microsoft YaHei UI", 9))
        self.toast_key = None

        # Tk_MapWindow creates the native wrapper and leaves it hidden in WithdrawnState.
        version = tk.TkVersion
        library = c.CDLL(f"tk{str(version).replace('.', '')}t.dll")
        bind = capture.bind
        ptr = c.c_void_p
        main_window = bind(library, "Tk_MainWindow", ptr, ptr)
        find = bind(library, "Tk_NameToWindow", ptr, ptr, c.c_char_p, ptr)
        prepare = bind(library, "Tk_MapWindow", None, ptr)
        interp = window.tk.interpaddr()
        token = find(interp, str(window).encode("utf-8"), main_window(interp))
        if not token:
            raise RuntimeError("无法初始化悬浮窗")
        prepare(token)
        hwnd = int(window.wm_frame(), 0)
        if hwnd == window.winfo_id() or capture.visible(hwnd):
            raise RuntimeError("无法创建隐藏的悬浮窗")
        user = capture.user
        self.get_style = bind(user, "GetWindowLongW", w.LONG, w.HWND, c.c_int)
        self.set_style = bind(user, "SetWindowLongW", w.LONG, w.HWND, c.c_int, w.LONG)
        self.position = bind(user, "SetWindowPos", w.BOOL, w.HWND, w.HWND, *([c.c_int]*4), w.UINT)
        self.set_affinity = bind(user, "SetWindowDisplayAffinity", w.BOOL, w.HWND, w.DWORD)
        self.cursor = bind(user, "GetCursorPos", w.BOOL, c.POINTER(w.POINT))
        self.hwnd = hwnd
        self.apply_style()
        self.install_mouse_handler(window.winfo_id(), canvas.winfo_id())
        self.apply_opacity()

    def install_mouse_handler(self, *children):
        # Handle presses before Tk's implicit pointer grab. Poll only during a local drag.
        callback = c.WINFUNCTYPE(w.LPARAM, w.HWND, w.UINT, w.WPARAM, w.LPARAM, c.c_size_t, c.c_size_t)
        bind = capture.bind
        controls = c.WinDLL("comctl32")
        subclass = bind(controls, "SetWindowSubclass", w.BOOL, w.HWND, callback, c.c_size_t, c.c_size_t)
        default = bind(controls, "DefSubclassProc", w.LPARAM, w.HWND, w.UINT, w.WPARAM, w.LPARAM)

        @callback
        def handler(hwnd, message, wp, lp, _id, _ref):
            if message == 0x21:  # WM_MOUSEACTIVATE
                return 3  # MA_NOACTIVATE
            if message in (0x201, 0x203):  # WM_LBUTTONDOWN / WM_LBUTTONDBLCLK
                if self.editing and self.shown and self.rect:
                    point = w.POINT()
                    if self.cursor(c.byref(point)):
                        x, y, width, height = self.rect
                        resize = point.x >= x+width-20 and point.y >= y+height-20
                        self.drag = (point.x-x, point.y-y, width, height, resize)
                        self.drag_cursor = (point.x, point.y)
                        self.last_input = perf_counter()
                        if self.drag_started:
                            self.drag_started()
                return 0
            if message == 0x20A:  # WM_MOUSEWHEEL
                if self.editing and self.shown:
                    self.wheel_delta += c.c_short(wp >> 16).value
                    self.last_input = perf_counter()
                return 0
            # Keep Tk from taking an implicit grab for the other mouse buttons too.
            if message in (0x204, 0x206, 0x207, 0x209, 0x20B, 0x20D):
                return 1 if message in (0x20B, 0x20D) else 0
            return default(hwnd, message, wp, lp)

        self.mouse_handler = handler
        for hwnd in (self.hwnd, *children):
            if not subclass(hwnd, handler, 1, 0):
                raise RuntimeError("无法初始化悬浮窗鼠标交互")

    def apply_style(self):
        wanted = overlay_style(self.get_style(self.hwnd, -20), self.editing)
        self.set_style(self.hwnd, -20, wanted)
        if self.get_style(self.hwnd, -20) != wanted:
            raise RuntimeError("无法设置悬浮窗的窗口样式")

    def apply_opacity(self):
        opacity = self.settings["opacity"]
        if self.opacity != opacity:
            self.window.wm_attributes("-alpha", opacity)
            self.opacity = opacity

    def set_editing(self, editing, now):
        self.editing = editing
        self.last_input = now
        if not editing:
            self.drag = None
            self.wheel_delta = 0
        if self.hwnd:
            self.apply_style()
        self.changed()

    def hide(self, *, keep_game=False):
        if self.shown:
            capture.show_window(self.hwnd, 0)
            self.shown = False
            if not keep_game:
                self.shown_game = None
        self.drag = None
        self.wheel_delta = 0
        self.fix_received = self.motion = None

    def set_tracking_state(self, state, now, search_misses=0):
        if state == "正在校准小地图":
            return
        if state == "小地图不可见":
            if self.unreadable_since is None:
                self.unreadable_since = now
            self.searching_since = None
            self.search_misses = 0
            return
        if state == "搜索中":
            self.unreadable_since = None
            if self.searching_since is None:
                self.searching_since = now
            self.search_misses = max(0, int(search_misses or 0))
            return
        self.unreadable_since = self.searching_since = None
        self.search_misses = 0
        self.auto_hidden = False

    def update_motion(self, now, hwnd, fix, heading):
        if fix is None:
            self.fix_received = self.motion = None
            return
        target = fix.region, (fix.x, fix.y), None if heading is None else round(heading/5) % 72
        received = self.fix_received
        previous = self.last_fix
        if received and received[0] == hwnd and previous == target:
            return
        origin = self.display_fix(now)
        self.last_fix = target
        self.fix_received = hwnd, now
        self.motion = None
        if received and received[0] == hwnd and previous[0] == target[0]:
            gap = now - received[1]
            zoom = self.settings["zoom"]
            moved = any(round(a*zoom) != round(b*zoom) for a, b in zip(origin[1], target[1]))
            turned = None not in (origin[2], target[2]) and origin[2] != target[2]
            if ((moved or turned) and 0 < gap <= .35
                    and math.dist(previous[1], target[1]) <= 10 + MAX_SPEED * gap):
                self.motion = now, min(gap, OVERLAY_MOTION_DURATION), origin[1], origin[2]

    def display_fix(self, now):
        if self.motion is None:
            return self.last_fix
        start, duration, origin, angle = self.motion
        if now >= start + duration:
            self.motion = None
            return self.last_fix
        fraction = max(0, (now - start) / duration)
        region, target, heading = self.last_fix
        center = tuple(a + (b - a) * fraction for a, b in zip(origin, target))
        if heading is not None and angle is not None:
            turn = (heading - angle + 36) % 72 - 36
            heading = round(angle + turn * fraction) % 72
        return region, center, heading

    def edit_input(self, now):
        steps = int(self.wheel_delta / 120)
        if steps:
            self.wheel_delta -= steps * 120
            self.settings["opacity"] = round(min(1, max(.3, self.settings["opacity"] + steps*.05)), 2)
            self.last_input = now
            self.changed()
        if not self.drag:
            return
        if not capture._key_state(1) & 0x8000:
            self.drag = None
            return
        point = w.POINT()
        if not self.cursor(c.byref(point)):
            return
        if self.drag_cursor != (point.x, point.y):
            self.drag_cursor = (point.x, point.y)
            self.last_input = now
        ox, oy, width, height, resize = self.drag
        if resize:
            x, y = self.rect[:2]
            left, top, cw, ch = self.client
            x, y = min(max(x, left), left+max(0, cw-160)), min(max(y, top), top+max(0, ch-160))
            rect = x, y, min(left+cw-x, point.x-x+width-ox), min(top+ch-y, point.y-y+height-oy)
        else:
            rect = point.x-ox, point.y-oy, width, height
        rect = clamp_rect(rect, self.client, self.work_area)
        if rect is None:
            return
        if rect != self.rect:
            self.settings["x"], self.settings["y"] = screen_to_relative(rect[:2], self.client)
            self.settings["w"], self.settings["h"] = (max(160, size) for size in rect[2:])
            self.changed()
            return rect
        return None

    def move_drag(self, now):
        """Move only the native window between regular geometry/visibility polls."""
        rect = self.edit_input(now)
        if rect and self.position(self.hwnd, -1, *rect, NO_ACTIVATE_POS):
            self.rect = rect

    def update(self, now, snapshot, fix, heading, maps, pins, revision):
        hwnd, previous_client, roi = snapshot
        self.update_motion(now, hwnd, fix, heading)
        if self.editing and now-self.last_input >= 60:
            self.set_editing(False, now)
        self.client = capture.window_client(hwnd) if hwnd and self.settings["enabled"] else None
        if self.failed or not self.client:
            self.overlap = False
            self.unreadable_since = self.searching_since = None
            self.search_misses = 0
            self.auto_hidden = False
            self.hide()
            return
        self.work_area = monitor_work_area(hwnd)
        show = self.editing or self.preview or capture.foreground() == hwnd
        if not show:
            self.hide()
        else:
            self.prepare_to_show()
            if not self.hwnd:
                return
            self.edit_input(now)
        cfg = self.settings
        default_size = max(180, round(300*self.client[3]/1440))
        rect = clamp_rect((*relative_to_screen((cfg["x"], cfg["y"]), self.client),
                           cfg["w"] or default_size, cfg["h"] or default_size), self.client, self.work_area)
        if rect is None:
            self.overlap = False
            self.hide()
            return
        if roi and previous_client[2:] == self.client[2:]:
            roi = (roi[0]+self.client[0]-previous_client[0],
                   roi[1]+self.client[1]-previous_client[1], *roi[2:])
        else:
            roi = None
        if self.hwnd and self.affinity != cfg["exclude_capture"]:
            self.affinity = cfg["exclude_capture"]
            self.affinity_error = not self.set_affinity(self.hwnd, 0x11 if self.affinity else 0)
        self.overlap = intersects_roi(rect, roi) and (not cfg["exclude_capture"] or self.affinity_error)
        if not show:
            return
        should_auto_hide = False
        if (not self.editing and not self.preview and not self.overlap
                and cfg.get("hide_when_unreadable", True)):
            if self.unreadable_since is not None:
                should_auto_hide = (not self.shown or self.auto_hidden
                                    or now - self.unreadable_since >= AUTO_HIDE_DELAY)
            elif self.searching_since is not None:
                should_auto_hide = (
                    self.auto_hidden
                    or self.search_misses >= AUTO_HIDE_SEARCH_MISSES
                    or now - self.searching_since >= AUTO_HIDE_SEARCH_FALLBACK
                )
        if should_auto_hide:
            self.auto_hidden = True
            self.hide(keep_game=True)
            return
        self.auto_hidden = False
        self.apply_opacity()
        if rect != self.rect or not self.shown:
            if self.rect is None or rect[2:] != self.rect[2:]:
                self.window.geometry(f"{rect[2]}x{rect[3]}")
            first_show = not self.shown
            before = capture.foreground() if first_show else None
            if not self.position(self.hwnd, -1, *rect, NO_ACTIVATE_POS | 0x0040):
                return
            # Tk handles a native show as a state transition and may ignore its size.
            if first_show:
                self.position(self.hwnd, -1, *rect, NO_ACTIVATE_POS)
                after = capture.foreground()
                if before != after and after == self.hwnd:
                    logging.error("显示悬浮窗时前台窗口发生变化")
                if self.affinity and self.affinity_error:
                    self.affinity_error = not self.set_affinity(self.hwnd, 0x11)
                    self.overlap = intersects_roi(rect, roi) and self.affinity_error
            self.rect, self.shown = rect, True
        if self.shown_game != hwnd:
            self.shown_game = hwnd
            self.hotkey_hint_until = now + 5
        self.draw_chrome(*rect[2:], fix is None, self.shortcut_reminder(now))
        self.draw(now, *rect[2:], fix is None, maps, pins, revision)

        self.draw_toast(now, *rect[2:])

    def show_toast(self, message, deadline):
        if self.shown:
            self.toast = message, deadline

    def draw_toast(self, now, width, height):
        canvas = self.canvas
        if self.toast and now < self.toast[1]:
            state_key = (self.toast[0], width, height, C.TEXT, C.PANEL)
            if state_key != self.toast_key:
                canvas.coords(self.toast_text, width / 2, height - 6)
                canvas.itemconfigure(self.toast_text, anchor="s", text=self.toast[0],
                                     width=max(1, width - 20), fill=C.TEXT, state="normal")
                left, top, right, bottom = canvas.bbox(self.toast_text)
                canvas.coords(self.toast_bg, left - 6, top - 2, right + 6, bottom + 2)
                canvas.itemconfigure(self.toast_bg, fill=C.PANEL, state="normal")
                canvas.tag_raise(self.toast_bg)
                canvas.tag_raise(self.toast_text)
                self.toast_key = state_key
        else:
            self.toast = None
            if self.toast_key is not None:
                canvas.itemconfigure(self.toast_bg, state="hidden")
                canvas.itemconfigure(self.toast_text, state="hidden")
                self.toast_key = None

    def prepare_to_show(self):
        if not self.hwnd:
            try:
                self.create()
            except (OSError, AttributeError, RuntimeError, tk.TclError):
                logging.exception("初始化悬浮窗失败")
                self.failed = True
                if self.window is not None:
                    self.window.destroy()
                self.hwnd = self.window = None

    def shortcut_reminder(self, now):
        if self.shown and (now < self.hotkey_hint_until or self.settings["hotkey_footer"]):
            return hotkey_hint(self.settings), now < self.hotkey_hint_until
        return "", False

    def draw_chrome(self, width, height, stale, reminder):
        region = self.last_fix[0] if self.last_fix and not stale else None
        label = self.tracker_status if stale else "已定位"
        key = (width, height, region, label, self.editing, self.overlap, C.name,
               self.settings["hotkey"], reminder)
        if key == self.chrome_key:
            return
        self.chrome_key = key
        canvas = self.canvas
        canvas.configure(bg=C.CANVAS)
        canvas.coords(self.border, 2, 2, width-2, height-2)
        canvas.itemconfigure(self.border, outline=C.ACCENT if self.editing else C.BORDER,
                             dash=(5, 4) if self.editing else ())
        status = REGIONS.get(region, "")
        status = " · ".join(filter(None, (status, label)))
        canvas.coords(self.status, 8, 6)
        canvas.itemconfigure(self.status, text=status, fill=C.TEXT)
        hint = ""
        if self.editing:
            hint = f"拖动调整 · 滚轮调透明度 · 再按 {self.settings['hotkey']} 或点「锁定」完成"
        if self.overlap:
            hint = "\n".join(filter(None, (hint, WARNING)))
        text, transient = reminder
        if text:
            self.keys_font.configure(size=8)
            measured = self.keys_font.measure(text)
            if measured > width-16:
                pixels = self.keys_font.metrics("ascent") + self.keys_font.metrics("descent")
                size = max(8, int(pixels * (width-16) / measured) - 2)
                self.keys_font.configure(size=-size)
        canvas.coords(self.keys_text, 8, height-5)
        canvas.itemconfigure(self.keys_text, text=text, width=max(1, width-16),
                             fill=C.TEXT if transient else C.MUTED)
        footer_top = canvas.bbox(self.keys_text)[1] - 4 if text else height
        canvas.coords(self.hint, 8, min(height-18, footer_top))
        canvas.itemconfigure(self.hint, text=hint, width=max(1, width-16), fill=C.ACCENT_TEXT)
        canvas.coords(self.grip, width-18, height-5, width-5, height-18, width-5, height-5, width-18, height-5)
        canvas.itemconfigure(self.grip, fill=C.ACCENT, state="normal" if self.editing else "hidden")
        for label, background in ((self.status, self.status_bg), (self.hint, self.hint_bg),
                                  (self.keys_text, self.keys_bg)):
            if canvas.itemcget(label, "text"):
                x1, y1, x2, y2 = canvas.bbox(label)
                canvas.coords(background, x1-3, y1-1, x2+3, y2+1)
                canvas.itemconfigure(background, fill=C.PANEL, state="normal")
            else:
                canvas.itemconfigure(background, state="hidden")

    def _build_static_layers(self, region, anchor, zoom, bw, bh, data, pins, spawn, borders, outer):
        terrain = Image.new("RGB", (bw, bh), C.CANVAS)
        if data is not None and anchor is not None:
            crop = viewport_image(data, anchor, zoom, bw, bh, None, C.name, region=region,
                                  region_layers=(borders, False, outer), spawn=spawn, spawn_cache=self.spawn_cache)
            if crop:
                image, x, y = crop
                terrain.paste(image, (x, y))
        terrain_rgb = np.array(terrain, dtype=np.uint8)
        fg_rgba = None
        if data is not None and anchor is not None:
            presets = self.presets(region)
            lines = self.lines(region)
            catches = self.catches(region)
            points, done = pins(region, anchor, zoom, bw, bh)
            undone = [p for p in points if p.id not in done]
            if presets or lines or catches or undone:
                fg = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
                if presets:
                    self.preset_viewport.composite(fg, presets, anchor, zoom)
                if lines:
                    draw_lines(fg, lines, anchor, zoom, bw, bh)
                if catches:
                    painter = ImageDraw.Draw(fg)
                    for entry in catches:
                        x, y = screen_point(entry["x"], entry["y"], anchor, zoom, bw, bh)
                        painter.polygon(((x, y-6), (x+6, y), (x, y+6), (x-6, y)),
                                        fill=C.ACCENT, outline=C.CANVAS)
                if undone:
                    style = self.pin_style()
                    for p in undone:
                        x, y = screen_point(p.x, p.y, anchor, zoom, bw, bh)
                        icon = pin(p.category, False, style)
                        fg.alpha_composite(icon, (round(x-icon.width/2), round(y-icon.height/2)))
                fg_rgba = np.array(fg, dtype=np.uint8)
        return terrain_rgb, fg_rgba

    def draw(self, now, width, height, stale, maps, pins, revision):
        region, center, heading = self.display_fix(now) or (None, None, None)
        data = maps.get(region)
        zoom = self.settings["zoom"]
        q_pos = (round(center[0] * zoom), round(center[1] * zoom)) if center is not None else None
        coverage_version, cells = self.coverage(region)
        spawn_version, spawn = self.spawn(region)
        borders, _, outer = self.region_layers()
        static_key = (region, zoom, width, height, id(data), revision, C.name,
                      spawn_version, borders, outer)
        coverage_key = (coverage_version, cells is not None)
        layer_key = (static_key, coverage_key)
        key = (layer_key, q_pos, heading, stale)
        if key == self.draw_key:
            return
        # Don't delay the last animation frame, stale transition, or a new static layer.
        # Coverage-only updates during active motion align with the next 30ms frame so they never
        # break the animation cadence.
        if (now < self.next_draw and self.draw_key and self.draw_key[0][0] == static_key
                and stale == self.draw_key[-1] and (self.motion or data is None)):
            return
        margin = OVERLAY_MARGIN if (data is not None and center is not None) else 0
        reuse_base = (
            self.base is not None
            and static_key == self.crop_key
            and (
                q_pos == self.base_qpos
                or (
                    margin > 0
                    and q_pos is not None
                    and self.base_qpos is not None
                    and max(abs(q_pos[0] - self.base_qpos[0]), abs(q_pos[1] - self.base_qpos[1])) <= margin
                )
            )
        )
        bw, bh = width + 2 * margin, height + 2 * margin
        if not reuse_base:
            anchor = (q_pos[0] / zoom, q_pos[1] / zoom) if q_pos is not None else center
            self._terrain_rgb, self._fg_rgba = self._build_static_layers(
                region, anchor, zoom, bw, bh, data, pins, spawn, borders, outer)
            self._base_rgb = np.empty_like(self._terrain_rgb)
            inside = (coverage_mask(cells, anchor, zoom, bw, bh)
                      if (data is not None and anchor is not None and cells is not None) else None)
            compose_coverage_box(self._base_rgb, self._terrain_rgb, self._fg_rgba,
                                 inside, C.EXPLORED, (0, 0, bw, bh))
            self.base = Image.fromarray(self._base_rgb, "RGB")
            self._cov_mask = inside
            self._base_anchor = anchor
            self._cov_key = coverage_key
            self.crop_key = static_key
            self.base_qpos = q_pos
            if margin:
                self.photo = ImageTk.PhotoImage(self.base, master=self.window)
        elif coverage_key != self._cov_key:
            anchor = self._base_anchor
            inside = (coverage_mask(cells, anchor, zoom, bw, bh)
                      if (data is not None and anchor is not None and cells is not None) else None)
            dirty = coverage_dirty_box(self._cov_mask, inside, bw, bh)
            if dirty is not None:
                ux0, uy0, ux1, uy1 = dirty
                compose_coverage_box(self._base_rgb, self._terrain_rgb, self._fg_rgba,
                                     inside, C.EXPLORED, dirty)
                patch = Image.fromarray(self._base_rgb[uy0:uy1, ux0:ux1], "RGB")
                self.base.paste(patch, (ux0, uy0))
                if margin and self.photo is not None:
                    if (ux1 - ux0) * (uy1 - uy0) * 3 <= bw * bh * 2 and hasattr(self.window, "tk"):
                        patch_photo = ImageTk.PhotoImage(patch, master=self.window)
                        self.window.tk.call(str(self.photo), "copy", str(patch_photo), "-to", ux0, uy0)
                    else:
                        self.photo.paste(self.base)
            self._cov_mask = inside
            self._cov_key = coverage_key
        if margin and not stale:
            # The canvas clips the oversized image. Moving it does not copy
            # pixels across the Python/Tk boundary or redraw pins.
            if not reuse_base or not self.draw_key or self.draw_key[-1]:
                self.canvas.itemconfigure(self.map_item, image=self.photo)
            self.canvas.coords(self.map_item, self.base_qpos[0] - q_pos[0] - margin,
                               self.base_qpos[1] - q_pos[1] - margin)
            if self.player_item is None:
                self.player_item = self.canvas.create_image(0, 0)
                self.canvas.tag_raise(self.player_item, self.map_item)
            if heading not in self.player_photos:
                self.player_photos[heading] = ImageTk.PhotoImage(player_marker(heading), master=self.window)
            if not self.draw_key or self.draw_key[0][0] != static_key or self.draw_key[-1]:
                self.canvas.coords(self.player_item, width // 2, height // 2)
            if not self.draw_key or self.draw_key[2:] != key[2:] or self.draw_key[0][0] != static_key:
                self.canvas.itemconfigure(self.player_item, image=self.player_photos[heading], state="normal")
            self.stale_photo = None
        else:
            if self.player_item is not None:
                self.canvas.itemconfigure(self.player_item, state="hidden")
            if margin:
                x = margin + q_pos[0] - self.base_qpos[0]
                y = margin + q_pos[1] - self.base_qpos[1]
                image = self.base.crop((x, y, x + width, y + height))
            else:
                image = self.base.copy()
            if center is not None:
                image = image.convert("RGBA")
                marker = player_marker(heading)
                image.alpha_composite(marker, ((width-marker.width)//2, (height-marker.height)//2))
                if stale:
                    image = Image.blend(image, Image.new("RGBA", image.size, C.CANVAS), .5)
            self.stale_photo = ImageTk.PhotoImage(image, master=self.window)
            if not margin:
                self.photo = self.stale_photo
            self.canvas.coords(self.map_item, 0, 0)
            self.canvas.itemconfigure(self.map_item, image=self.stale_photo)
        self.draw_key = key
        interval = OVERLAY_FRAME_INTERVAL if margin else OVERLAY_IDLE_INTERVAL
        self.next_draw = now + interval
