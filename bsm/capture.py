"""游戏窗口定位与只读抓屏。"""
from contextlib import contextmanager
import ctypes as c
from ctypes import wintypes as w
import logging
import math
import os
from pathlib import PureWindowsPath
import re
import sys

import numpy as np

from .calibrate import (calibrate_cloud_minimap, calibrate_minimap, clipped_roi, game_viewport, pad_roi, plausible,
                        prior_circle, prior_distance, roi_bounds, search_size)
from . import config
from .config import load, save_calibration
from .mount import mount_crop

DPI_AWARENESS_RESULT = None
REFERENCE_ROI = (40, 20, 350, 310)


class CaptureHealth:
    def __init__(self):
        self.problem = None
        self.since = 0

    def update(self, now, frame, state, fullscreen, foreground, hwnd, *, dark_client=False):
        problem = None
        if state == "抓屏失败":
            problem = "抓屏失败"
        elif fullscreen and foreground and (dark_client or self.dark(frame)):
            problem = "全屏画面过暗"
        identity = hwnd, problem
        if identity != self.problem:
            self.problem, self.since = identity, now
        return f"{problem}，请试试无边框或窗口化" if problem and now - self.since >= 3 else None

    @staticmethod
    def dark(frame):
        return bool(isinstance(frame, np.ndarray) and frame.size and frame[::4, ::4].max() <= 18)


def scaled_roi(left, top, width, height):
    if width <= 0 or height <= 0:
        return None
    scale = height / 1440
    x1, y1, x2, y2 = (round(v * scale) for v in REFERENCE_ROI)
    if x2 > width or y2 > height or x1 >= x2 or y1 >= y2:
        return None
    return {"left": left+x1, "top": top+y1, "width": x2-x1, "height": y2-y1}


if sys.platform == "win32":
    class MonitorInfo(c.Structure):
        _fields_ = [("size", w.DWORD), ("monitor", w.RECT), ("work", w.RECT), ("flags", w.DWORD)]

    user = c.WinDLL("user32", use_last_error=True)
    kernel = c.WinDLL("kernel32", use_last_error=True)
    enum_proc = c.WINFUNCTYPE(w.BOOL, w.HWND, w.LPARAM)

    def bind(library, name, result, *args):
        function = getattr(library, name)
        function.restype, function.argtypes = result, args
        return function

    enum_windows = bind(user, "EnumWindows", w.BOOL, enum_proc, w.LPARAM)
    window_pid = bind(user, "GetWindowThreadProcessId", w.DWORD, w.HWND, c.POINTER(w.DWORD))
    window_class = bind(user, "GetClassNameW", c.c_int, w.HWND, w.LPWSTR, c.c_int)
    window_title = bind(user, "GetWindowTextW", c.c_int, w.HWND, w.LPWSTR, c.c_int)
    window_style = bind(user, "GetWindowLongW", c.c_long, w.HWND, c.c_int)
    visible = bind(user, "IsWindowVisible", w.BOOL, w.HWND)
    iconic = bind(user, "IsIconic", w.BOOL, w.HWND)
    get_window_rect = bind(user, "GetWindowRect", w.BOOL, w.HWND, c.POINTER(w.RECT))
    client_rect = bind(user, "GetClientRect", w.BOOL, w.HWND, c.POINTER(w.RECT))
    client_to_screen = bind(user, "ClientToScreen", w.BOOL, w.HWND, c.POINTER(w.POINT))
    window_from_point = bind(user, "WindowFromPoint", w.HWND, w.POINT)
    ancestor = bind(user, "GetAncestor", w.HWND, w.HWND, w.UINT)
    foreground = bind(user, "GetForegroundWindow", w.HWND)
    hook_proc = c.WINFUNCTYPE(w.LPARAM, c.c_int, w.WPARAM, w.LPARAM)
    set_hook = bind(user, "SetWindowsHookExW", w.HHOOK, c.c_int, hook_proc, w.HINSTANCE, w.DWORD)
    next_hook = bind(user, "CallNextHookEx", w.LPARAM, w.HHOOK, c.c_int, w.WPARAM, w.LPARAM)
    unhook = bind(user, "UnhookWindowsHookEx", w.BOOL, w.HHOOK)
    thread_id = bind(kernel, "GetCurrentThreadId", w.DWORD)
    show_window = bind(user, "ShowWindow", w.BOOL, w.HWND, c.c_int)
    set_foreground = bind(user, "SetForegroundWindow", w.BOOL, w.HWND)
    is_window = bind(user, "IsWindow", w.BOOL, w.HWND)
    _key_state = bind(user, "GetAsyncKeyState", c.c_short, c.c_int)
    monitor_from_window = bind(user, "MonitorFromWindow", w.HMONITOR, w.HWND, w.DWORD)
    get_monitor_info = bind(user, "GetMonitorInfoW", w.BOOL, w.HMONITOR, c.POINTER(MonitorInfo))

    def mouse_down():
        return any(_key_state(k) & 0x8000 for k in (1, 2, 0x12))  # 鼠标左右键或 Alt 按住 = 用户在主动切换
    open_process = bind(kernel, "OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
    close_handle = bind(kernel, "CloseHandle", w.BOOL, w.HANDLE)
    process_image = bind(kernel, "QueryFullProcessImageNameW", w.BOOL, w.HANDLE,
                         w.DWORD, w.LPWSTR, c.POINTER(w.DWORD))


def configure_process():
    if sys.platform != "win32":
        return
    global DPI_AWARENESS_RESULT
    DPI_AWARENESS_RESULT = c.WinDLL("shcore").SetProcessDpiAwareness(2)
    current = bind(kernel, "GetCurrentProcess", w.HANDLE)
    set_priority = bind(kernel, "SetPriorityClass", w.BOOL, w.HANDLE, w.DWORD)
    set_priority(current(), 0x4000)


@contextmanager
def suppress_startup_activation():
    @hook_proc
    def prevent_activation(code, wp, lp):
        if code == 5:  # HCBT_ACTIVATE
            return 1
        return next_hook(None, code, wp, lp)

    hook = set_hook(5, prevent_activation, None, thread_id())  # WH_CBT
    if not hook:
        raise c.WinError(c.get_last_error())
    try:
        yield
    finally:
        unhook(hook)


# 国服窗口/进程叫 AzurPromilia；日服等其他服在后面带区服后缀（玩家反馈日服是 …JP）。
# 后缀只认 2~6 个字母，排除启动器、安装、更新程序。
GAME_NAME = re.compile(r"azur[\s_-]*promilia[\s_-]*(.*)")
SHIPPING = re.compile(r"[\s_-]+(?:win64(?:[\s_-]+shipping)?|shipping)$")
SERVER = re.compile(r"[a-z]{2,6}[0-9]{0,2}")
NOT_GAME = {"setup", "update", "patch", "launch", "launcher", "helper", "config",
            "repair", "crash", "report", "uninst", "demo", "editor", "test", "updater"}
ENGINE_CLASSES = {"UnrealWindow", "UnityWndClass"}
LATIN_TITLE = re.compile(r"azur[\s_-]*promilia")
CHANNEL_EXE = re.compile(r"(?:tap(?:tap)?[\s_-]*azur[\s_-]*promilia|"
                         r"azur[\s_-]*promilia[\s_-]*tap(?:tap)?)")


def is_game_name(name):
    match = GAME_NAME.fullmatch(SHIPPING.sub("", name.strip().casefold()))
    if not match:
        return False
    suffix = match[1]
    if not suffix:
        return True
    brackets = {"(": ")", "（": "）", "[": "]", "［": "］"}
    if suffix[0] in brackets and suffix[-1] == brackets[suffix[0]]:
        suffix = suffix[1:-1].strip()
    return bool(SERVER.fullmatch(suffix)) and suffix.rstrip("0123456789") not in NOT_GAME


def game_title_fallback(title, class_name, width, height):
    title = title.casefold()
    return (class_name in ENGINE_CLASSES and width >= 640 and height >= 360
            and not any(word in title for word in NOT_GAME)
            and game_title_keyword(title) not in ("", "云·"))


def game_title_keyword(title):
    title = title.casefold()
    for keyword in ("蓝色星原", "旅谣"):
        if keyword in title:
            return keyword
    if LATIN_TITLE.search(title):
        return "azur promilia"
    return "云·" if "云·" in title else ""


WEB_BROWSERS = {"chrome", "msedge", "firefox", "opera", "brave", "vivaldi", "arc", "360se", "360chrome",
                "qqbrowser", "sogouexplorer", "2345explorer", "liebao", "maxthon", "quark", "chromium"}
# 浏览器里标题带游戏名的多半是视频、攻略、Wiki 页面，只有像云游戏的才放进「可能是游戏」。
NOT_CLOUD_PAGE = ("哔哩哔哩", "bilibili", "视频", "攻略", "wiki", "百科", "贴吧", "知乎", "抖音",
                  "小红书", "youtube", "直播", "地图工具", "taptap")


def web_browser(exe_stem):
    return exe_stem.casefold() in WEB_BROWSERS


def cloud_page(title):
    title = title.casefold()
    return (("云" in title or "cloud" in title) and game_title_keyword(title) != ""
            and not any(word in title for word in NOT_CLOUD_PAGE))


def browser_window(class_name):
    name = class_name.casefold()
    return name == "mozillawindowclass" or name.startswith("chrome_widgetwin_")


def eligible_game_window(exe_stem, class_name, title):
    stem, title = exe_stem.casefold(), title.casefold()
    return (not browser_window(class_name)
            and not any(word in stem or word in title for word in NOT_GAME))


def list_windows(*, engine_only=False, include_minimized=False):
    windows = []
    checked = {}
    own_pid = os.getpid()
    path = c.create_unicode_buffer(32768)
    title = c.create_unicode_buffer(512)
    class_name = c.create_unicode_buffer(256)

    @enum_proc
    def visit(hwnd, _):
        if not visible(hwnd) or (not include_minimized and iconic(hwnd)):
            return True
        rect = w.RECT()
        if not client_rect(hwnd, c.byref(rect)) or rect.right < 640 or rect.bottom < 360:
            return True
        pid = w.DWORD()
        window_pid(hwnd, c.byref(pid))
        if pid.value == own_pid:
            return True
        kind = class_name.value if window_class(hwnd, class_name, len(class_name)) else ""
        if engine_only and kind not in ENGINE_CLASSES:
            return True
        caption = title.value if window_title(hwnd, title, len(title)) else ""
        if pid.value not in checked:
            handle = open_process(0x1000, False, pid.value)
            stem = ""
            if handle:
                try:
                    size = w.DWORD(len(path))
                    if process_image(handle, 0, path, c.byref(size)):
                        exe = PureWindowsPath(path.value)
                        if exe.suffix.casefold() == ".exe":
                            stem = exe.stem
                finally:
                    close_handle(handle)
            checked[pid.value] = stem
        windows.append((hwnd, checked[pid.value], kind, caption, rect.right, rect.bottom))
        return True

    enum_windows(visit, 0)
    return windows


def game_window_choices():
    """Return likely games and other selectable windows for the manual picker."""
    likely, other = [], []
    for window in list_windows(include_minimized=True):
        hwnd, stem, kind, title, width, height = window
        class_name = kind.casefold()
        if (not stem or not kind or not title.strip() or width < 640 or height < 360
                or stem.casefold() == "taskmgr"
                or class_name in {"cabinetwclass", "explorewclass",
                                  "taskmanagerwindow", "ime", "msctfime ui"}
                or window_style(hwnd, -20) & 0x80):  # GWL_EXSTYLE / WS_EX_TOOLWINDOW
            continue
        if (kind in ENGINE_CLASSES and eligible_game_window(stem, kind, title)
                or (cloud_page(title) if browser_window(kind) or web_browser(stem)
                    else game_title_keyword(title))):
            likely.append(window)
        else:
            other.append(window)
    return likely, other


class GameWindowPreference(dict):
    """Runtime copy of the saved choice, with a capture diagnostic snapshot."""
    hwnd = None
    picked_hwnd = None
    diagnostics = None


def preferred_game_window(windows, preferred):
    if not preferred:
        return None
    keyword = game_title_keyword(preferred["title"]) if browser_window(preferred["class"]) else ""
    picked = getattr(preferred, "picked_hwnd", None)

    def rank(window):
        hwnd, _, _, title, width, height = window
        matches = (bool(LATIN_TITLE.search(title.casefold())) if keyword == "azur promilia"
                   else bool(keyword and keyword in title.casefold()))
        exact_pick = hwnd == picked and (matches or title == preferred["title"])
        return matches, exact_pick, width * height

    matches = (window for window in windows
               if window[1].casefold() == preferred["exe_stem"].casefold()
               and window[2] == preferred["class"])
    return max(matches, key=rank, default=None)


def find_game(preferred=None):
    windows = list_windows()
    selected = preferred_game_window(windows, preferred)
    if isinstance(preferred, GameWindowPreference):
        preferred.hwnd = selected[0] if selected else None
    if selected is not None:
        return selected[0]
    candidates = []
    front = foreground()
    for hwnd, stem, kind, title, width, height in windows:
        name = stem.casefold()
        if (not eligible_game_window(stem, kind, title) or "云·" in title
                or "cloud" in name or "stream" in name):
            continue
        if (is_game_name(stem) or CHANNEL_EXE.fullmatch(SHIPPING.sub("", name))
                or (kind in ENGINE_CLASSES and "promilia" in name)
                or game_title_fallback(title, kind, width, height)):
            candidates.append((hwnd == front, width * height, hwnd))
    return max(candidates, default=(False, 0, None))[2]


def window_client(hwnd):
    origin, rect = w.POINT(), w.RECT()
    if (not hwnd or not visible(hwnd) or iconic(hwnd)
            or not client_rect(hwnd, c.byref(rect))
            or not client_to_screen(hwnd, c.byref(origin))):
        return None
    if rect.right > 0 and rect.bottom > 0:
        return origin.x, origin.y, rect.right, rect.bottom


def window_rect(hwnd):
    if sys.platform != "win32" or not hwnd or not visible(hwnd) or iconic(hwnd):
        return None
    rect = w.RECT()
    if not get_window_rect(hwnd, c.byref(rect)):
        return None
    width, height = rect.right - rect.left, rect.bottom - rect.top
    return (rect.left, rect.top, width, height) if width > 0 and height > 0 else None


def capture_roi(left, top, width, height, circle):
    if circle is None:
        return scaled_roi(left, top, width, height), (0, 0, 0, 0)
    (x1, y1, x2, y2), padding = clipped_roi(roi_bounds(*circle), width, height)
    return dict(left=left+x1, top=top+y1, width=x2-x1, height=y2-y1), padding


def stable_circle(previous, current):
    if previous is not None and current is not None:
        if max(math.dist(previous[:2], current[:2]), abs(previous[2]-current[2])) <= 1.5:
            return previous
    return current


class Capture:
    def __init__(self):
        import mss
        self.screen_factory = mss.mss
        self.screen = None
        self.retry_screen_at = 0
        self.screen_backoff = .5
        self.recovery_index = 0
        self.circle_source = "default"
        self.is_foreground = False
        self.hwnd = None
        self.next_find = 0
        self.preferred_window = None
        self.cloud = False
        self.viewport = None
        self.next_viewport_check = 0
        self.viewport_misses = 0
        self.overlay_rect = None
        self.fullscreen = False
        self.dark_client = False
        self.next_calibration = 0
        self.last_good = 0
        self.client_key = None
        self.circle = None
        self.check_cache = False
        self.logged_calibration = None
        self._window_snapshot = (None, None, None)
        settings = load()
        self.calibration = settings["calibration"]
        self.manual = settings.get("manual_minimap", {})

    def close(self):
        if self.screen is not None:
            try:
                self.screen.close()
            finally:
                self.screen = None

    def reset_calibration(self, now):
        if self.client_key is None:
            return False
        width, height = self.client_key[1:3]
        size = f"{width}x{height}"
        for key in {self.client_size(), getattr(self, "manual_used", None)} & set(getattr(self, "manual", {})):
            self.manual = config.save_manual_minimap(key, None)
        self.manual_used = None
        if not self.cloud:
            with config._SAVE_LOCK:
                settings = config.read_settings(strict=True)
                stored = settings.get("calibration")
                if isinstance(stored, dict) and size in stored:
                    del stored[size]
                    config._write(settings)
            self.calibration.pop(size, None)
        self.viewport = None
        self.circle = None
        self.circle_source = "default"
        self.check_cache = False
        self.recovery_index = 0
        self.last_good = now
        self.next_calibration = now
        return True

    def client_size(self):
        """手动小地图位置的保存键：电脑客户端 "宽x高"，云游戏 / 其他窗口 "cloud:宽x高"。"""
        if self.client_key is None:
            return None
        size = f"{self.client_key[1]}x{self.client_key[2]}"
        return f"cloud:{size}" if getattr(self, "cloud", False) else size

    def manual_circle(self, key):
        """当前窗口的手动小地图位置。没有完全相同的尺寸时，用同类窗口、同宽高比的记录按高度等比缩放
        （例如浏览器窗口最大化 / 还原），返回 (圆, 来源键)。"""
        manual = getattr(self, "manual", {})
        if key in manual:
            return tuple(manual[key]), key
        prefix, _, size = key.rpartition(":")
        width, height = map(int, size.split("x"))
        for other in reversed(list(manual)):
            other_prefix, _, other_size = other.rpartition(":")
            ow, oh = map(int, other_size.split("x"))
            if other_prefix == prefix and abs(ow / oh - width / height) < .01:
                k = height / oh
                return tuple(v * k for v in manual[other]), other
        return None, None

    def set_manual(self, size, circle, now):
        """玩家手动指定（circle=None 时取消）当前分辨率的小地图位置。"""
        self.manual = config.save_manual_minimap(size, circle)
        self.calibration.pop(size, None)
        self.manual_used = None
        if circle is not None and size not in self.manual:
            raise ValueError("小地图位置超出游戏画面")
        if self.client_size() == size:
            self.circle = None
            self.circle_source = "default"
            self.check_cache = False
            self.recovery_index = 0
            self.last_good = now
            self.next_calibration = now

    def window_dpi(self):
        if self.hwnd and sys.platform == "win32" and hasattr(user, "GetDpiForWindow"):
            return bind(user, "GetDpiForWindow", w.UINT, w.HWND)(self.hwnd) or None
        return None

    @property
    def window_snapshot(self):
        return self._window_snapshot

    def foreground_now(self):
        return bool(self.hwnd and foreground() == self.hwnd)

    def report(self, state, now):
        if self.client_key is None:
            return
        if state == "已定位" or state.startswith("跟踪中"):
            self.last_good = now
        if state == "已定位":
            self.recovery_index = 0
            if self.circle is not None and not self.cloud and self.circle_source != "manual":
                width, height = self.client_key[1:3]
                self._save_calibration(f"{width}x{height}")

    def _save_calibration(self, size):
        if self.calibration.get(size) == list(self.circle):
            return
        try:
            save_calibration(size, self.circle)
        except OSError:
            logging.exception("保存小地图校准失败")
        else:
            self.calibration[size] = list(self.circle)

    def _use_circle(self, size, circle, source):
        circle = stable_circle(self.circle, circle)
        if circle is not self.circle or self.circle_source == "default":
            self.circle_source = source
        self.circle = circle
        previous = self.logged_calibration
        if (previous is None or previous[:2] != (size, source)
                or max(abs(a-b) for a, b in zip(previous[2], circle)) > 2):
            logging.info("小地图校准: %s %s -> 中心(%.0f,%.0f) 半径%.0f", size, source, *circle)
            self.logged_calibration = size, source, circle

    def _grab(self, roi):
        return np.asarray(self.screen.grab(roi))[:, :, :3].copy()

    def occluded(self, left, top, width, height):
        from .overlay import intersects_roi
        overlay = getattr(self, "overlay_rect", None)
        return overlay is not None and intersects_roi(overlay, (left, top, width, height), margin=0)

    def _calibrate(self, left, top, width, height, size, *, recover=False, cloud_frame=None):
        if self.cloud:
            if self.occluded(left, top, width, height):
                return
            frame = cloud_frame if cloud_frame is not None else self._grab(
                dict(left=left, top=top, width=width, height=height))
            self.dark_client = CaptureHealth.dark(frame)
            detection, source, self.viewport = calibrate_cloud_minimap(frame)
            if detection is not None:
                self._use_circle(size, detection[:3], source)
            self.client_key = (*self.client_key[:6], self.viewport)
            return
        # Give each crop a search window before switching to the next recovery mode.
        mode = self.recovery_index % 3
        if recover:
            self.recovery_index += 1
            if mode == 1:
                self.circle = None
                self.circle_source = "default"
                self.check_cache = False
                return
        sw, sh = search_size(width, height)
        clipped_search = self.occluded(left, top, sw, sh)
        search_areas = [(sw, sh)]
        if clipped_search:
            # Keep the original client-space origin and exclude the overlay
            # from calibration pixels. It often sits just beside the HUD.
            ox, oy, _, _ = self.overlay_rect
            clear_width = max(0, ox - left)
            clear_height = max(0, oy - top)
            _, _, expected_right, expected_bottom = roi_bounds(
                *(self.circle or prior_circle(width, height)))
            search_areas = sorted(
                [(clear_width, sh), (sw, clear_height)],
                key=lambda area: (area[0] >= expected_right and area[1] >= expected_bottom,
                                  area[0] * area[1]),
                reverse=True,
            )
        cached = self.circle if self.check_cache and not recover else None
        for sw, sh in search_areas:
            if min(sw, sh) < 20:
                continue
            frame = self._grab(dict(left=left, top=top, width=sw, height=sh))
            if not clipped_search:
                self.dark_client = CaptureHealth.dark(frame)
            detection, source = calibrate_minimap(frame, (width, height), cached,
                                                  prefer_hough=recover and mode == 0)
            if detection is None:
                continue
            if clipped_search:
                _, _, right, bottom = roi_bounds(*detection[:3])
                if right > sw or bottom > sh:
                    continue
            self.check_cache = False
            self._use_circle(size, detection[:3], source)
            return
        if not clipped_search and min(sw, sh) >= 20:
            self.check_cache = False


    def character_keys(self):
        if self.hwnd and foreground() == self.hwnd:
            states = [(key, _key_state(key)) for key in (0x31, 0x32, 0x33)]
            down = frozenset(key for key, state in states if state & 0x8000)
            tapped = any(state & 1 for _, state in states)
            return down, tapped
        return None

    def grab_client(self, mount_only=False, *, region=None):
        hwnd, client, _ = self.window_snapshot
        if not hwnd or not client or foreground() != hwnd:
            return None
        left, top, width, height = client
        if mount_only:
            x, y = mount_crop(width, height)
            left, top, width, height = left + x, top + y, width - x, height - y
        elif region is not None:
            x, y, width, height = region
            left, top = left + x, top + y
        if self.occluded(left, top, width, height):
            return None
        from mss.exception import ScreenShotError
        try:
            return self._grab(dict(left=left, top=top, width=width, height=height))
        except ScreenShotError:
            return None

    def grab(self, now, calibrating=lambda: None, *, defer_recovery=False):
        from mss.exception import ScreenShotError
        if now < self.retry_screen_at:
            return None, "抓屏失败"
        try:
            if self.screen is None:
                self.screen = self.screen_factory()
            result = self._grab_window(now, calibrating, defer_recovery)
        except ScreenShotError:
            if isinstance(self.preferred_window, GameWindowPreference):
                self.preferred_window.diagnostics = None
            try:
                self.close()
            except ScreenShotError:
                logging.debug("关闭抓屏失败", exc_info=True)
            self.retry_screen_at = now + self.screen_backoff
            self.screen_backoff = min(8, 2 * self.screen_backoff)
            self.next_find = self.next_calibration = now
            self._window_snapshot = (self.hwnd, None, None)
            self.is_foreground = False
            return None, "抓屏失败"
        self.screen_backoff = .5
        return result

    def _grab_window(self, now, calibrating, defer_recovery):
        preference = self.preferred_window
        if now >= self.next_find:
            self.hwnd = find_game(preference)
            self.next_find = now + 1
        cloud = bool(isinstance(preference, GameWindowPreference) and self.hwnd
                     and preference.hwnd == self.hwnd and preference["class"] not in ENGINE_CLASSES)
        self.is_foreground = self.foreground_now()
        client = window_client(self.hwnd)
        if client is None:
            self.fullscreen = False
            self.dark_client = False
            if isinstance(preference, GameWindowPreference):
                preference.diagnostics = None
            self.client_key = None
            self._window_snapshot = (self.hwnd, None, None)
            return None, "未找到游戏"
        left, top, width, height = client
        monitor = monitor_from_window(self.hwnd, 2) if sys.platform == "win32" else None
        self.fullscreen = False
        if monitor:
            info = MonitorInfo(c.sizeof(MonitorInfo))
            if get_monitor_info(monitor, c.byref(info)):
                bounds = info.monitor
                self.fullscreen = (left, top, left + width, top + height) == (
                    bounds.left, bounds.top, bounds.right, bounds.bottom)
        key = self.hwnd, width, height, monitor, self.window_dpi(), cloud
        size = f"{width}x{height}"
        if self.client_key is None or key != self.client_key[:6]:
            old_key = self.client_key
            self.cloud = cloud
            self.viewport = None
            self.next_viewport_check = now
            self.viewport_misses = 0
            self.dark_client = False
            self.client_key = (*key, None)
            self.last_good = now
            self.check_cache = False
            self.logged_calibration = None
            same_geometry = old_key is None or old_key[3:5] == key[3:5]
            cached = self.calibration.get(size) if not cloud and same_geometry else None
            self.circle = None
            self.circle_source = "default"
            self.recovery_index = 0
            self.next_calibration = now
            if (isinstance(cached, list) and len(cached) == 3
                    and all(type(value) in (int, float) and math.isfinite(value) for value in cached)):
                x, y, r = cached
                if plausible(x, y, r, height) and r <= x < width-r and r <= y < height-r:
                    self.circle = tuple(cached)
                    self.circle_source = "cache"
                    self.check_cache = prior_distance(self.circle, prior_circle(width, height)) > .05
                    if not self.check_cache:
                        self._use_circle(size, self.circle, "cache")
        cloud_frame = None
        if (cloud and self.circle is not None and self.is_foreground
                and now >= getattr(self, "next_viewport_check", 0)
                and not self.occluded(*client)):
            self.next_viewport_check = now + 2
            cloud_frame = self._grab(dict(left=left, top=top, width=width, height=height))
            self.dark_client = CaptureHealth.dark(cloud_frame)
            viewport = game_viewport(cloud_frame)
            self.viewport_misses = self.viewport_misses + 1 if viewport is None else 0
            changed = (self.viewport is not None and self.viewport_misses >= 2 if viewport is None
                       else self.viewport is None or any(abs(a - b) > 8 for a, b in zip(viewport, self.viewport)))
            if changed:
                self.viewport = viewport
                self.client_key = (*key, viewport)
                self.circle = None
                self.circle_source = "default"
                self.next_calibration = self.last_good = now
        manual, self.manual_used = self.manual_circle(self.client_size())
        if manual is not None:
            # 玩家手动框选过小地图：直接用，不再自动校准或换位置。
            if self.circle != manual or self.circle_source != "manual":
                self.circle, self.circle_source, self.check_cache = manual, "manual", False
                logging.info("小地图校准: %s manual -> 中心(%.0f,%.0f) 半径%.0f", self.client_size(), *manual)
        recover = now - self.last_good >= 10
        recovery_due = max(self.next_calibration, self.last_good + 10)
        if manual is not None:
            calibrate = False
        elif recover:
            calibrate = not defer_recovery or self.recovery_index > 0 or now >= recovery_due + 4
        else:
            calibrate = self.circle is None or self.check_cache
        if now >= self.next_calibration and calibrate and self.is_foreground:
            self.next_calibration = now + (5 if recover else 3)
            calibrating()
            if cloud_frame is None:
                self._calibrate(*client, size, recover=recover)
            else:
                self._calibrate(*client, size, recover=recover, cloud_frame=cloud_frame)
        if isinstance(preference, GameWindowPreference):
            preference.diagnostics = ({
                "window_type": "云游戏窗口", "viewport_rect": self.viewport,
                "window_class": preference["class"], "window_exe_stem": preference["exe_stem"],
            } if cloud else None)
        if cloud and self.circle is None:
            self._window_snapshot = (self.hwnd, client, None)
            return None, "小地图不可见"
        roi, padding = capture_roi(*client, self.circle)
        screen_roi = tuple(roi[k] for k in ("left", "top", "width", "height")) if roi else None
        self._window_snapshot = (self.hwnd, client, screen_roi)
        if roi is None or self.occluded(*screen_roi):
            return None, "小地图不可见"
        if not roi["width"] or not roi["height"]:
            return pad_roi(np.zeros((0, 0, 3), dtype=np.uint8), padding), None
        center = w.POINT(roi["left"] + roi["width"]//2, roi["top"] + roi["height"]//2)
        if ancestor(window_from_point(center), 2) != self.hwnd:
            return None, "小地图不可见"
        frame = self._grab(roi)
        self.dark_client = CaptureHealth.dark(frame)
        return pad_roi(frame, padding), None
