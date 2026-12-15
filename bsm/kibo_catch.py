"""抓捕结算画面识别：WinRT 中文 OCR 识别左上角「异色 / 星彩」前缀 + OpenCV 识别右侧三星彩色天赋（闪光）。"""
import asyncio
from dataclasses import dataclass
import logging
import re
from threading import Lock
from time import monotonic

import cv2
import numpy as np

PREFIX_PATTERN = re.compile(r"(异色|星彩)([\u4e00-\u9fff]{1,10})?")
CATCH_KEYWORDS = ("放生", "小屋", "点击空白", "空白区域", "查看详情", "家园")
NON_CATCH_BOT_KEYWORDS = ("奇波小屋", "奇波喂食", "整理", "总评", "拖拽", "喂食", "星识", "战斗信息", "基础信息", "潜能")
NON_CATCH_HEADER_KEYWORDS = ("奇波小屋", "奇波喂食", "小屋", "喂食")


@dataclass(frozen=True)
class CatchFrame:
    is_catch_screen: bool
    is_special: bool = False
    prefix: str = ""
    name: str = ""
    shiny: bool = False


class WinOcr:
    """进程内 Windows WinRT 简体中文 OCR 封装（线程安全，失败时安全退回空字符串）。"""

    def __init__(self):
        self._lock = Lock()
        self._engine = None
        self._loop = None
        self._failed = False
        self._recognize_failures = 0
        self._retry_at = 0
        self.notice = None

    def _close_loop(self):
        loop, self._loop = self._loop, None
        if loop is not None and not loop.is_closed():
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass

    def _run_async(self, coro):
        loop = self._loop
        if loop is None or loop.is_closed():
            loop = self._loop = asyncio.new_event_loop()
        return loop.run_until_complete(coro)

    def _ensure_engine(self):
        if self._failed and monotonic() < self._retry_at:
            return None
        if self._engine is not None:
            return self._engine
        try:
            from winrt.windows.globalization import Language
            from winrt.windows.media.ocr import OcrEngine
            from winrt.windows.graphics.imaging import BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap
            from winrt.windows.security.cryptography import CryptographicBuffer
            import winrt.windows.storage.streams
            import winrt.windows.foundation.collections

            engine = OcrEngine.try_create_from_language(Language("zh-Hans-CN"))
            if engine is None:
                self.disable("缺少中文 OCR 语言包")
                return None
            self._bitmap = SoftwareBitmap, BitmapPixelFormat.BGRA8, BitmapAlphaMode.PREMULTIPLIED
            self._buffer = CryptographicBuffer
            self._engine = engine
            self._failed = False
            self._recognize_failures = 0
            self.notice = None
            return engine
        except Exception:  # noqa: BLE001
            self.disable("无法启动中文 OCR")
            return None

    def initialize(self):
        with self._lock:
            self._ensure_engine()

    def disable(self, reason="识别连续失败，稍后重试"):
        notice = f"文字识别不可用：{reason}"
        if notice != self.notice:
            logging.warning("%s，已停用自动抓捕识别和自动标记完成，稍后重试", notice)
        self.notice = notice
        self._failed = True
        self._engine = None
        self._close_loop()
        self._retry_at = monotonic() + 30

    @property
    def unavailable(self):
        return self._failed

    async def _read(self, engine, bitmap):
        return await engine.recognize_async(bitmap)

    def recognize(self, bgr):
        if bgr is None or bgr.size == 0:
            return ""
        with self._lock:
            engine = self._ensure_engine()
            if engine is None:
                return ""
            try:
                h, w = bgr.shape[:2]
                if h < 120:
                    scale = 2 if h >= 60 else 3
                    bgr = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
                    h, w = bgr.shape[:2]
                limit = type(engine).max_image_dimension
                if max(h, w) > limit:
                    scale = limit / max(h, w)
                    w, h = max(1, round(w * scale)), max(1, round(h * scale))
                    bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
                bgra = cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)
                buf = self._buffer.create_from_byte_array(bgra.tobytes())
                bitmap, pixel_format, alpha = self._bitmap
                with bitmap.create_copy_from_buffer(buf, pixel_format, w, h, alpha) as bmp:
                    result = self._run_async(self._read(engine, bmp))
                text = " ".join(line.text.replace(" ", "") for line in result.lines)
            except Exception:  # noqa: BLE001
                self._close_loop()
                if self._recognize_failures == 0:
                    logging.exception("Windows OCR 识别失败")
                self._recognize_failures += 1
                if self._recognize_failures >= 5:
                    self.disable()
                return ""
            self._recognize_failures = 0
            return text


_DEFAULT_OCR = WinOcr()


def default_ocr(bgr):
    return _DEFAULT_OCR.recognize(bgr)


def _is_rainbow_circle(patch_bgr, cx, cy, radius):
    ph, pw = patch_bgr.shape[:2]
    yy, xx = np.ogrid[:ph, :pw]
    circle = (xx - cx) ** 2 + (yy - cy) ** 2 <= radius ** 2
    area = int(circle.sum())
    if area < 40:
        return False

    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    if float(v_ch[circle].mean()) < 165.0:
        return False

    sat = circle & (s_ch > 35) & (v_ch > 140)
    hues = h_ch[sat]
    if hues.size < max(40, area * 0.12):
        return False

    bins = np.bincount(hues // 15, minlength=12)
    active_bins = int((bins >= max(6, area * 0.008)).sum())
    warm_rp = int(((h_ch < 15) | (h_ch >= 150))[sat].sum())
    cool = int(((h_ch >= 75) & (h_ch < 140))[sat].sum())
    if active_bins < 4:
        return False
    min_side = max(16, area * 0.03)
    if warm_rp < min_side or cool < min_side:
        return False
    return min(warm_rp, cool) / max(warm_rp, cool) >= 0.25


def _enhance_white_text(bgr):
    """增强浅色/复杂背景上的白色标题文字对比度，提高 WinRT OCR 对「星彩/异色」前缀的召回。"""
    h, w = bgr.shape[:2]
    scale = 3 if h < 70 else (2 if h < 130 else 1)
    up = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC) if scale > 1 else bgr
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    sigma = max(5.0, up.shape[0] * 0.08)
    bg = cv2.GaussianBlur(gray, (0, 0), sigma)
    diff = cv2.subtract(gray, bg)
    norm = cv2.normalize(diff, None, 0, 255, cv2.NORM_MINMAX)
    _, otsu = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(255 - otsu, cv2.COLOR_GRAY2BGR)


def _enhance_dark_text(bgr):
    """增强底部浅色面板上深色操作提示文字的局部对比度。"""
    h, w = bgr.shape[:2]
    scale = 2 if h < 200 else 1
    up = cv2.resize(bgr, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC) if scale > 1 else bgr
    gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)


def detect_rainbow_talent(frame_bgr):
    """检测抓捕画面右侧天赋区是否存在三星彩色天赋徽章（闪光）。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return False
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 200:
        return False
    cx = w / 2.0
    rx1 = max(0, int(cx + 0.10 * h))
    rx2 = min(w, int(cx + 0.50 * h))
    ry1 = int(0.18 * h)
    ry2 = min(h, int(0.60 * h))
    if rx2 - rx1 < 24 or ry2 - ry1 < 24:
        return False

    roi = frame_bgr[ry1:ry2, rx1:rx2]
    rh, rw = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    min_r = max(8, int(0.018 * h))
    max_r = max(min_r + 4, int(0.038 * h))
    circles = cv2.HoughCircles(
        cv2.GaussianBlur(gray, (5, 5), 1.5),
        cv2.HOUGH_GRADIENT,
        1.2,
        max(16, int(0.05 * h)),
        param1=60,
        param2=20,
        minRadius=min_r,
        maxRadius=max_r,
    )
    candidates = []
    if circles is not None:
        for cx_r, cy_r, r in circles[0]:
            px, py = int(round(cx_r)), int(round(cy_r))
            base_r = max(min_r, int(round(r)))
            pad_r = min(max_r, max(min_r, int(round(r * 1.15))))
            candidates.append((px, py, base_r))
            if pad_r != base_r:
                candidates.append((px, py, pad_r))

    for px, py, pr in candidates:
        x1, y1 = max(0, px - pr), max(0, py - pr)
        x2, y2 = min(rw, px + pr + 1), min(rh, py + pr + 1)
        if x2 <= x1 or y2 <= y1:
            continue
        if _is_rainbow_circle(roi[y1:y2, x1:x2], px - x1, py - y1, pr):
            return True

    # 兜底：若 Hough 圆候选未命中（含微缩放偏移），检查高饱和高亮连通块
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blob = ((hsv_roi[:, :, 1] > 45) & (hsv_roi[:, :, 2] > 180)).astype(np.uint8) * 255
    num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(blob)
    fallback_r = max(10, int(0.025 * h))
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= max(20, int(0.0005 * h * h)):
            px, py = int(round(centroids[i][0])), int(round(centroids[i][1]))
            x1, y1 = max(0, px - fallback_r), max(0, py - fallback_r)
            x2, y2 = min(rw, px + fallback_r + 1), min(rh, py + fallback_r + 1)
            if x2 > x1 and y2 > y1 and _is_rainbow_circle(roi[y1:y2, x1:x2], px - x1, py - y1, fallback_r):
                return True
    return False


def _has_bottom_white_panel(frame_bgr):
    h, w = frame_bgr.shape[:2]
    panel = frame_bgr[int(h * 0.68):int(h * 0.92), int(w * 0.20):int(w * 0.80):4][::4].copy()
    if panel.size == 0:
        return False
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean()) >= 170.0 and float(hsv[:, :, 1].mean()) <= 65.0


def _has_green_power_pill(frame_bgr):
    h, w = frame_bgr.shape[:2]
    pill = frame_bgr[int(h * 0.54):int(h * 0.63), int(w * 0.42):int(w * 0.58)]
    if pill.size == 0:
        return False
    hsv = cv2.cvtColor(pill, cv2.COLOR_BGR2HSV)
    green = (hsv[:, :, 0] >= 45) & (hsv[:, :, 0] <= 85) & (hsv[:, :, 1] > 50) & (hsv[:, :, 2] > 90)
    return float(green.mean()) >= 0.06


def analyze_catch_frame(frame_bgr, ocr_fn=None, *, enhance=None):
    """分析游戏客户端画面：判断是否处于奇波抓捕结算画面，并提取异色/星彩前缀与三星彩色天赋（闪光）。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return CatchFrame(False)
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 200 or not _has_bottom_white_panel(frame_bgr):
        return CatchFrame(False)

    if ocr_fn is None and _DEFAULT_OCR.unavailable:
        _DEFAULT_OCR.initialize()
        if _DEFAULT_OCR.unavailable:
            return CatchFrame(False)
    enhance = ocr_fn is None if enhance is None else enhance
    ocr = ocr_fn or default_ocr
    bot = frame_bgr[int(h * 0.76):int(h * 0.96), int(w * 0.20):int(w * 0.80)]
    bot_text = ocr(bot)
    if ocr_fn is None and _DEFAULT_OCR.unavailable:
        return CatchFrame(False)
    if any(keyword in bot_text for keyword in NON_CATCH_BOT_KEYWORDS):
        return CatchFrame(False)
    has_bot_text = any(keyword in bot_text for keyword in CATCH_KEYWORDS)
    if not has_bot_text and enhance:
        bot_text = ocr(_enhance_dark_text(bot))
        if any(keyword in bot_text for keyword in NON_CATCH_BOT_KEYWORDS):
            return CatchFrame(False)
        has_bot_text = any(keyword in bot_text for keyword in CATCH_KEYWORDS)
    has_pill = _has_green_power_pill(frame_bgr)
    if not has_bot_text and not has_pill:
        return CatchFrame(False)

    if enhance:
        hdr = frame_bgr[0:int(h * 0.075), 0:int(w * 0.24)]
        hdr_text = ocr(hdr)
        if any(keyword in hdr_text for keyword in NON_CATCH_HEADER_KEYWORDS):
            return CatchFrame(False)
        hdr_text_enh = ocr(_enhance_white_text(hdr))
        if any(keyword in hdr_text_enh for keyword in NON_CATCH_HEADER_KEYWORDS):
            return CatchFrame(False)

    tl = frame_bgr[int(h * 0.06):int(h * 0.16), int(w * 0.01):int(w * 0.36)]
    tl_text = ocr(tl)
    match = PREFIX_PATTERN.search(tl_text)
    if not match and enhance:
        tl_text = ocr(_enhance_white_text(tl))
        match = PREFIX_PATTERN.search(tl_text)
    prefix = match.group(1) if match else ""
    name = f"{prefix}{match.group(2) or ''}" if match else ""
    shiny = detect_rainbow_talent(frame_bgr)

    if not has_bot_text and not (prefix or shiny):
        return CatchFrame(False)

    return CatchFrame(
        is_catch_screen=True,
        is_special=bool(prefix or shiny),
        prefix=prefix,
        name=name,
        shiny=shiny,
    )


class CatchMonitor:
    """抓捕结算界面的防抖与去重状态机：同一结算画面只记 1 次，延迟显露的闪光仅升级当前记录。"""

    def __init__(self, cooldown_seconds=5.0):
        self.cooldown_seconds = cooldown_seconds
        self._active = False
        self._absent_count = 0
        self._recorded_special = False
        self._recorded_shiny = False
        self._recorded_prefix = ""
        self._recorded_name = ""
        self._current_id = None
        self._last_record_mono = -1e9

    def reset(self):
        self._active = False
        self._absent_count = 0
        self._recorded_special = False
        self._recorded_shiny = False
        self._recorded_prefix = ""
        self._recorded_name = ""
        self._current_id = None

    def bind_id(self, catch_id):
        self._current_id = catch_id

    def observe_absent(self):
        if self._active:
            self._absent_count += 1
            if self._absent_count >= 2:
                self.reset()

    def evaluate(self, frame, now):
        if not frame.is_catch_screen:
            self.observe_absent()
            return None

        self._absent_count = 0
        if not self._active:
            self._active = True
            self._recorded_special = False
            self._recorded_shiny = False
            self._recorded_prefix = ""
            self._recorded_name = ""
            self._current_id = None

        if not self._recorded_special:
            if frame.is_special and (now - self._last_record_mono >= self.cooldown_seconds):
                self._recorded_special = True
                self._recorded_shiny = frame.shiny
                self._recorded_prefix = frame.prefix
                self._recorded_name = frame.name
                self._last_record_mono = now
                return ("new", frame)
            return None

        improved = (
            (frame.shiny and not self._recorded_shiny)
            or (frame.prefix and frame.prefix != self._recorded_prefix)
            or (frame.name and not self._recorded_name)
        )
        if improved and self._current_id:
            if frame.shiny:
                self._recorded_shiny = True
            if frame.prefix:
                self._recorded_prefix = frame.prefix
            if frame.name:
                self._recorded_name = frame.name
            return ("upgrade", self._current_id, frame)
        return None
