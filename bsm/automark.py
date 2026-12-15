"""Detect experience rewards and pickup toasts."""
import re
import unicodedata

import cv2
import numpy as np

AUTO_RADIUS = 20
AUTO_GATE_METERS = 30.0
EPISODE_GAP = 1.5
FIX_MAX_AGE = 3
HINT_AFTER = 3
EXP_INTERVAL = .4
# The shortest labeled puzzle toast occupies just two frames at 4 fps.
TOAST_INTERVAL = .4
TOAST_GAP = 4.0
PUZZLE_EXP_BEFORE = 3.0
PUZZLE_EXP_AFTER = 4.0
# 宝箱战利品会在经验弹窗后陆续弹出十几秒，期间的奖励提示不算解谜。
CHEST_LOOT_TAIL = 15.0

PUZZLE = frozenset("奇波解谜 解谜(雷) 解谜(风) 解谜(水)".split())
CHEST = PUZZLE | {"宝箱", "乌咪"}
READING = frozenset("阅读物 精装典籍 信件".split())
ASTRAXIOM = frozenset(("星律",))
CATEGORIES_BY_HINT = {
    "chest": CHEST, "reading": READING | {"乌咪"},
    "astraxiom": ASTRAXIOM, "puzzle_loot": PUZZLE | {"乌咪"},
    None: CHEST,
}
ALL_AUTO_CATEGORIES = frozenset().union(*CATEGORIES_BY_HINT.values())


def exp_popup_region(client_w, client_h):
    base = min(client_h, client_w * 9 / 16)
    width = max(1, round(base * 384 / 1080))
    return (client_w - width) // 2, 0, width, max(1, round(base * 205 / 1080))


def pickup_region(client_w, client_h):
    base = min(client_h, client_w * 9 / 16)
    game_width = round(base * 16 / 9)
    return ((client_w - game_width) // 2, round(base * .26),
            max(1, round(game_width * .33)), max(1, round(base * .56)))


# Sample the dark lower rim and its two shoulders. Multiple center heights cover
# the slide-in animation and vertical offsets in recorded gameplay.
_ANGLES = np.arange(.10, 3.04, .12)
_RADII = np.array([45, 54, 63])[:, None]
_ARC_X = np.rint(192 + _RADII * np.cos(_ANGLES)).astype(int)
_ARC_Y = np.rint(np.arange(12, 99, 3)[:, None, None] + _RADII * np.sin(_ANGLES)).astype(int)
_TEXT_KERNEL = np.ones((7, 7), np.uint8)


def has_exp_badge(crop_bgr):
    if crop_bgr is None or not crop_bgr.size:
        return False
    if crop_bgr.shape[:2] != (205, 384):
        crop_bgr = cv2.resize(crop_bgr, (384, 205), interpolation=cv2.INTER_LINEAR)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    rim = gray[_ARC_Y, _ARC_X].astype(np.int16)
    contrast = np.minimum(rim[:, 0], rim[:, 2]) - rim[:, 1]
    if not np.any(np.count_nonzero(contrast > 4, axis=1) >= 8):
        return False
    text = gray[:, 142:242]
    local_dark = cv2.erode(text, _TEXT_KERNEL)
    bright_strokes = (text > 135) & (text - local_dark > 27)
    return bool(np.any(np.count_nonzero(bright_strokes, axis=1) >= 20))


def pickup_text_band(crop_bgr):
    # Include the vertical shifts in the recorded pickup animations.
    height, width = crop_bgr.shape[:2]
    return crop_bgr[round(height * .30):round(height * .80), :round(width * .54)]


def has_pickup_text(crop_bgr):
    if crop_bgr is None or not crop_bgr.size:
        return False
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    local_dark = cv2.erode(gray, _TEXT_KERNEL)
    strokes = (gray > 150) & (gray - local_dark > 30)
    return bool(np.any(np.count_nonzero(strokes, axis=1) >= max(3, round(gray.shape[1] * .04))))


def read_exp(crop, recognize):
    enlarged = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    exp = parse_exp(recognize(enlarged))
    if exp is not None:
        return exp
    # Re-read the label and fraction without the badge level or surrounding HUD.
    height, width = crop.shape[:2]
    detail = crop[round(height * .40):, round(width * .26):round(width * .74)]
    if detail.size:
        enlarged = cv2.resize(detail, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        return parse_exp(recognize(enlarged))
    return None


def _text(lines):
    return unicodedata.normalize("NFKC", lines if isinstance(lines, str) else " ".join(lines))


def parse_exp(lines):
    text = re.sub(r"\s+", "", _text(lines))
    label = re.search(r"星识|犀识|识等|识[0-9]?[级級]", text)
    for match in re.finditer(r"(?<!\d)(\d{1,7})/(\d{3,6})(?!\d)", text):
        raw, denominator = match.groups()
        total = int(denominator)
        if total < 1000:
            continue
        # OCR sometimes joins the badge level to the fraction.
        if not label and int(raw) <= total * 1.05:
            continue
        for skip in range(min(3, len(raw))):
            if not label and len(raw[skip:]) < 3:
                continue
            current = int(raw[skip:])
            if current <= total * 1.05:
                return current, total
    return None


def classify_toasts(lines):
    text = re.sub(r"\s+", "", _text(lines)).lower()
    if re.search(r"星律[·.]", text) or ("用以平衡" in text and "准则" in text):
        return "astraxiom"
    if re.search(r"快[捷睫撾0]?[阅厠阋0]?读", text) or (
            "获得" in text and re.search(r"(?:[捷睫][阅厠0]?读|阅读)(?!任务)", text)):
        return "reading"
    if re.search(r"[·.][荧烁]|精致的贝壳", text):
        return "puzzle_loot"
    if re.search(r"(?:短刀|耳饰|披|装备|贝壳|尤尼|微粒|星结卡|星识经验)[^x×\d]{0,5}[x×]\d+", text):
        return "chest"
    return None


class AutoMarkMonitor:
    def __init__(self):
        self.last_seen = self.absent_since = self.started = None
        self.hint = None
        self.toast_seen = {}
        self.pending_puzzle = None

    def observe(self, now, visible, fix_time):
        """Return True at the start of an episode with a fresh position."""
        if not visible:
            if self.absent_since is None:
                self.absent_since = now
            return False
        new = (self.last_seen is None or
               (self.absent_since is not None and now - self.absent_since >= EPISODE_GAP))
        self.last_seen = now
        self.absent_since = None
        # A popup already on screen still overlaps the puzzle's window.
        if self.pending_puzzle is not None and now <= self.pending_puzzle[0] + PUZZLE_EXP_AFTER:
            self.pending_puzzle = None
        return new and fix_time is not None and 0 <= now - fix_time <= FIX_MAX_AGE

    def start(self, now):
        self.started, self.hint = now, None

    def observe_toast(self, now, hint, anchor=None):
        """Return an immediate toast kind, or retain evidence for a pending event."""
        if hint in (None, "chest"):
            return None
        previous = self.toast_seen.get(hint)
        self.toast_seen[hint] = now
        if previous is not None and now - previous <= TOAST_GAP:
            return None
        if hint in ("astraxiom", "reading"):
            # 星律/书籍提示常附带贝壳等奖励，不能再算成解谜。
            self.pending_puzzle = None
        if hint == "puzzle_loot":
            if self._named_toast_near(now):
                return None
            if self.last_seen is None or now > self.last_seen + CHEST_LOOT_TAIL:
                self.pending_puzzle = now, anchor
            return None
        if (self.started is not None and now <= self.started + HINT_AFTER
                and self.hint is None):
            self.hint = hint
            return None
        return hint

    def _named_toast_near(self, when):
        return any(seen is not None and when - PUZZLE_EXP_BEFORE <= seen <= when + PUZZLE_EXP_AFTER
                   for seen in (self.toast_seen.get("astraxiom"), self.toast_seen.get("reading")))

    def finish_puzzle(self, now):
        if self.pending_puzzle is not None and now >= self.pending_puzzle[0] + PUZZLE_EXP_AFTER:
            event = self.pending_puzzle
            self.pending_puzzle = None
            if self._named_toast_near(event[0]):
                return None
            return event

    def finish(self, now, *, next_episode=False):
        if self.started is not None and (next_episode or now >= self.started + HINT_AFTER):
            event = "exp", self.started, self.hint
            self.started = None
            return event
        return None
