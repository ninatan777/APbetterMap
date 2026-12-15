"""骑乘状态识别：基于游戏右下角技能栏与按键胶囊特征。"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MountState:
    mounted: bool = False


# 电脑版右下角技能栏（实测 2560x1440，比例按画面高度，x 从画面右边算）：
#   骑乘：Space(.250) / Shift(.171) / E(.075) 三个槽，按键胶囊文字宽约 .037 / .029 / .007；
#   步行：Shift(.342) / Q(.256) / E(.165) / R(.074) 四个槽，Q、E 胶囊只有一个字母，宽约 .010 / .007。
# 所以主要看 .250 和 .171 两个位置的按键文字宽度：宽 = 骑乘（Space / Shift），窄 = 步行（Q / E）。
# 文字只认“白字 + 周围更暗”的像素，浅色背景（花丛、沙地）不会糊成一片；看不清（地图、黑屏、
# 过场、特效遮挡）时返回 None，由调用方保持上一状态。
KEYCAP_ROW = (.955, .982)
KEYCAP_HALF = .024
MOUNT_SPACE = (.250, .030, .048)   # (中心, 骑乘最小宽, 骑乘最大宽)
MOUNT_SHIFT = (.171, .022, .040)
FOOT_Q_MAX, FOOT_E_MAX = .018, .014
FOOT_SHIFT = (.342, .020, .040)    # 步行时最左边的 Shift；低分辨率下单个 E 太小，靠它补充确认
KEYCAP_MIN = .002
KEYCAP_GAP = (.211, .010)          # 两个胶囊之间必须是空的；世界地图标题等整条文字会在这里有字


def _keycap_span(frame_bgr, dx_h, width, height, half=KEYCAP_HALF):
    """按键胶囊里白色文字的横向跨度（按画面高度归一）；看不到返回 0。"""
    top, left = height - frame_bgr.shape[0], width - frame_bgr.shape[1]
    y1, y2 = round(KEYCAP_ROW[0] * height) - top, round(KEYCAP_ROW[1] * height) - top
    cx = width - dx_h * height
    x1 = max(0, round(cx - half * height) - left)
    x2 = max(0, round(cx + half * height) - left)
    strip = frame_bgr[max(0, y1):max(0, y2), x1:x2]
    if strip.shape[0] < 3 or strip.shape[1] < 3:
        return 0.0
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
    r = max(2, round(height * .003))
    darker = cv2.erode(gray, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
    mask = (cv2.subtract(gray, darker) > 70) & (hsv[:, :, 2] > 185) & (hsv[:, :, 1] < 50)
    cols = np.flatnonzero(mask.any(axis=0))
    return (cols[-1] - cols[0] + 1) / height if cols.size >= 2 else 0.0


def mount_crop(width, height):
    return max(0, width - round(.36 * height)), round(.68 * height)


# 文字优先：右侧按键提示列表步行时有「骑乘 / 开启骑乘轮盘 长按」（约 .55–.70 画面高），骑乘时有「退出骑乘」；
# 骑乘时底部技能栏还有 Space。整块一起 OCR 容易被背景干扰，所以分成几条横带逐条读（每条约 8 ms），
# 读到就停；全部读不出再退回下面的几何判断。所有位置按画面高度算、从右边缘量，适配各种分辨率和带鱼屏。
MOUNT_TEXT_LEFT = .45
MOUNT_TEXT_BANDS = ((.53, .64), (.60, .71), (.66, .77), (.93, .995))
MOUNT_THUMB_SIZE = (48, 32)
MOUNT_FRAME_DIFF_MEAN = 2.2
MOUNT_FRAME_DIFF_MAX = 20
_MOUNT_STROKE_KERNEL = np.ones((7, 7), np.uint8)


def has_mount_text_strokes(band_bgr):
    """快速预检文字条带中是否存在高对比度亮字笔画，跳过无文字空带的 OCR。"""
    if band_bgr is None or not band_bgr.size:
        return False
    gray = cv2.cvtColor(band_bgr, cv2.COLOR_BGR2GRAY)
    local_dark = cv2.erode(gray, _MOUNT_STROKE_KERNEL)
    strokes = (gray >= 140) & (cv2.subtract(gray, local_dark) >= 26)
    min_row_pixels = max(3, round(gray.shape[1] * 0.015))
    return bool(np.any(np.count_nonzero(strokes, axis=1) >= min_row_pixels))


def mount_view_thumb(view_bgr):
    """生成右下角骑乘文字区域的轻量灰度缩略图，供连续帧未变化跳过 OCR 使用。"""
    if view_bgr is None or not view_bgr.size:
        return None
    gray = cv2.cvtColor(view_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, MOUNT_THUMB_SIZE, interpolation=cv2.INTER_AREA)


def mount_view_unchanged(previous_thumb, current_thumb):
    if (previous_thumb is None or current_thumb is None
            or previous_thumb.shape != current_thumb.shape):
        return False
    diff = cv2.absdiff(previous_thumb, current_thumb)
    return (float(diff.mean()) <= MOUNT_FRAME_DIFF_MEAN
            and int(diff.max()) <= MOUNT_FRAME_DIFF_MAX)


def mount_text_region(width, height):
    """返回 (x, y, w, h)：相对游戏客户区的右下方文字区域，同时包含 mount_crop 的范围。"""
    x = max(0, width - round(MOUNT_TEXT_LEFT * height))
    y = min(round(MOUNT_TEXT_BANDS[0][0] * height), mount_crop(width, height)[1])
    return x, y, width - x, height - y


def mount_text_scale(height):
    """把文字缩放到接近 1080p–1600p 的字号：低分辨率放大（最多 3 倍），4K 缩小。"""
    if height < 1080:
        return min(3.0, 2160 / height)
    if height > 1600:
        return 1440 / height
    return 1.0


def mount_text_bands(view, height):
    """从 mount_text_region 截到的画面里切出各条文字带（已按分辨率缩放）。"""
    top = view.shape[0] - height  # 区域底边就是画面底边
    scale = mount_text_scale(height)
    for a, b in MOUNT_TEXT_BANDS:
        band = view[max(0, round(a * height) + top):max(0, round(b * height) + top)]
        if band.size == 0:
            continue
        if scale != 1.0:
            band = cv2.resize(band, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
        yield band


def mount_from_text(text):
    """按 OCR 文字判断：退出骑乘 / Space → 骑乘；开启骑乘轮盘 → 步行；都没有 → None。
    低分辨率下「骑」常被认错，所以只要求关键片段。"""
    t = (text or "").replace(" ", "")
    if "退出" in t or "出骑" in t or "space" in t.casefold():
        return MountState(True)
    if "轮盘" in t or "乘轮" in t or "开启" in t or "启骑" in t:
        return MountState(False)
    return None


def detect_flight_keycaps(frame_bgr, height):
    """识别右侧飞行 HUD 的 Space、Ctrl 和四枚单字母键帽。"""
    band = frame_bgr[-round(.30 * height):, -round(.23 * height):]
    low = band.min(axis=2)
    high = band.max(axis=2)
    mask = ((low >= 205) & (high - low <= 35)).astype(np.uint8)
    _, _, boxes, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    caps = sorted((y, x + w, w, h) for x, y, w, h, area in boxes[1:]
                  if .012 <= h / height <= .034 and .013 <= w / height <= .087
                  and area >= .48 * w * h)
    for i in range(len(caps) - 5):
        rows = caps[i:i + 6]
        y, right, space, key_height = rows[0]
        ctrl = rows[1][2]
        if not (1.2 * ctrl <= space <= 1.8 * ctrl and 1.7 * key_height <= ctrl <= 2.8 * key_height):
            continue
        step = rows[1][0] - y
        if (.022 <= step / height <= .052
                and all(abs(row[1] - right) <= .006 * height
                        and abs(row[3] - key_height) <= .006 * height
                        for row in rows[1:])
                and all(abs(row[0] - y - j * step) <= .009 * height
                        for j, row in enumerate(rows[2:], 2))
                and all(.72 <= row[2] / key_height <= 1.34 for row in rows[2:])):
            return True
    return False


def detect_mount_state(frame_bgr, client_size=None):
    """电脑版骑乘识别。frame_bgr 可以是整个客户区，也可以是 mount_crop 裁出的右下角（此时传 client_size）。
    返回 MountState；技能栏看不清时返回 None。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    width, height = client_size or frame_bgr.shape[1::-1]
    if height < 200 or width < 320:
        return None
    if detect_flight_keycaps(frame_bgr, height):
        return MountState(True)
    if _keycap_span(frame_bgr, KEYCAP_GAP[0], width, height, KEYCAP_GAP[1]) > 0:
        return None
    space = _keycap_span(frame_bgr, MOUNT_SPACE[0], width, height)
    shift = _keycap_span(frame_bgr, MOUNT_SHIFT[0], width, height)
    if MOUNT_SPACE[1] <= space <= MOUNT_SPACE[2] and MOUNT_SHIFT[1] <= shift <= MOUNT_SHIFT[2]:
        return MountState(True)
    if KEYCAP_MIN <= space <= FOOT_Q_MAX:
        if KEYCAP_MIN <= shift <= FOOT_E_MAX:
            return MountState(False)
        if FOOT_SHIFT[1] <= _keycap_span(frame_bgr, FOOT_SHIFT[0], width, height) <= FOOT_SHIFT[2]:
            return MountState(False)
    return None



# 手机版界面（如 TapTap 云玩）：右下角大按钮在战斗界面一直存在；走路时它左侧有两个圆形技能按钮，
# 骑乘（地面或飞行）时这两个按钮消失。比例按游戏画面高度，x 从画面右边算
# （实测 2404x1352 画面：大按钮 (1925,988,120)，技能按钮 (1684,892,72)、(1692,1098,68)）。
MOBILE_MAIN_BUTTON = (.3543, .7308, .0888)
MOBILE_SKILL_BUTTONS = ((.5325, .6598, .0533), (.5266, .8121, .0503))
MOBILE_HUD_MIN = 8.0       # 大按钮圆环得分：战斗界面 12~15，菜单/过场 < 3
MOBILE_WALK_MIN = 12.0     # 两个技能按钮得分之和：走路 >= 22，骑乘 < 4
MOBILE_RIDE_MAX = 6.0


def _mobile_circles(width, height, specs):
    return np.array([(width - dx * height, cy * height, r * height) for dx, cy, r in specs], np.float32)


def detect_mobile_mount_state(view_bgr):
    """手机版界面骑乘识别；view_bgr 为游戏画面（已去掉黑边/标题栏）。看不到战斗界面或拿不准时返回 None。"""
    if view_bgr is None or view_bgr.size == 0:
        return None
    height, width = view_bgr.shape[:2]
    if height < 300 or width < 500:
        return None
    from .calibrate import _ridge
    gray = cv2.cvtColor(view_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    main, _ = _ridge(gray, _mobile_circles(width, height, (MOBILE_MAIN_BUTTON,)))
    if float(main[0]) < MOBILE_HUD_MIN:
        return None
    skills, _ = _ridge(gray, _mobile_circles(width, height, MOBILE_SKILL_BUTTONS))
    total = float(skills.sum())
    if total >= MOBILE_WALK_MIN:
        return MountState(False)
    if total < MOBILE_RIDE_MAX:
        return MountState(True)
    return None


class MountMonitor:
    """骑乘状态去抖器：退出骑乘需连续数帧未命中才清零，防止单帧遮挡/特效闪烁误停。"""

    def __init__(self, drop_frames=2):
        self.drop_frames = max(1, int(drop_frames))
        self.state = MountState()
        self._absent = 0

    def reset(self):
        self.state = MountState()
        self._absent = 0

    def update(self, detected):
        if detected.mounted:
            self._absent = 0
            self.state = detected
            return self.state
        if self.state.mounted:
            self._absent += 1
            if self._absent < self.drop_frames:
                return self.state
        self._absent = 0
        self.state = MountState()
        return self.state
