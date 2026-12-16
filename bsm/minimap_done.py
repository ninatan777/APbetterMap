"""通过对比游戏实时小地图与干净参考底图，保守确认已探索的目标点位（无图标，或探索挑战右下角出现绿色对勾）。"""
from dataclasses import dataclass, replace
from functools import lru_cache
import math
from pathlib import Path

import cv2
import numpy as np

from .imageio import imread_any
from .locator import CENTER, FRAME_SIZE, clean_mask, fog_mask, normalized
from .poi import CELL, GAME_ICON_DIR, GAME_ICON_MAX_SIZE, ICONS, enabled

# 严格检测白名单：仅包含 5 大类探索目标。
# 其中宝箱/解谜/乌咪/星律完成后小地图无图标；探索挑战/挑战完成后原图标保留并在右下角附加绿色对勾（亦兼容无图标）。
# 严禁包含宝箱刷新候选、传送设施、首领、观景点、阅读物、奇波蛋、采集物、闪光调查点、自定义标记等。
MINIMAP_AUTO_CATEGORIES = frozenset({
    "宝箱",
    "奇波解谜", "解谜(雷)", "解谜(风)", "解谜(水)",
    "探索挑战", "挑战",
    "乌咪",
    "星律",
})
CHALLENGE_CATEGORIES = frozenset({"探索挑战", "挑战"})
PLAYABLE_MARKER = ":playable:"
PLAYABLE_CHALLENGE_PARENT_CATEGORIES = frozenset({"探索挑战", "挑战", "场景玩法"})
PLAYABLE_PARENT_MAX_MM = 32.0

MINIMAP_GAME_ICONS = {
    "宝箱": "mapnode_firstchest",
    "奇波解谜": "mapnode_playable_02",
    "解谜(雷)": "mapnode_playable_02",
    "解谜(风)": "mapnode_playable_02",
    "解谜(水)": "mapnode_playable_02",
    "探索挑战": "mapnode_playable_01",
    "挑战": "mapnode_playable_01",
    "乌咪": "mapnode_wumi",
    "星律": "mapnode_oculus",
}

MIN_FIX_SCORE = 0.47
STRICT_FIX_SCORE = 0.57
LOW_SCORE_MAX_INLIER_MAE = 6.5
MIN_SCALE = 1.10
MAX_SCALE = 2.60

# 安全观测环：避开中心玩家箭头（r >= 38）与外圈半透明羽化带（r <= 88，保证补丁全落在 r <= 100 实心底图内）。
MIN_SAFE_RADIUS = 38.0
MAX_SAFE_RADIUS = 88.0
SEARCH_RADIUS = 9
CHALLENGE_SEARCH_RADIUS = 13
BOX_HALF = 3
SAFE_CHECK_RADIUS = SEARCH_RADIUS + BOX_HALF
BIAS_OUTER_RADIUS = 16
LOCAL_BIAS_MAX = 18.0
MAX_LOCAL_SHIFT = 3
WORK_HALF = BIAS_OUTER_RADIUS + MAX_LOCAL_SHIFT + 2

# 整帧光度拟合参数
PHOTOMETRIC_PRIOR = 25.0
MIN_TERRAIN_PIXELS = 3600
MIN_INLIER_FRACTION = 0.55
MAX_FRAME_INLIER_MAE = 15.0
MAX_FRAME_MEDIAN_ERR = 18.0
FOV_CONE_MODEL_MAX_ALPHA = 0.35
FOV_CONE_MODEL_MAX_MED_ERR = 8.0

# 多帧确认状态机参数
SAMPLE_INTERVAL = 0.25
CONFIRM_FRAMES = 3
CONFIRM_SPAN = 0.50
PRESENT_COOLDOWN = 1.2
STALE_GAP = 3.5
RETRIGGER_COOLDOWN = 5.0
SCALE_REPROBE_INTERVAL = 8.0

# 游戏图标缩放模板尺寸（对应 310x290 归一化小地图尺度）
TEMPLATE_SIZES = (16, 20, 24, 28)
TEMPLATE_PRESENT_SCORE = 0.68
TEMPLATE_CENTER_SCORE = 0.56
TEMPLATE_SCORE_MARGIN = 0.18
TEMPLATE_CENTER_MARGIN = 0.14
TEMPLATE_ABSENT_CEIL = 0.58

# 探索挑战右下角绿色对勾检测参数
CHALLENGE_ICON_KERNEL_RADIUS = 8
CHALLENGE_CHECK_EXTENT = 18
CHALLENGE_MIN_GREEN_AREA = 7
CHALLENGE_MIN_BADGE_GREEN_AREA = 6
CHALLENGE_MAX_GREEN_AREA = 135
CHALLENGE_MAX_GREEN_SPAN = 16
CHALLENGE_MIN_BODY_PIXELS = 18

_KERNEL_3 = np.ones((3, 3), np.uint8)
_KERNEL_5 = np.ones((5, 5), np.uint8)
_LOCAL_SHIFTS = tuple(
    (dx, dy)
    for dy in range(-MAX_LOCAL_SHIFT, MAX_LOCAL_SHIFT + 1)
    for dx in range(-MAX_LOCAL_SHIFT, MAX_LOCAL_SHIFT + 1)
    if dx * dx + dy * dy <= MAX_LOCAL_SHIFT * MAX_LOCAL_SHIFT + 2
)
_LOCAL_SHIFTS_SET = frozenset(_LOCAL_SHIFTS)
_COARSE_SHIFTS = (
    (0, 0), (-2, 0), (2, 0), (0, -2), (0, 2),
    (-2, -2), (2, -2), (-2, 2), (2, 2),
)

_MINIMAP_Y, _MINIMAP_X = np.ogrid[:FRAME_SIZE[1], :FRAME_SIZE[0]]
_MINIMAP_DX = (_MINIMAP_X - CENTER[0]).astype(np.float32)
_MINIMAP_DY = (_MINIMAP_Y - CENTER[1]).astype(np.float32)
_MINIMAP_R = np.hypot(_MINIMAP_DX, _MINIMAP_DY).astype(np.float32)
_MINIMAP_R_INT = np.clip(np.rint(_MINIMAP_R).astype(np.int32), 0, 180)
_MINIMAP_ANG = (
    np.degrees(np.arctan2(_MINIMAP_DY, _MINIMAP_DX)) % 360.0
).astype(np.float32)
_FOV_ANG_1DEG = (np.floor(_MINIMAP_ANG).astype(np.int32) % 360)
_FOV_BIN_DEG = 5.0
_FOV_N_BINS = 72
_FOV_WINDOWS = (np.arange(_FOV_N_BINS)[:, None] + np.arange(_FOV_N_BINS)) % _FOV_N_BINS
_FOV_ANG_BIN = (np.floor(_MINIMAP_ANG / _FOV_BIN_DEG).astype(np.int32) % _FOV_N_BINS)
_FOV_RING = (_MINIMAP_R >= 26.0) & (_MINIMAP_R <= 78.0)

_BIAS_Y, _BIAS_X = np.ogrid[-BIAS_OUTER_RADIUS:BIAS_OUTER_RADIUS + 1,
                            -BIAS_OUTER_RADIUS:BIAS_OUTER_RADIUS + 1]
_BIAS_R2 = _BIAS_X * _BIAS_X + _BIAS_Y * _BIAS_Y
_BIAS_RING_MASK = (_BIAS_R2 >= (SEARCH_RADIUS + 1) ** 2) & (_BIAS_R2 <= BIAS_OUTER_RADIUS ** 2)


@lru_cache(maxsize=1)
def safe_live_mask():
    """实时小地图允许补丁落入的有效像素区：避开中心箭头（r<26）、外圈半透明羽化带（r>100）及左上/左下 HUD 按钮。"""
    mask = (_MINIMAP_R <= 100.0) & (_MINIMAP_R >= 26.0)
    mask &= ~((_MINIMAP_X < 65) & (_MINIMAP_Y < 116))
    mask &= ~((_MINIMAP_X < 67) & (_MINIMAP_Y > 212))
    return mask


@lru_cache(maxsize=8)
def _disc_mask(half, radius):
    size = 2 * half + 1
    y, x = np.ogrid[:size, :size]
    return (x - half) ** 2 + (y - half) ** 2 <= radius ** 2


_SEARCH_DISC = _disc_mask(SEARCH_RADIUS, SEARCH_RADIUS)
_BOX7_MASK_COUNT = cv2.boxFilter(
    _SEARCH_DISC.astype(np.float32), -1, (7, 7), normalize=False, borderType=cv2.BORDER_CONSTANT
)
_BOX7_INV_COUNT = np.where(
    _SEARCH_DISC & (_BOX7_MASK_COUNT >= 16.0),
    1.0 / np.maximum(_BOX7_MASK_COUNT, 1.0),
    0.0,
).astype(np.float32)


def _masked_box7_means(arr_center):
    """仅在 SEARCH_RADIUS 圆盘内做 7x7 掩码滑窗均值，彻底杜绝 r>=10 邻近图标向内泄漏。"""
    masked = np.where(_SEARCH_DISC, arr_center, 0.0).astype(np.float32)
    sums = cv2.boxFilter(masked, -1, (7, 7), normalize=False, borderType=cv2.BORDER_CONSTANT)
    return sums * _BOX7_INV_COUNT


def _masked_box7_peak(arr_center):
    return float(_masked_box7_means(arr_center).max())


@lru_cache(maxsize=4)
def _disc_kernel(radius):
    mask = _disc_mask(radius, radius).astype(np.float32)
    total = float(mask.sum())
    return mask / max(total, 1.0)


def project_to_minimap(point_x, point_y, fix):
    """按 Matcher.template / Matcher.peaks 的精确几何关系投影到 310x290 归一化小地图。"""
    return (
        CENTER[0] + (point_x - fix.x) / fix.scale,
        CENTER[1] + (point_y - fix.y) / fix.scale,
    )


@dataclass(frozen=True)
class Observation:
    status: str  # "present" | "absent" | "inconclusive"
    reason: str = ""
    u: float = 0.0
    v: float = 0.0
    peak_env: float = 0.0
    mean_raw: float = 0.0
    grad_peak: float = 0.0
    glyph_pixels: int = 0
    template_score: float = 0.0


class RegionTargets:
    """线程安全的单区域只读候选点空间索引。"""

    def __init__(self, points, playable_parents=None):
        self.points = tuple(points)
        self.playable_parents = dict(playable_parents) if playable_parents else {}
        buckets = {}
        for point in self.points:
            key = math.floor(point.x / CELL), math.floor(point.y / CELL)
            buckets.setdefault(key, []).append(point)
        self.grid = {key: tuple(items) for key, items in buckets.items()}

    def around(self, x, y, radius):
        if not self.points:
            return ()
        result = []
        x0, x1 = math.floor((x - radius) / CELL), math.floor((x + radius) / CELL)
        y0, y1 = math.floor((y - radius) / CELL), math.floor((y + radius) / CELL)
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for point in self.grid.get((gx, gy), ()):
                    if abs(point.x - x) <= radius and abs(point.y - y) <= radius:
                        result.append(point)
        return result


def playable_parent_id(point_id):
    """若点位 ID 形如 `<parent>:playable:<...>`，返回父级玩法/挑战 ID，否则返回 None。"""
    if isinstance(point_id, str) and PLAYABLE_MARKER in point_id:
        return point_id.split(PLAYABLE_MARKER, 1)[0]
    return None


def is_eligible_point(point, filters, done=(), hidden=(), auto_undone=(),
                      categories=MINIMAP_AUTO_CATEGORIES):
    """判断点位是否属于目标分类、当前图层已开启且未完成/未隐藏/未撤销。"""
    return (
        point.category in categories
        and enabled(point.category, filters)
        and point.id not in done
        and point.id not in hidden
        and point.id not in auto_undone
    )


def build_target_snapshot(pois, filters, done_by_region, auto_undone_by_region=None,
                          hidden_by_region=None, *, auto_enabled=True,
                          categories=MINIMAP_AUTO_CATEGORIES):
    """为主线程构造发往 LiveWorker 的不可变只读候选点快照。"""
    if not auto_enabled or not pois:
        return {}
    filters_copy = dict(filters or {})
    undone_map = auto_undone_by_region or {}
    hidden_map = hidden_by_region or {}
    snapshot = {}
    for region, index in pois.items():
        if index is None:
            continue
        done = done_by_region.get(region, ())
        undone = undone_map.get(region, ())
        hidden = hidden_map.get(region, ())
        eligible = [
            point for point in index.points
            if is_eligible_point(point, filters_copy, done, hidden, undone, categories)
        ]
        if eligible:
            # 为 `<parent>:playable:<...>` 玩法/挑战奖励宝箱记录父级挑战/场景玩法原点（即便父级隐藏或已完成），
            # 以便在小地图上直接核验父级探索挑战图标是否已出现绿色对勾。
            by_id = None
            playable_parents = {}
            for point in eligible:
                if point.category in CHALLENGE_CATEGORIES:
                    continue
                parent_id = playable_parent_id(point.id)
                if parent_id is None:
                    continue
                if by_id is None:
                    by_id = {p.id: p for p in index.points}
                parent = by_id.get(parent_id)
                if parent is not None and parent.category in PLAYABLE_CHALLENGE_PARENT_CATEGORIES:
                    playable_parents[point.id] = (parent.x, parent.y)
            snapshot[region] = RegionTargets(eligible, playable_parents=playable_parents)
    return snapshot


def has_target_within_meters(targets_by_region, fix, meters_per_pixel, max_meters=30.0):
    """快速判断给定位置 max_meters 米内是否存在未完成的目标点位；targets_by_region 为 None 时不门控。"""
    if targets_by_region is None:
        return True
    if fix is None:
        return False
    scale = meters_per_pixel.get(fix.region)
    region_targets = targets_by_region.get(fix.region)
    if not scale or region_targets is None:
        return False
    radius_px = max_meters / scale
    for point in region_targets.around(fix.x, fix.y, radius_px):
        if math.hypot(point.x - fix.x, point.y - fix.y) <= radius_px:
            return True
    return False


def warp_reference_minimap(map_data, fix):
    """从内存中已加载的 MapData (factor=2) 仿射提取当前小地图对应的干净底图与覆盖遮罩。"""
    if map_data is None or fix is None or not (MIN_SCALE <= fix.scale <= MAX_SCALE):
        return None, None
    levels = getattr(map_data, "levels", None)
    if isinstance(levels, dict) and 2 in levels:
        bgr, cov, ox, oy = levels[2]
    else:
        display = getattr(map_data, "display", None)
        if not isinstance(display, dict) or 2 not in display:
            return None, None
        bgr = display[2]
        cov = np.full(bgr.shape[:2], 255, dtype=np.uint8)
        ox = oy = 0
    if bgr is None or not bgr.size:
        return None, None

    ratio = fix.scale / 2.0
    src_x0 = fix.x / 2.0 - ox - CENTER[0] * ratio
    src_y0 = fix.y / 2.0 - oy - CENTER[1] * ratio
    x1 = max(0, math.floor(src_x0) - 3)
    y1 = max(0, math.floor(src_y0) - 3)
    x2 = min(bgr.shape[1], math.ceil(src_x0 + FRAME_SIZE[0] * ratio) + 4)
    y2 = min(bgr.shape[0], math.ceil(src_y0 + FRAME_SIZE[1] * ratio) + 4)
    if x2 <= x1 or y2 <= y1:
        return None, None

    sub_bgr = bgr[y1:y2, x1:x2]
    sub_cov = cov[y1:y2, x1:x2]
    if ratio > 1.05:
        sub_bgr = cv2.GaussianBlur(sub_bgr, (0, 0), max(0.35, 0.45 * ratio))

    matrix = np.float32([
        [ratio, 0.0, src_x0 - x1],
        [0.0, ratio, src_y0 - y1],
    ])
    ref_bgr = cv2.warpAffine(
        sub_bgr, matrix, FRAME_SIZE,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    ref_cov = cv2.warpAffine(
        sub_cov, matrix, FRAME_SIZE,
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return ref_bgr, ref_cov


def _fit_channels(ref_pixels, live_pixels):
    ref_mean = ref_pixels.mean(axis=0)
    live_mean = live_pixels.mean(axis=0)
    dr = ref_pixels - ref_mean
    dl = live_pixels - live_mean
    var = (dr * dr).mean(axis=0)
    cov = (dr * dl).mean(axis=0)
    scales = (cov + PHOTOMETRIC_PRIOR) / (var + PHOTOMETRIC_PRIOR)
    offsets = live_mean - scales * ref_mean
    return scales, offsets


def _max3(arr):
    """三通道数组沿最后一维取最大值，使用连续二元 SIMD 代替慢速通用 axis=2 归约。"""
    return np.maximum(np.maximum(arr[:, :, 0], arr[:, :, 1]), arr[:, :, 2])


def _max3_1d(arr):
    return np.maximum(np.maximum(arr[:, 0], arr[:, 1]), arr[:, 2])


def fit_photometric_model(live_smooth, ref_smooth, terrain_mask):
    """鲁棒拟合逐通道线性亮度/对比度映射 live ≈ a * ref + b（网格抽样 + O(N) partition）。"""
    mask_sub4 = terrain_mask[::4, ::4]
    count4 = int(np.count_nonzero(mask_sub4))
    if count4 >= MIN_TERRAIN_PIXELS // 16:
        ref_pixels = ref_smooth[::4, ::4][mask_sub4].astype(np.float32, copy=False)
        live_pixels = live_smooth[::4, ::4][mask_sub4].astype(np.float32, copy=False)
        min_inliers = 125
    else:
        mask_sub2 = terrain_mask[::2, ::2]
        if int(np.count_nonzero(mask_sub2)) >= MIN_TERRAIN_PIXELS // 4:
            ref_pixels = ref_smooth[::2, ::2][mask_sub2].astype(np.float32, copy=False)
            live_pixels = live_smooth[::2, ::2][mask_sub2].astype(np.float32, copy=False)
            min_inliers = 500
        else:
            if int(np.count_nonzero(terrain_mask)) < MIN_TERRAIN_PIXELS:
                return None
            ref_pixels = ref_smooth[terrain_mask].astype(np.float32, copy=False)
            live_pixels = live_smooth[terrain_mask].astype(np.float32, copy=False)
            min_inliers = 2000

    n_samples = len(ref_pixels)
    scales, offsets = _fit_channels(ref_pixels, live_pixels)
    residual = _max3_1d(np.abs(live_pixels - (ref_pixels * scales + offsets)))
    k80 = min(n_samples - 1, int(0.80 * n_samples))
    cutoff = max(18.0, float(np.partition(residual, k80)[k80]))
    inliers = residual <= cutoff
    if int(np.count_nonzero(inliers)) < max(min_inliers, int(MIN_INLIER_FRACTION * n_samples)):
        return None

    scales, offsets = _fit_channels(ref_pixels[inliers], live_pixels[inliers])
    if np.any((scales < 0.42) | (scales > 1.90)) or np.any(np.abs(offsets) > 115.0):
        return None

    pred_all = ref_pixels * scales + offsets
    abs_diff = np.abs(live_pixels - pred_all)
    max_per_px = _max3_1d(abs_diff)
    k50 = n_samples // 2
    median_err = float(np.partition(max_per_px, k50)[k50])
    inlier_mae = float(np.mean(abs_diff[inliers]))
    if inlier_mae > MAX_FRAME_INLIER_MAE or median_err > MAX_FRAME_MEDIAN_ERR:
        return None
    return scales.reshape(1, 1, 3).astype(np.float32), offsets.reshape(1, 1, 3).astype(np.float32), inlier_mae


class GameIconTemplates:
    """懒加载本地游戏小地图节点图标（若存在），提供带 alpha 遮罩的多尺度模板匹配增强。"""

    def __init__(self, icon_dir=None):
        self.icon_dir = Path(icon_dir) if icon_dir is not None else ICONS / GAME_ICON_DIR
        self._cache = {}

    def clear(self):
        self._cache.clear()

    def templates_for(self, category):
        icon_name = MINIMAP_GAME_ICONS.get(category)
        if not icon_name:
            return ()
        cached = self._cache.get(icon_name)
        if cached is not None:
            return cached
        loaded = self._load_icon(self.icon_dir / f"{icon_name}.png")
        self._cache[icon_name] = loaded
        return loaded

    @staticmethod
    def _load_icon(path):
        if not path.is_file():
            return ()
        raw = imread_any(path, cv2.IMREAD_UNCHANGED)
        if (raw is None or raw.dtype != np.uint8 or raw.ndim != 3
                or raw.shape[2] not in (3, 4) or max(raw.shape[:2]) > GAME_ICON_MAX_SIZE):
            return ()
        if raw.shape[2] == 4:
            alpha = raw[:, :, 3]
            ys, xs = np.where(alpha > 24)
            if not len(xs):
                return ()
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            bgr = raw[y0:y1, x0:x1, :3]
            alpha = alpha[y0:y1, x0:x1]
        else:
            bgr = raw
            alpha = np.full(raw.shape[:2], 255, dtype=np.uint8)
        if min(bgr.shape[:2]) < 6:
            return ()

        variants = []
        longest = max(bgr.shape[:2])
        for target in TEMPLATE_SIZES:
            scale = target / longest
            tw = max(1, round(bgr.shape[1] * scale))
            th = max(1, round(bgr.shape[0] * scale))
            if min(tw, th) < 10:
                continue
            interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
            tpl_bgr = cv2.resize(bgr, (tw, th), interpolation=interp)
            tpl_alpha = cv2.resize(alpha, (tw, th), interpolation=interp)
            tpl_mask = (tpl_alpha >= 96).astype(np.uint8)
            if np.count_nonzero(tpl_mask) < 36:
                continue
            active = tpl_bgr[tpl_mask > 0].astype(np.float32)
            if float(active.std()) < 3.5:
                continue
            variants.append((tpl_bgr, tpl_mask))
        return tuple(variants)

    def match_with_center(self, category, live_bgr, pred_bgr, iu, iv, search_radius=SEARCH_RADIUS):
        templates = self.templates_for(category)
        if not templates:
            return False, 0.0, None
        height, width = live_bgr.shape[:2]
        best_score = 0.0
        best_center = None
        best_center_score = 0.0
        for tpl_bgr, tpl_mask in templates:
            th, tw = tpl_bgr.shape[:2]
            rx = search_radius + tw // 2
            ry = search_radius + th // 2
            x0, x1 = max(0, iu - rx), min(width, iu + rx + 1)
            y0, y1 = max(0, iv - ry), min(height, iv + ry + 1)
            if x1 - x0 < tw or y1 - y0 < th:
                continue
            live_roi = live_bgr[y0:y1, x0:x1]
            live_scores = cv2.matchTemplate(live_roi, tpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
            valid = np.isfinite(live_scores) & (live_scores <= 1.001)
            if not np.any(valid):
                continue
            cleaned = np.where(valid, live_scores, -1.0)
            _, peak, _, (px, py) = cv2.minMaxLoc(cleaned)
            # Low scores still veto clean_smooth_hue, but cannot yield a center or hit.
            best_score = max(best_score, float(peak))
            if peak < min(TEMPLATE_CENTER_SCORE, TEMPLATE_PRESENT_SCORE):
                continue
            pred_roi = pred_bgr[y0:y1, x0:x1]
            pred_scores = cv2.matchTemplate(pred_roi, tpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
            ref_val = float(pred_scores[py, px])
            if not math.isfinite(ref_val) or ref_val > 1.001:
                ref_val = 0.0
            gain = peak - max(0.0, ref_val)
            live_crop = live_roi[py:py + th, px:px + tw].astype(np.float32)
            pred_crop = pred_roi[py:py + th, px:px + tw].astype(np.float32)
            color_diff = float(np.max(np.abs(live_crop - pred_crop), axis=2)[tpl_mask > 0].mean())
            if color_diff >= 10.0 and peak >= TEMPLATE_CENTER_SCORE and gain >= TEMPLATE_CENTER_MARGIN:
                if peak > best_center_score:
                    best_center_score = float(peak)
                    best_center = (x0 + px + tw * 0.5, y0 + py + th * 0.5)
            if peak >= TEMPLATE_PRESENT_SCORE and gain >= TEMPLATE_SCORE_MARGIN and color_diff >= 10.0:
                return True, float(peak), (x0 + px + tw * 0.5, y0 + py + th * 0.5)
        return False, best_score, best_center

    def match(self, category, live_bgr, pred_bgr, iu, iv, search_radius=SEARCH_RADIUS):
        hit, score, _ = self.match_with_center(category, live_bgr, pred_bgr, iu, iv, search_radius)
        return hit, score


def _color_gradient(bgr_float):
    """计算三通道各自 Sobel 梯度幅值的逐像素最大值，捕获等亮度异色及暗色图标轮廓。"""
    gx = cv2.Sobel(bgr_float, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(bgr_float, cv2.CV_32F, 0, 1)
    return _max3(cv2.magnitude(gx, gy))


def _glyph_highlight_mask(bgr_float, *, relaxed=False):
    b = bgr_float[:, :, 0]
    g = bgr_float[:, :, 1]
    r = bgr_float[:, :, 2]
    low = np.minimum(np.minimum(b, g), r)
    high = np.maximum(np.maximum(b, g), r)
    spread = high - low
    green_dom = (g >= r) & (g >= b)
    if relaxed:
        white = low > 188.0
        gold = (r > 188.0) & (g > 128.0) & (b < 156.0)
        vivid = (
            (high >= 128.0) & (spread >= 78.0) & (spread >= 0.48 * high)
            & ((~green_dom) | (g >= 180.0))
        )
    else:
        white = low > 205.0
        gold = (r > 205.0) & (g > 145.0) & (b < 140.0)
        vivid = (
            (high >= 145.0) & (spread >= 95.0) & (spread >= 0.55 * high)
            & ((~green_dom) | (g >= 195.0))
        )
    return (white | gold | vivid).astype(np.uint8)


@dataclass
class PreparedMinimapFrame:
    live_raw: np.ndarray
    live_smooth: np.ndarray
    pred_raw: np.ndarray
    pred_smooth: np.ndarray
    valid_live: np.ndarray
    ref_covered: np.ndarray
    inlier_mae: float
    fov_cone: np.ndarray | None = None


def _detect_fov_cone_mask(live_blur_u8, pred_blur_u8, terrain_mask):
    """按 5° 角向亮度残差剖面检测游戏小地图上的半透明白色视角扇形（~90°），避免污染光度拟合或误触 present 冷却。"""
    ring_s = (_FOV_RING & terrain_mask)[::2, ::2]
    if int(np.count_nonzero(ring_s)) < 500:
        return None
    bins_s = _FOV_ANG_BIN[::2, ::2][ring_s]
    l_s = live_blur_u8[::2, ::2][ring_s].astype(np.float32)
    p_s = pred_blur_u8[::2, ::2][ring_s].astype(np.float32)
    diff_lum = np.clip((l_s - p_s).mean(axis=1), -25.0, 45.0)
    counts = np.bincount(bins_s, minlength=_FOV_N_BINS)
    sums = np.bincount(bins_s, weights=diff_lum, minlength=_FOV_N_BINS)
    valid = counts >= 4
    if int(np.count_nonzero(valid)) < 36:
        return None
    bin_vals = np.where(valid, sums / np.maximum(counts, 1), np.nan)

    win = 18  # 18 * 5° = 90°
    # All circular windows at once. At least 36 bins are valid, so even
    # sectors across the 0° seam leave at least 18 background samples.
    windows = bin_vals[_FOV_WINDOWS]
    sector, rest = windows[:, :win], windows[:, win:]
    bg = np.nanmedian(rest, axis=1)
    support = np.count_nonzero(sector >= bg[:, None] + 5.5, axis=1)
    enough = (support >= 12) & (np.isfinite(rest).sum(axis=1) >= 20)
    if not enough.any():
        return None
    means = np.nansum(sector, axis=1) / np.maximum(1, np.isfinite(sector).sum(axis=1))
    excess = np.where(enough, means - bg, -np.inf)
    best_start = int(np.argmax(excess))
    if excess[best_start] < 7.5:
        return None
    thresh = bg[best_start] + 5.5
    seed = (best_start + int(np.nanargmax(sector[best_start]))) % _FOV_N_BINS

    def walk(direction):
        cur = seed
        last_hit = seed
        nan_gap = 0
        for _ in range(18):
            nxt = (cur + direction) % _FOV_N_BINS
            val = bin_vals[nxt]
            if not np.isfinite(val):
                nan_gap += 1
                if nan_gap > 1:
                    break
                cur = nxt
            elif val >= thresh:
                nan_gap = 0
                cur = nxt
                last_hit = nxt
            else:
                break
        return last_hit

    lo = walk(-1)
    hi = walk(1)
    start_deg = (lo * _FOV_BIN_DEG - 3.0) % 360.0
    end_deg = ((hi + 1) * _FOV_BIN_DEG + 3.0) % 360.0
    if start_deg < end_deg:
        in_ang = (_MINIMAP_ANG >= start_deg) & (_MINIMAP_ANG <= end_deg)
    else:
        in_ang = (_MINIMAP_ANG >= start_deg) | (_MINIMAP_ANG <= end_deg)
    return in_ang & (_MINIMAP_R <= 104.0)


def _fit_fov_cone_alpha(live_blur_u8, pred_blur_u8, terrain_mask, fov_cone):
    """拟合游戏半透明白色视角扇形的全局可分离 alpha 场 alpha(r, theta) = alpha_r(r) * w_edge(x, y)。

    仅使用 2 条射线边界与 1 条单调递减径向中值曲线（约 10 个全局自由度），绝不会吸收局部图标；
    若扇形过强（alpha > FOV_CONE_MODEL_MAX_ALPHA）或拟合残差超标则返回 None，回退为保守 fov_cone 遮挡。
    """
    cone_m = terrain_mask & fov_cone & (_MINIMAP_R >= 28.0) & (_MINIMAP_R <= 75.0)
    if int(np.count_nonzero(cone_m)) < 300:
        return None
    roi_m = terrain_mask & (_MINIMAP_R >= 26.0) & (_MINIMAP_R <= 104.0)
    indices = np.flatnonzero(roi_m)
    l_f = live_blur_u8.reshape(-1, 3)[indices].astype(np.float32)
    p_f = pred_blur_u8.reshape(-1, 3)[indices].astype(np.float32)
    b, g, r = ((l_f - p_f) / np.maximum(36.0, 255.0 - p_f)).T
    a_vals = np.clip((b + g + r) / 3.0, -0.15, 0.55)

    present_deg = np.bincount(_FOV_ANG_1DEG[cone_m], minlength=360) > 0
    if present_deg.all() or not present_deg.any():
        return None
    idx_true = np.flatnonzero(present_deg)
    diffs = np.diff(np.r_[idx_true, idx_true[0] + 360])
    gap_i = int(np.argmax(diffs))
    rough_lo = float(idx_true[(gap_i + 1) % len(idx_true)])
    rough_hi = float(idx_true[gap_i])
    rough_span = (rough_hi - rough_lo) % 360.0
    if not (35.0 <= rough_span <= 160.0):
        return None

    # 内缩 12° 取扇形核心区，按 4px 径向分箱中值拟合单调递减 alpha_r(r)
    roi_r = _MINIMAP_R.ravel()[indices]
    roi_ang = _MINIMAP_ANG.ravel()[indices]
    core_lo = (rough_lo + 12.0) % 360.0
    core_hi = (rough_hi - 12.0) % 360.0
    in_core = (
        (roi_ang >= core_lo) & (roi_ang <= core_hi)
        if core_lo < core_hi
        else (roi_ang >= core_lo) | (roi_ang <= core_hi)
    )
    cr = roi_r[in_core]
    ca = a_vals[in_core]
    r_bin = ((cr - 26.0) * 0.25).astype(np.int32)
    r_centers, r_meds = [], []
    for b in range(19):
        vals = ca[r_bin == b]
        if len(vals) >= 15:
            r_centers.append(26.0 + b * 4.0 + 2.0)
            r_meds.append(max(0.0, float(np.median(vals))))
    if len(r_centers) < 5:
        return None
    r_meds_arr = np.maximum.accumulate(np.array(r_meds, dtype=np.float32)[::-1])[::-1]
    alpha_r = np.interp(
        np.arange(181, dtype=np.float32), r_centers, r_meds_arr,
        left=float(r_meds_arr[0]), right=0.0,
    ).astype(np.float32)
    alpha_r[105:] = 0.0
    alpha_peak = float(alpha_r[32:45].max())
    if not (0.04 <= alpha_peak <= FOV_CONE_MODEL_MAX_ALPHA):
        return None

    # 仅在粗边界两侧 [-12°, +24°] 窗口内做 1° 分箱中值精定位 50% 过渡射线角度
    in_band = (roi_r >= 30.0) & (roi_r <= 70.0)
    band_indices = indices[in_band]
    b_ang = _FOV_ANG_1DEG.ravel()[band_indices]
    b_r = _MINIMAP_R_INT.ravel()[band_indices]
    b_norm = a_vals[in_band] / np.maximum(0.04, alpha_r[b_r])

    def refine_edge(approx_deg, inward_sign):
        degs = [int(round(approx_deg + k * inward_sign)) % 360 for k in range(-12, 24)]
        deg_set = np.zeros(360, dtype=bool)
        deg_set[degs] = True
        near = deg_set[b_ang]
        na = b_ang[near]
        nv = b_norm[near]
        previous = None
        for k, d in zip(range(-12, 24), degs):
            sel = nv[na == d]
            if len(sel) < 4:
                continue
            value = float(np.median(sel))
            if previous is not None:
                k0, v0 = previous
                if v0 < 0.5 <= value and k - k0 <= 5:
                    frac = (0.5 - v0) / max(1e-3, value - v0)
                    return (approx_deg + (k0 + frac * (k - k0)) * inward_sign) % 360.0
            previous = k, value
        return approx_deg

    edge_lo = refine_edge(rough_lo, +1)
    edge_hi = refine_edge(rough_hi, -1)
    span = (edge_hi - edge_lo) % 360.0
    if not (50.0 <= span <= 130.0):
        return None

    t_lo = math.radians(edge_lo)
    t_hi = math.radians(edge_hi)
    d_lo = -math.sin(t_lo) * _MINIMAP_DX + math.cos(t_lo) * _MINIMAP_DY
    d_hi = math.sin(t_hi) * _MINIMAP_DX - math.cos(t_hi) * _MINIMAP_DY
    w_edge = np.clip(np.minimum(d_lo, d_hi) / 3.0 + 0.5, 0.0, 1.0).astype(np.float32)
    alpha_2d = np.clip(alpha_r[_MINIMAP_R_INT] * w_edge, 0.0, FOV_CONE_MODEL_MAX_ALPHA)

    core = cone_m.ravel()[indices]
    ac = alpha_2d[cone_m, None]
    residual = l_f[core] - (p_f[core] * (1.0 - ac) + 255.0 * ac)
    post_med = float(np.median(_max3_1d(np.abs(residual))))
    if post_med > FOV_CONE_MODEL_MAX_MED_ERR:
        return None
    return alpha_2d


def _blend_white_alpha(image_u8, alpha_2d):
    # Compute only inside the fitted cone's bounds.
    x, y, w, h = cv2.boundingRect((alpha_2d > 0).view(np.uint8))
    out = image_u8.copy()
    roi = out[y:y+h, x:x+w]
    a = alpha_2d[y:y+h, x:x+w, None]
    roi[:] = np.rint(roi * (1.0 - a) + 255.0 * a)
    return out


def _photometric_lut(scales, offsets):
    ramp = np.arange(256, dtype=np.float32)[:, None]
    return np.clip(
        np.rint(ramp * scales.reshape(1, 3) + offsets.reshape(1, 3)), 0.0, 255.0
    ).astype(np.uint8).reshape(1, 256, 3)


def _refine_scale_for_frame(live_raw, fix, map_data, *, clean=None, fog=None):
    """在 fix.scale 邻域内按光度内点 MAE 极小值做粗到精比例校准，修正宽搜索 0.06 步长或骑乘缩放偏差。"""
    if live_raw is None or fix is None or map_data is None:
        return fix.scale
    if fog is None or fog.shape != FRAME_SIZE[::-1]:
        fog = fog_mask(live_raw)
    if clean is not None and clean.shape == FRAME_SIZE[::-1]:
        clean_terrain = clean > 0
    else:
        clean_terrain = clean_mask(live_raw, fog) > 0
    safe_mask = safe_live_mask()
    live_blur_u8 = cv2.GaussianBlur(live_raw, (3, 3), 0.8)

    def eval_scale(cand_scale):
        if not (MIN_SCALE <= cand_scale <= MAX_SCALE):
            return None
        cfix = replace(fix, scale=cand_scale)
        ref_raw, ref_cov = warp_reference_minimap(map_data, cfix)
        if ref_raw is None or ref_cov is None:
            return None
        terrain_mask = clean_terrain & (ref_cov == 255) & safe_mask
        ref_blur_u8 = cv2.GaussianBlur(ref_raw, (3, 3), 0.8)
        model = fit_photometric_model(live_blur_u8, ref_blur_u8, terrain_mask)
        return model[2] if model is not None else None

    base_mae = eval_scale(fix.scale)
    if base_mae is not None and base_mae < 0.30:
        return fix.scale  # No nonnegative MAE can meet the improvement threshold.
    best_scale = fix.scale
    best_mae = base_mae if base_mae is not None else math.inf

    for ds in (-0.30, -0.24, -0.18, -0.12, -0.06, 0.06, 0.12, 0.18, 0.24):
        cand = round(fix.scale + ds, 3)
        mae = eval_scale(cand)
        if mae is not None and mae < best_mae:
            best_mae, best_scale = mae, cand

    center_s = best_scale
    for ds in (-0.03, -0.015, 0.015, 0.03):
        cand = round(center_s + ds, 3)
        mae = eval_scale(cand)
        if mae is not None and mae < best_mae:
            best_mae, best_scale = mae, cand

    if base_mae is None:
        return best_scale if math.isfinite(best_mae) else fix.scale
    if best_mae <= base_mae - 0.30:
        return best_scale
    return fix.scale


def prepare_minimap_frame(frame, fix, map_data, *, clean=None, fog=None, norm_frame=None):
    """为单帧准备干净参考底图与光度校准模型；可复用 Tracker 已计算的 norm_frame / fog / clean。"""
    if frame is None or fix is None or fix.score < MIN_FIX_SCORE:
        return None
    live_raw = (norm_frame if norm_frame is not None and norm_frame.shape == (*FRAME_SIZE[::-1], 3)
                else normalized(frame))
    ref_raw, ref_cov = warp_reference_minimap(map_data, fix)
    if ref_raw is None or ref_cov is None:
        return None

    if fog is None or fog.shape != FRAME_SIZE[::-1]:
        fog = fog_mask(live_raw)
    if clean is not None and clean.shape == FRAME_SIZE[::-1]:
        clean_terrain = clean > 0
    else:
        clean_terrain = clean_mask(live_raw, fog) > 0
    ref_covered = ref_cov == 255
    safe_mask = safe_live_mask()
    terrain_mask = clean_terrain & ref_covered & safe_mask

    # 使用 uint8 AVX2 高斯模糊 + cv2.LUT 查表完成整帧光度映射，避免整帧 float32 临时大数组分配
    live_blur_u8 = cv2.GaussianBlur(live_raw, (3, 3), 0.8)
    ref_blur_u8 = cv2.GaussianBlur(ref_raw, (3, 3), 0.8)
    model = fit_photometric_model(live_blur_u8, ref_blur_u8, terrain_mask)
    if model is None:
        return None

    scales, offsets, inlier_mae = model
    lut = _photometric_lut(scales, offsets)
    pred_blur_u8 = cv2.LUT(ref_blur_u8, lut)

    # 检测半透明白色视角扇形；若存在则剔除扇形像素后重拟合，消除全图 +4..+5 亮度偏置
    fov_cone = _detect_fov_cone_mask(live_blur_u8, pred_blur_u8, terrain_mask)
    if fov_cone is not None:
        refit = fit_photometric_model(live_blur_u8, ref_blur_u8, terrain_mask & (~fov_cone))
        if refit is not None:
            scales, offsets, inlier_mae = refit
            lut = _photometric_lut(scales, offsets)
            pred_blur_u8 = cv2.LUT(ref_blur_u8, lut)

    # 低匹配分数帧（如草地/海岸等低纹理区 0.47 <= score < 0.57）要求更严格的整帧光度内点误差，防错位误消
    if fix.score < STRICT_FIX_SCORE and inlier_mae > LOW_SCORE_MAX_INLIER_MAE:
        return None

    pred_raw = cv2.LUT(ref_raw, lut)
    # 若视角扇形符合游戏常规半透明白色渐变模型且拟合精确，则前向叠入参考底图，直接支持扇形内及边界处识别
    if fov_cone is not None:
        cone_alpha = _fit_fov_cone_alpha(live_blur_u8, pred_blur_u8, terrain_mask, fov_cone)
        if cone_alpha is not None:
            pred_blur_u8 = _blend_white_alpha(pred_blur_u8, cone_alpha)
            pred_raw = _blend_white_alpha(pred_raw, cone_alpha)
            fov_cone = None

    valid_live = safe_mask & (fog == 0)
    return PreparedMinimapFrame(
        live_raw=live_raw,
        live_smooth=live_blur_u8,
        pred_raw=pred_raw,
        pred_smooth=pred_blur_u8,
        valid_live=valid_live,
        ref_covered=ref_covered,
        inlier_mae=inlier_mae,
        fov_cone=fov_cone,
    )


def _locate_challenge_icon_center(prepared: PreparedMinimapFrame, iu, iv, best_shift, tpl_center):
    """定位搜索邻域内挑战原图标主体的实际中心 (cx, cy)，抑制右下角绿勾对质心的牵引。"""
    if tpl_center is not None:
        tcx, tcy = tpl_center
        if math.hypot(tcx - iu, tcy - iv) <= CHALLENGE_SEARCH_RADIUS + 2.0:
            return float(tcx), float(tcy)

    height, width = prepared.live_raw.shape[:2]
    loc_half = CHALLENGE_SEARCH_RADIUS + CHALLENGE_ICON_KERNEL_RADIUS + 2
    guard = MAX_LOCAL_SHIFT + 1
    x0 = max(guard, iu - loc_half)
    x1 = min(width - guard, iu + loc_half + 1)
    y0 = max(guard, iv - loc_half)
    y1 = min(height - guard, iv + loc_half + 1)
    if x1 - x0 < 15 or y1 - y0 < 15:
        return None

    bdx, bdy = best_shift
    live_p = prepared.live_smooth[y0 - 1:y1 + 1, x0 - 1:x1 + 1].astype(np.float32)
    pred_p = prepared.pred_smooth[y0 - 1 + bdy:y1 + 1 + bdy, x0 - 1 + bdx:x1 + 1 + bdx].astype(np.float32)
    valid_p = prepared.valid_live[y0:y1, x0:x1]

    p_min = cv2.erode(pred_p, _KERNEL_3)[1:-1, 1:-1]
    p_max = cv2.dilate(pred_p, _KERNEL_3)[1:-1, 1:-1]
    live_c = live_p[1:-1, 1:-1]
    env_d = _max3(np.maximum(0.0, np.maximum(live_c - p_max, p_min - live_c)))

    grad_l = _color_gradient(live_p)[1:-1, 1:-1]
    grad_r = cv2.dilate(_color_gradient(pred_p), _KERNEL_3)[1:-1, 1:-1] * 1.18 + 14.0
    grad_ex = np.maximum(0.0, grad_l - grad_r)
    fg = (env_d + 0.28 * grad_ex) * valid_p

    live_gdom = live_c[:, :, 1] - np.maximum(live_c[:, :, 2], live_c[:, :, 0])
    ref_gdom_p = (pred_p[:, :, 1] - np.maximum(pred_p[:, :, 2], pred_p[:, :, 0])).astype(np.float32)
    ref_gdom_max = cv2.dilate(ref_gdom_p, _KERNEL_3)[1:-1, 1:-1]
    dg_dom = live_gdom - np.maximum(0.0, ref_gdom_max)

    body_w = np.clip(fg - 11.0, 0.0, 42.0).astype(np.float32)
    likely_green_mark = (live_gdom >= 22.0) & (dg_dom >= 10.0)
    body_w = np.where(likely_green_mark, body_w * 0.15, body_w)

    kernel = _disc_kernel(CHALLENGE_ICON_KERNEL_RADIUS)
    response = cv2.filter2D(body_w, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    in_search = (xx - iu) ** 2 + (yy - iv) ** 2 <= CHALLENGE_SEARCH_RADIUS ** 2
    if not np.any(in_search):
        return None
    masked_resp = np.where(in_search, response, -1.0)
    _, peak_val, _, (px, py) = cv2.minMaxLoc(masked_resp)
    if peak_val < 2.5:
        return None

    cx0, cy0 = x0 + px, y0 + py
    local_disc = ((xx - cx0) ** 2 + (yy - cy0) ** 2 <= 9.5 ** 2) & valid_p
    weights = body_w * local_disc
    w_sum = float(weights.sum())
    if w_sum < 40.0:
        return None
    cx = float((xx * weights).sum() / w_sum)
    cy = float((yy * weights).sum() / w_sum)
    return cx, cy


def _find_best_local_shift(live_ext_f, pred_smooth, iu, iv, pad, ext_disc):
    """粗到精两阶段局部微对齐搜索（2x2 抽样评估），定位最佳整像素偏移 (dx, dy) 与对应预测块。"""
    live_sub = live_ext_f[::2, ::2]
    disc_sub = ext_disc[::2, ::2]
    evaluated = {}

    def score_shift(dx, dy):
        key = (dx, dy)
        cached = evaluated.get(key)
        if cached is not None:
            return cached
        pred_sub = pred_smooth[
            iv - pad + 1 + dy:iv + pad + dy:2,
            iu - pad + 1 + dx:iu + pad + dx:2,
        ].astype(np.float32, copy=False)
        diff = _max3(np.abs(live_sub - pred_sub))
        loss = float(np.minimum(diff[disc_sub], 22.0).mean())
        evaluated[key] = loss
        return loss

    coarse_best = min(_COARSE_SHIFTS, key=lambda s: score_shift(s[0], s[1]))
    cx_s, cy_s = coarse_best
    best_shift = coarse_best
    best_loss = evaluated[coarse_best]
    for dy in range(cy_s - 1, cy_s + 2):
        for dx in range(cx_s - 1, cx_s + 2):
            if (dx, dy) in _LOCAL_SHIFTS_SET:
                loss = score_shift(dx, dy)
                if loss < best_loss:
                    best_loss = loss
                    best_shift = (dx, dy)

    bdx, bdy = best_shift
    best_pred_pad = pred_smooth[
        iv - pad + bdy:iv + pad + 1 + bdy,
        iu - pad + bdx:iu + pad + 1 + bdx,
    ].astype(np.float32)
    return best_shift, best_pred_pad


def _detect_challenge_green_check(prepared: PreparedMinimapFrame, cx, cy, best_shift=(0, 0)):
    """围绕挑战图标实际中心 (cx, cy) 检测右下角前景绿色对勾；复用局部对齐偏移 best_shift。"""
    icx, icy = round(cx), round(cy)
    ext = CHALLENGE_CHECK_EXTENT
    pad = ext + 1
    big = pad + MAX_LOCAL_SHIFT + 1
    height, width = prepared.live_raw.shape[:2]
    if not (big <= icx < width - big and big <= icy < height - big):
        return "occluded"

    yy, xx = np.ogrid[-ext:ext + 1, -ext:ext + 1]
    fdx = (icx + xx) - cx
    fdy = (icy + yy) - cy
    r2 = fdx * fdx + fdy * fdy

    # 右下角检查扇区必须完全在安全掩码内、无迷雾/HUD/视角扇形遮挡且底图覆盖完整
    br_guard = (fdx >= -1.0) & (fdy >= -1.0) & (fdx <= 15.0) & (fdy <= 15.0) & (r2 <= 16.0 ** 2)
    valid_patch = prepared.valid_live[icy - ext:icy + ext + 1, icx - ext:icx + ext + 1]
    if prepared.fov_cone is not None:
        cone_patch = prepared.fov_cone[icy - ext:icy + ext + 1, icx - ext:icx + ext + 1]
        if np.any(cone_patch[br_guard]):
            return "occluded"
    bdx, bdy = best_shift
    cov_shifted = prepared.ref_covered[
        icy - pad + bdy:icy + pad + 1 + bdy,
        icx - pad + bdx:icx + pad + 1 + bdx,
    ]
    cov_eroded = cv2.erode(cov_shifted.astype(np.uint8), _KERNEL_3)[1:-1, 1:-1] > 0
    if not np.all(valid_patch[br_guard]) or not np.all(cov_eroded[br_guard]):
        return "occluded"

    live_pad = cv2.GaussianBlur(
        prepared.live_raw[icy - pad:icy + pad + 1, icx - pad:icx + pad + 1].astype(np.float32),
        (3, 3), 0.45,
    )
    best_pred_pad = cv2.GaussianBlur(
        prepared.pred_raw[
            icy - pad + bdy:icy + pad + 1 + bdy,
            icx - pad + bdx:icx + pad + 1 + bdx,
        ].astype(np.float32),
        (3, 3), 0.45,
    )
    live_win = live_pad[1:-1, 1:-1]
    usable = valid_patch & cov_eroded
    if int(np.count_nonzero(usable & (r2 <= 18.5 ** 2))) < 60:
        return "occluded"

    pred_win = best_pred_pad[1:-1, 1:-1]
    pred_min = cv2.erode(best_pred_pad, _KERNEL_3)[1:-1, 1:-1]
    pred_max = cv2.dilate(best_pred_pad, _KERNEL_3)[1:-1, 1:-1]
    fg_env = _max3(np.maximum(0.0, np.maximum(live_win - pred_max, pred_min - live_win)))
    fg_raw = _max3(np.abs(live_win - pred_win))

    lb, lg, lr = live_win[:, :, 0], live_win[:, :, 1], live_win[:, :, 2]
    live_max_rb = np.maximum(lr, lb)
    live_gdom = lg - live_max_rb
    live_gratio = live_gdom / np.maximum(lg, 1.0)

    pb, pg, pr = best_pred_pad[:, :, 0], best_pred_pad[:, :, 1], best_pred_pad[:, :, 2]
    ref_gdom_pad = (pg - np.maximum(pr, pb)).astype(np.float32)
    ref_gratio_pad = (np.maximum(0.0, ref_gdom_pad) / np.maximum(pg, 1.0)).astype(np.float32)
    ref_gdom_max = cv2.dilate(ref_gdom_pad, _KERNEL_3)[1:-1, 1:-1]
    ref_gratio_max = cv2.dilate(ref_gratio_pad, _KERNEL_3)[1:-1, 1:-1]

    base_gdom = np.maximum(0.0, ref_gdom_max)
    delta_gdom = live_gdom - base_gdom
    delta_g = lg - pred_max[:, :, 1]
    delta_gratio = live_gratio - ref_gratio_max

    hsv = cv2.cvtColor(np.clip(live_win, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    hh, hs, hv = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 必须同时是显著前景、相对底图有真实绿度/绿纯度增量（彻底隔离黄绿草地及边缘混合）、且自身符合 UI 鲜绿/薄荷绿
    is_foreground = (fg_env >= 15.0) & (fg_raw >= 19.0)
    has_green_gain = (
        (delta_gdom >= 14.0)
        | ((delta_gdom >= 8.0) & (delta_g >= 18.0) & (live_gdom >= 38.0))
        | ((delta_gratio >= 0.12) & (live_gdom >= 60.0) & (fg_env >= 24.0))
        | ((hh >= 66) & (hh <= 86) & (lg - lr >= 45.0) & (lb - lr >= 18.0)
           & (lg - lb >= 20.0) & (fg_env >= 22.0) & (delta_g >= 18.0))
    )
    is_std_ui_green = (
        (lg >= 115.0)
        & (lg - lr >= 22.0)
        & (lg - lb >= 18.0)
        & (live_gratio >= 0.26)
        & (hh >= 34) & (hh <= 86)
        & (hs >= 80) & (hv >= 115)
    )
    # 实机探索挑战完成徽标为深灰圆底 + 高亮薄荷绿对勾（H 66-86 且 B 显著高于 R，彻底与 H 42-63、B≈R 的自然草丛分离）
    is_mint_ui_green = (
        (lg >= 125.0)
        & (lg - lr >= 45.0)
        & (lb - lr >= 18.0)
        & (lg - lb >= 20.0)
        & (live_gratio >= 0.19)
        & (hh >= 66) & (hh <= 86)
        & (hs >= 80) & (hv >= 125)
    )
    fg_mint = usable & is_foreground & has_green_gain & is_mint_ui_green
    fg_green = usable & is_foreground & has_green_gain & (is_std_ui_green | is_mint_ui_green)

    br_zone = (
        (fdx >= -0.5) & (fdy >= -0.5)
        & (fdx + fdy >= 3.5)
        & (fdx <= 17.0) & (fdy <= 17.0)
        & (r2 <= 18.5 ** 2)
    )
    br_green = fg_green & br_zone
    if int(np.count_nonzero(br_green)) < CHALLENGE_MIN_BADGE_GREEN_AREA:
        return "none"

    # 1px 膨胀桥接：合并被白色对勾芯分隔的绿底小圆标两瓣
    bridged = (cv2.dilate(br_green.astype(np.uint8), _KERNEL_3) > 0) & br_zone
    num_labels, labels, _, _ = cv2.connectedComponentsWithStats(bridged.astype(np.uint8))
    if num_labels <= 1:
        return "none"

    best_label = 0
    best_area = 0
    for label in range(1, num_labels):
        area = int(np.count_nonzero(br_green & (labels == label)))
        if area > best_area:
            best_area = area
            best_label = label

    cluster_bridge = labels == best_label
    cluster_green = br_green & cluster_bridge
    white_core = (
        usable
        & (np.minimum(np.minimum(lb, lg), lr) >= 195.0)
        & (fg_env >= 16.0)
    )
    has_white_core = int(np.count_nonzero(white_core & cluster_bridge)) >= 2
    min_area = CHALLENGE_MIN_BADGE_GREEN_AREA if has_white_core else CHALLENGE_MIN_GREEN_AREA
    if not (min_area <= best_area <= CHALLENGE_MAX_GREEN_AREA):
        return "none"

    c_ys, c_xs = np.where(cluster_green)
    bw = int(c_xs.max() - c_xs.min()) + 1
    bh = int(c_ys.max() - c_ys.min()) + 1
    if bw > CHALLENGE_MAX_GREEN_SPAN or bh > CHALLENGE_MAX_GREEN_SPAN:
        return "none"

    gx = float(fdx[0, c_xs].mean())
    gy = float(fdy[c_ys, 0].mean())
    if not (gx >= 1.6 and gy >= 1.6 and gx + gy >= 4.8 and math.hypot(gx, gy) <= 16.5):
        return "none"
    # A nearby checked tent can leave its badge directly below or beside
    # another icon. Require the badge to lie along this icon's diagonal.
    if abs(gx - gy) > 6.0:
        return "none"

    # 四象限不对称性：前景鲜绿必须显著集中在右下角，排除整图标偏绿或环境绿光特效；
    # 若右下角簇本身主要是薄荷绿（H 66-86 且 B>R+18），则在薄荷绿通道上做四象限校验，
    # 避免旁边自然草丛/灌木（H 55-63, B≈R）误杀合法薄荷绿对勾，同时仍拦截四象限薄荷绿特效。
    mint_in_cluster = int(np.count_nonzero(fg_mint & cluster_bridge))
    if mint_in_cluster >= max(CHALLENGE_MIN_GREEN_AREA, int(0.60 * best_area)):
        quad_mask = fg_mint
        ref_area = mint_in_cluster
    else:
        quad_mask = fg_green
        ref_area = best_area

    quad_disc = usable & (r2 <= 18.5 ** 2)
    tl_g = int(np.count_nonzero(quad_mask & quad_disc & (fdx < -1.5) & (fdy < -1.5)))
    tr_g = int(np.count_nonzero(quad_mask & quad_disc & (fdx > 1.5) & (fdy < -1.5)))
    bl_g = int(np.count_nonzero(quad_mask & quad_disc & (fdx < -1.5) & (fdy > 1.5)))
    other_g = tl_g + tr_g + bl_g
    if max(tl_g, tr_g, bl_g) > max(2, int(0.28 * ref_area)):
        return "none"
    if other_g > max(3, int(0.40 * ref_area)):
        return "none"
    if ref_area / max(1, ref_area + other_g) < 0.72:
        return "none"

    # 原图标主体存在性：中心盘内除绿勾外须有真实图标主体前景，排除空地孤立绿斑
    body_disc = usable & (r2 <= 9.5 ** 2)
    non_green_body = body_disc & (~fg_green) & ((fg_env >= 14.0) | (fg_raw >= 22.0))
    if int(np.count_nonzero(non_green_body)) < CHALLENGE_MIN_BODY_PIXELS:
        return "none"

    return "checked"


def _has_fine_strokes(live, pred, *, light, pale, strong_bias, high_residual):
    """实机地形边缘常比底图更锐利。检查底图平坦区的新细节和已有边线旁的明暗笔画。"""
    disc = _disc_mask(len(pred) // 2, SAFE_CHECK_RADIUS - 1)
    live_gray = cv2.cvtColor(live, cv2.COLOR_BGR2GRAY)
    pred_gray = cv2.cvtColor(pred, cv2.COLOR_BGR2GRAY)
    ref = np.abs(pred_gray - cv2.GaussianBlur(pred_gray, (3, 3), 0.8))
    detail = np.abs(live_gray - cv2.GaussianBlur(live_gray, (3, 3), 0.8))
    extra = (detail - cv2.dilate(ref, _KERNEL_3) >= 3.0) & disc
    isolated = extra & (cv2.dilate(ref, _KERNEL_5) <= 3.0)

    # 同时要求三个通道出现相邻的亮芯和暗描边，容纳底图约两像素的错位。
    stroke = live - cv2.medianBlur(live, 3)
    base = pred - cv2.medianBlur(pred, 3)
    bright = _max3(cv2.dilate(base, _KERNEL_5) - stroke) <= -3.0
    dark = _max3(stroke - cv2.erode(base, _KERNEL_5)) <= -3.0
    nearby_dark = cv2.dilate(dark.astype(np.uint8), _KERNEL_5) > 0
    stroke_count = np.count_nonzero(isolated) + np.count_nonzero(bright & nearby_dark & disc)
    if stroke_count >= (2 if pale else 7):
        return True

    # 偏色会掩盖小图标。保留未补偿的暗边和褪色证据，但不把整条锐化的岸线当成笔画。
    if not (light or strong_bias or high_residual):
        return False
    full = _disc_mask(len(pred) // 2, SAFE_CHECK_RADIUS)
    dim = cv2.erode(pred_gray, _KERNEL_3) - live_gray
    shadow = (dim >= 8.0) & full
    dark_count = np.count_nonzero((dim >= 14.0) & full)
    if light and dark_count >= 6:
        return True
    if strong_bias and dark_count >= 2:
        clustered = cv2.boxFilter(shadow.astype(np.uint8), -1, (5, 5), normalize=False)
        if clustered[full].max() >= 7:
            return True

    # 通道极差不依赖亮度，能捕捉淡色图标降低底色饱和度的区域。
    ref_chroma = _max3(pred) + _max3(-pred)
    live_chroma = _max3(live) + _max3(-live)
    faded = cv2.erode(ref_chroma, _KERNEL_3) - live_chroma >= 12.0
    faded_count = np.count_nonzero(faded & full)
    if faded_count >= 24 and (high_residual or (strong_bias and np.count_nonzero(shadow) >= 12)):
        return True
    return (light and np.count_nonzero(extra) >= 8 and faded_count >= 8
            and (faded_count >= 24 or np.count_nonzero(shadow) >= 6))


def _material_bias(pred_pad, peak, ring_pred, ring_live, local_bias, tolerance):
    """用峰值窗口的参考色查找外环同材质样本。中心实机像素不参与估计，也不逐像素择优。"""
    y, x = np.unravel_index(peak.argmax(), peak.shape)
    window = np.zeros_like(_SEARCH_DISC)
    window[max(0, y - BOX_HALF):y + BOX_HALF + 1, max(0, x - BOX_HALF):x + BOX_HALF + 1] = True
    margin = SAFE_CHECK_RADIUS + 1 - SEARCH_RADIUS
    center = pred_pad[margin:-margin, margin:-margin]
    color = np.median(center[window & _SEARCH_DISC], axis=0)
    same = _max3_1d(np.abs(ring_pred - color)) <= tolerance
    if np.count_nonzero(same) < 12 or np.count_nonzero(same) > len(same) // 2:
        return None
    offsets = ring_live[same] - ring_pred[same]
    bias = np.clip(np.median(offsets, axis=0), -LOCAL_BIAS_MAX, LOCAL_BIAS_MAX)
    if (np.max(np.abs(bias - local_bias)) < 12.0
            or min(np.max(np.abs(bias)), np.max(np.abs(local_bias))) > 7.0
            or np.count_nonzero(_max3_1d(np.abs(offsets - bias)) <= 7.0) < .75 * len(offsets)):
        return None
    result = np.full_like(pred_pad, local_bias)
    result[_max3(np.abs(pred_pad - color)) <= tolerance] = bias
    return result


def _color_residuals(live_ext, color_pad):
    pred_min = cv2.erode(color_pad, _KERNEL_3)[1:-1, 1:-1]
    pred_max = cv2.dilate(color_pad, _KERNEL_3)[1:-1, 1:-1]
    env = _max3(np.maximum(0.0, np.maximum(live_ext - pred_max, pred_min - live_ext)))
    raw = _max3(np.abs(live_ext - color_pad[1:-1, 1:-1]))
    return env[BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF], raw[BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF]


def inspect_point_on_prepared(point, fix, prepared: PreparedMinimapFrame, icon_templates=None,
                              *, parent_xy=None):
    """在已校准的小地图帧上检查单个点位：返回 Observation(present / absent / inconclusive)。"""
    if prepared is None:
        return Observation("inconclusive", "frame_unprepared")
    u, v = project_to_minimap(point.x, point.y, fix)
    radius = math.hypot(u - CENTER[0], v - CENTER[1])
    if radius < MIN_SAFE_RADIUS:
        return Observation("inconclusive", "inner_arrow_zone", u=u, v=v)
    if radius > MAX_SAFE_RADIUS:
        return Observation("inconclusive", "outer_ring_zone", u=u, v=v)

    iu, iv = round(u), round(v)
    height, width = prepared.live_raw.shape[:2]
    if not (WORK_HALF <= iu < width - WORK_HALF and WORK_HALF <= iv < height - WORK_HALF):
        return Observation("inconclusive", "out_of_bounds", u=u, v=v)

    check_disc = _disc_mask(SAFE_CHECK_RADIUS, SAFE_CHECK_RADIUS)
    live_valid_patch = prepared.valid_live[
        iv - SAFE_CHECK_RADIUS:iv + SAFE_CHECK_RADIUS + 1,
        iu - SAFE_CHECK_RADIUS:iu + SAFE_CHECK_RADIUS + 1,
    ]
    if not np.all(live_valid_patch[check_disc]):
        return Observation("inconclusive", "masked_or_fogged", u=u, v=v)

    search_disc = _disc_mask(SEARCH_RADIUS, SEARCH_RADIUS)
    if prepared.fov_cone is not None:
        cone_patch = prepared.fov_cone[
            iv - SEARCH_RADIUS:iv + SEARCH_RADIUS + 1,
            iu - SEARCH_RADIUS:iu + SEARCH_RADIUS + 1,
        ]
        if np.any(cone_patch[search_disc]):
            return Observation("inconclusive", "fov_cone", u=u, v=v)

    cov_half = SAFE_CHECK_RADIUS + MAX_LOCAL_SHIFT + 1
    cov_disc = _disc_mask(cov_half, cov_half)
    cov_patch = prepared.ref_covered[iv - cov_half:iv + cov_half + 1, iu - cov_half:iu + cov_half + 1]
    if not np.all(cov_patch[cov_disc]):
        return Observation("inconclusive", "uncovered_reference", u=u, v=v)

    # 1. 可选游戏图标模板匹配增强（若本地存在对应 PNG）
    tpl_hit, tpl_score, tpl_center = False, 0.0, None
    if icon_templates is not None:
        tpl_radius = CHALLENGE_SEARCH_RADIUS if point.category in CHALLENGE_CATEGORIES else SEARCH_RADIUS
        tpl_hit, tpl_score, tpl_center = icon_templates.match_with_center(
            point.category, prepared.live_raw, prepared.pred_raw, iu, iv, tpl_radius
        )
        if tpl_hit and point.category not in CHALLENGE_CATEGORIES:
            return Observation("present", "game_icon_template", u=u, v=v, template_score=tpl_score)

    # 2. 局部微对齐（吸收 ±3 px 定位量化、亚像素及比例量化偏移）
    # 取 SAFE_CHECK_RADIUS + 1 (= 13) 的外扩块，保证 3x3 腐蚀/膨胀与 Sobel 后在 SAFE_CHECK_RADIUS (= 12) 上无边界伪影，
    # 再经 7x7 滑窗均值后在完整 SEARCH_RADIUS (= 9) 搜索圆盘内无边缘衰减。
    pad = SAFE_CHECK_RADIUS + 1
    margin = pad - SEARCH_RADIUS  # 4
    live_pad = prepared.live_smooth[iv - pad:iv + pad + 1, iu - pad:iu + pad + 1].astype(np.float32)
    live_ext = live_pad[1:-1, 1:-1]
    ext_disc = _disc_mask(SAFE_CHECK_RADIUS, SAFE_CHECK_RADIUS)
    best_shift, best_pred_pad = _find_best_local_shift(
        live_ext, prepared.pred_smooth, iu, iv, pad, ext_disc
    )

    pred_ext = best_pred_pad[1:-1, 1:-1]

    # 2b. 外环局域缓慢偏色补偿：利用点位外侧背景环带 [SEARCH_RADIUS+1, BIAS_OUTER_RADIUS] 的中值估计
    # 半透明小地图透色与树冠等局域色调漂移。水陆、草石交界处两侧的色偏可能不同。
    bdx, bdy = best_shift
    outer_r = BIAS_OUTER_RADIUS
    ring_valid = (
        _BIAS_RING_MASK
        & prepared.valid_live[iv - outer_r:iv + outer_r + 1, iu - outer_r:iu + outer_r + 1]
        & prepared.ref_covered[
            iv - outer_r + bdy:iv + outer_r + 1 + bdy,
            iu - outer_r + bdx:iu + outer_r + 1 + bdx,
        ]
    )
    if prepared.fov_cone is not None:
        ring_valid = ring_valid & (~prepared.fov_cone[
            iv - outer_r:iv + outer_r + 1, iu - outer_r:iu + outer_r + 1
        ])
    ring_sub = ring_valid[::2, ::2]
    has_ring = np.count_nonzero(ring_sub) >= 20
    if has_ring:
        ring_live = prepared.live_smooth[iv - outer_r:iv + outer_r + 1, iu - outer_r:iu + outer_r + 1]
        ring_pred = prepared.pred_smooth[
            iv - outer_r + bdy:iv + outer_r + 1 + bdy, iu - outer_r + bdx:iu + outer_r + 1 + bdx
        ]
        diff_ring = ring_live[::2, ::2][ring_sub].astype(np.float32) - ring_pred[::2, ::2][ring_sub]
        mid = len(diff_ring) // 2
        local_bias = np.clip(np.partition(diff_ring, mid, axis=0)[mid], -LOCAL_BIAS_MAX, LOCAL_BIAS_MAX)
    else:
        local_bias = np.zeros(3, dtype=np.float32)

    # 3. 外环中值补偿后仍有尖峰时，检查底图上同一种材质是否一直延伸到搜索区外。
    env_diff, raw_diff = _color_residuals(live_ext, best_pred_pad + local_bias)
    peaks = _masked_box7_means(env_diff)
    terrain_bias = None
    # 平滑色偏分支也会因单独的包络尖峰被否决。强偏色还可能抵消小图标。
    peak_raw7 = _masked_box7_peak(raw_diff)
    original_peak = float(peaks.max())
    env_rise = original_peak - float(env_diff[search_disc].mean())
    original_raw = peak_raw7
    original_mean = float(raw_diff[search_disc].mean())
    raw_rise = original_raw - original_mean
    if (has_ring and env_rise >= 4.2
            and (env_rise > 8.0 or raw_rise >= 7.5 or np.max(np.abs(local_bias)) >= 12.0)):
        ref_samples = ring_pred[ring_valid].astype(np.float32)
        live_samples = ring_live[ring_valid].astype(np.float32)
        # 外环颜色混杂时只缩小参考色范围，同样要求足量且一致的外环样本。
        for tolerance in (12.0, 7.0):
            terrain_bias = _material_bias(best_pred_pad, peaks, ref_samples, live_samples, local_bias, tolerance)
            if terrain_bias is not None:
                break
        if terrain_bias is not None:
            env_diff, raw_diff = _color_residuals(live_ext, best_pred_pad + terrain_bias)
            peaks = _masked_box7_means(env_diff)
            peak_raw7 = _masked_box7_peak(raw_diff)
    unadj_raw = _max3(np.abs(live_ext - pred_ext))[BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF]
    unadj_mean_raw = float(unadj_raw[search_disc].mean())

    peak_env = float(peaks.max())
    mean_env = float(env_diff[search_disc].mean())
    mean_raw = float(raw_diff[search_disc].mean())

    sig_mask = ((env_diff >= 18.0) & search_disc).astype(np.uint8)
    sig_count = int(np.count_nonzero(sig_mask))
    blob_area = 0
    if sig_count:
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(sig_mask)
        if num_labels > 1:
            blob_area = int(stats[1:, cv2.CC_STAT_AREA].max())

    # 4. 三通道色彩轮廓/梯度增量（捕获等亮度异色、低饱和度、半透明或暗色带描边图标）
    live_grad_ext = _color_gradient(live_pad)[1:-1, 1:-1]
    pred_grad_pad = _color_gradient(best_pred_pad)
    pred_grad_env_ext = cv2.dilate(pred_grad_pad, _KERNEL_3)[1:-1, 1:-1] * 1.18 + 14.0
    grad_excess = np.maximum(0.0, live_grad_ext - pred_grad_env_ext)[
        BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF
    ].astype(np.float32, copy=False)
    grad_peak = _masked_box7_peak(grad_excess)
    grad_high_count = int(np.count_nonzero((grad_excess >= 30.0) & search_disc))

    # 5. 高亮/金色/高饱和 HUD 字形像素增量（与未模糊 pred_raw 对比并要求真实前景残差 >= 16，防止普通草地/木屋误计）
    live_raw_center = prepared.live_raw[
        iv - SEARCH_RADIUS:iv + SEARCH_RADIUS + 1,
        iu - SEARCH_RADIUS:iu + SEARCH_RADIUS + 1,
    ].astype(np.float32)
    pred_raw_pad = prepared.pred_raw[
        iv - pad + bdy:iv + pad + 1 + bdy,
        iu - pad + bdx:iu + pad + 1 + bdx,
    ].astype(np.float32)
    live_glyph = _glyph_highlight_mask(live_raw_center, relaxed=False)
    ref_glyph_pad = _glyph_highlight_mask(pred_raw_pad, relaxed=True)
    ref_glyph_env = cv2.dilate(ref_glyph_pad, _KERNEL_5)[margin:-margin, margin:-margin]
    pred_raw_min = cv2.erode(pred_raw_pad, _KERNEL_3)[margin:-margin, margin:-margin]
    pred_raw_max = cv2.dilate(pred_raw_pad, _KERNEL_3)[margin:-margin, margin:-margin]
    live_raw_adj = live_raw_center - local_bias
    glyph_fg_env = _max3(
        np.maximum(0.0, np.maximum(live_raw_adj - pred_raw_max, pred_raw_min - live_raw_adj))
    )
    new_glyph = (live_glyph > 0) & (ref_glyph_env == 0) & (glyph_fg_env >= 16.0) & search_disc
    glyph_pixels = int(np.count_nonzero(new_glyph))

    # 严格确认干净无图标 -> absent（对所有白名单分类生效，探索挑战也兼容完全无图标形态）：
    # 1) localized_spike 拦截局部突起（例如边缘偏移的小图标会在 env 与 raw 上同时形成相对背景均值的尖峰）；
    # 2) clean_std 覆盖常规干净地形与高对比度地形边线的亚像素偏移；
    # 3) clean_smooth_hue 覆盖木桥/暖色屋顶等大面积平滑色偏地形（要求几乎零新轮廓梯度且无局部尖峰）。
    env_spike = peak_env - mean_env
    raw_spike = peak_raw7 - mean_raw
    localized_spike = env_spike >= 4.2 and raw_spike >= 7.5
    clean_std = (
        not localized_spike
        and peak_env <= 9.0
        and blob_area <= 6
        and sig_count <= 10
        and (peak_raw7 <= 15.0 or (peak_raw7 <= 18.5 and peak_env <= 6.5))
        and mean_raw <= 10.5
        and unadj_mean_raw <= 20.0
        and grad_peak <= 12.0
        and grad_high_count <= 6
    )
    clean_smooth_hue = (
        not localized_spike
        and env_spike <= 8.0
        and peak_env <= 15.0
        and blob_area <= 7
        and sig_count <= 12
        and (peak_raw7 <= 22.0 if peak_env <= 12.0 else peak_raw7 <= 21.0)
        and mean_raw <= 16.5
        and unadj_mean_raw <= 20.0
        and grad_peak <= 5.5
        and grad_high_count <= 2
        and tpl_score < 0.52
    )
    clean = clean_std or clean_smooth_hue
    if terrain_bias is not None:
        # 仅当原始色差未形成尖峰且分材质后也满足常规空地标准时，保留原有判空。
        consistent = (env_rise <= 8.0 and raw_rise < 7.5 and original_peak <= 15.0
                      and original_raw <= 21.0 and original_mean <= 16.5 and grad_peak <= 5.5)
        # 狭窄材质边缘即使亚像素错位也会推高直接色差，要求包络内几乎完全匹配。
        narrow_edge = tolerance == 7.0 and peak_env <= 4.0
        strict = (not glyph_pixels and peak_env <= 6.5 and (mean_raw <= 7.0 or narrow_edge)
                  and grad_peak <= 8.0 and grad_high_count <= 3)
        clean = clean_std and tpl_score < 0.52 and not sig_count and (strict or consistent)
    if clean and has_ring:
        chromatic = (_max3_1d(diff_ring) >= 6.0) & (_max3_1d(-diff_ring) >= 6.0)
        # 以底图区分浅白和偏蓝地形，避免把已建模的灰色视角扇形边界当作浅蓝水面。
        blue, green, red, _ = cv2.mean(pred_raw_pad[margin:-margin, margin:-margin])
        pale = min(blue, green, red) >= 150.0
        light = pale or (min(blue, green) >= 130.0 and blue - red >= 12.0)
        chromatic_count = np.count_nonzero(chromatic)
        if terrain_bias is not None or chromatic_count >= 12 or light:
            live_raw_pad = prepared.live_raw[iv - pad:iv + pad + 1, iu - pad:iu + pad + 1].astype(np.float32)
            strong_bias = terrain_bias is not None or chromatic_count >= len(diff_ring) / 4
            high_residual = mean_raw > 10.5
            clean = (not high_residual or glyph_pixels <= 1) and not _has_fine_strokes(
                live_raw_pad, pred_raw_pad, light=light, pale=pale,
                strong_bias=strong_bias, high_residual=high_residual,
            )
    if clean and not tpl_hit and glyph_pixels <= 3 and tpl_score < TEMPLATE_ABSENT_CEIL:
        return Observation("absent", "clean_terrain", u=u, v=v, peak_env=peak_env,
                           mean_raw=mean_raw, grad_peak=grad_peak, glyph_pixels=glyph_pixels,
                           template_score=tpl_score)

    present_reason = None
    if tpl_hit:
        present_reason = "game_icon_template"
    elif glyph_pixels >= 10:
        present_reason = "glyph_highlight"
    elif (peak_env >= 15.5
          or blob_area >= 16
          or sig_count >= 26
          or (peak_raw7 >= 22.0 and (grad_peak >= 12.0 or (peak_env >= 12.0 and grad_peak >= 6.0)))):
        present_reason = "color_residual"
    elif grad_peak >= 18.0 or grad_high_count >= 18:
        present_reason = "gradient_excess"

    # 探索挑战 / 挑战，以及附属于挑战/场景玩法的 `:playable:` 奖励点位（如挑战完成后给的宝箱）：
    # 小地图上这些玩法以挑战图标显示，完成后保留原图标并在右下角增加绿色对勾。
    # 若点位本身匹配到宝箱等自身未完成模板（前文已直接返回 present/game_icon_template），绝不会进入此处。
    if present_reason is not None and (point.category in CHALLENGE_CATEGORIES or playable_parent_id(point.id) is not None):
        anchor_u, anchor_v = iu, iv
        anchor_tpl_center = tpl_center if point.category in CHALLENGE_CATEGORIES else None
        allow_check = True
        if point.category not in CHALLENGE_CATEGORIES:
            if parent_xy is not None:
                pu, pv = project_to_minimap(parent_xy[0], parent_xy[1], fix)
                dist_mm = math.hypot(pu - u, pv - v)
                pr = math.hypot(pu - CENTER[0], pv - CENTER[1])
                if dist_mm <= PLAYABLE_PARENT_MAX_MM:
                    if not ((MIN_SAFE_RADIUS - 10.0) <= pr <= (MAX_SAFE_RADIUS + 4.0)):
                        return Observation("inconclusive", "challenge_corner_occluded", u=u, v=v,
                                           peak_env=peak_env, mean_raw=mean_raw, grad_peak=grad_peak,
                                           glyph_pixels=glyph_pixels, template_score=tpl_score)
                    anchor_u, anchor_v = round(pu), round(pv)
                else:
                    allow_check = False
            if allow_check and icon_templates is not None:
                _, _, anchor_tpl_center = icon_templates.match_with_center(
                    "探索挑战", prepared.live_raw, prepared.pred_raw, anchor_u, anchor_v, CHALLENGE_SEARCH_RADIUS
                )
        if allow_check:
            center = _locate_challenge_icon_center(prepared, anchor_u, anchor_v, best_shift, anchor_tpl_center)
            if center is not None:
                check_state = _detect_challenge_green_check(prepared, *center, best_shift)
                if check_state == "checked":
                    return Observation("absent", "challenge_green_check", u=u, v=v, peak_env=peak_env,
                                       mean_raw=mean_raw, grad_peak=grad_peak, glyph_pixels=glyph_pixels,
                                       template_score=tpl_score)
                if check_state == "occluded":
                    return Observation("inconclusive", "challenge_corner_occluded", u=u, v=v,
                                       peak_env=peak_env, mean_raw=mean_raw, grad_peak=grad_peak,
                                       glyph_pixels=glyph_pixels, template_score=tpl_score)

    if present_reason is not None:
        return Observation("present", present_reason, u=u, v=v, peak_env=peak_env,
                           mean_raw=mean_raw, grad_peak=grad_peak, glyph_pixels=glyph_pixels,
                           template_score=tpl_score)

    return Observation("inconclusive", "ambiguous_patch", u=u, v=v, peak_env=peak_env,
                       mean_raw=mean_raw, grad_peak=grad_peak, glyph_pixels=glyph_pixels,
                       template_score=tpl_score)


@dataclass
class _PointTrack:
    first_absent: float = 0.0
    last_absent: float = 0.0
    absent_count: int = 0
    absent_reason: str = ""
    cooldown_until: float = -math.inf
    emitted_until: float = -math.inf


class MinimapDoneMonitor:
    """多帧连续无图标确认状态机。"""

    def __init__(self, *, sample_interval=SAMPLE_INTERVAL, confirm_frames=CONFIRM_FRAMES,
                 confirm_span=CONFIRM_SPAN, present_cooldown=PRESENT_COOLDOWN,
                 stale_gap=STALE_GAP, icon_dir=None):
        self.sample_interval = sample_interval
        self.confirm_frames = confirm_frames
        self.confirm_span = confirm_span
        self.present_cooldown = present_cooldown
        self.stale_gap = stale_gap
        self.icon_templates = GameIconTemplates(icon_dir)
        self.reset()

    def reset(self):
        """切换区域、窗口/校准变化、切后台或关闭自动标记时完全重置状态。"""
        self.tracks = {}
        self.region = None
        self.next_sample = -math.inf
        self._scale_cache = None

    def clear_icon_cache(self):
        self.icon_templates.clear()

    def interrupt(self):
        """短暂定位丢失或小地图被遮挡：清零未确认的连续 absent 计数，但保留已触发的 present 冷却。"""
        for track in self.tracks.values():
            track.absent_count = 0
            track.absent_reason = ""
            track.first_absent = 0.0
            track.last_absent = 0.0

    def observe_status(self, region, point_id, status, now, *, reason=""):
        """单点观测状态转移：返回 True 表示该点已达到连续多帧与时长要求，确认为已完成。"""
        if region != self.region:
            self.tracks.clear()
            self.region = region
            self._scale_cache = None
        key = (region, point_id)
        track = self.tracks.get(key)
        if track is None:
            track = _PointTrack()
            self.tracks[key] = track

        if status == "present":
            track.absent_count = 0
            track.absent_reason = ""
            track.first_absent = 0.0
            track.last_absent = 0.0
            track.cooldown_until = max(track.cooldown_until, now + self.present_cooldown)
            return False

        if status != "absent":
            # 短暂 inconclusive（如视角扇形扫过、挑战右下角暂时靠边）保留已累计的 absent 计数，由 stale_gap 自然超时
            return False

        if now < track.cooldown_until or now < track.emitted_until:
            track.absent_count = 0
            track.absent_reason = ""
            return False

        if (track.absent_count == 0
                or now - track.last_absent > self.stale_gap
                or now < track.last_absent
                or (reason and track.absent_reason and reason != track.absent_reason)):
            track.first_absent = now
            track.last_absent = now
            track.absent_count = 1
            track.absent_reason = reason
        else:
            track.last_absent = now
            track.absent_count += 1
            if reason:
                track.absent_reason = reason

        if (track.absent_count >= self.confirm_frames
                and now - track.first_absent >= self.confirm_span - 1e-6):
            track.absent_count = 0
            track.absent_reason = ""
            track.emitted_until = now + RETRIGGER_COOLDOWN
            return True
        return False

    def _select_active(self, region_targets, eff_fix, now):
        max_map_radius = (MAX_SAFE_RADIUS + 2.0) * eff_fix.scale
        nearby = region_targets.around(eff_fix.x, eff_fix.y, max_map_radius)
        in_ring = []
        for point in nearby:
            if point.category not in MINIMAP_AUTO_CATEGORIES:
                continue
            u, v = project_to_minimap(point.x, point.y, eff_fix)
            r = math.hypot(u - CENTER[0], v - CENTER[1])
            if MIN_SAFE_RADIUS <= r <= MAX_SAFE_RADIUS:
                in_ring.append(point)
        active = []
        for point in in_ring:
            track = self.tracks.get((eff_fix.region, point.id))
            if track is not None and (now < track.cooldown_until or now < track.emitted_until):
                track.absent_count = 0
                track.absent_reason = ""
                continue
            active.append(point)
        return in_ring, active

    def step(self, frame, fix, maps, targets_by_region, now, *,
             clean=None, fog=None, norm_frame=None):
        """按采样周期评估当前小地图安全环内的候选目标点。返回 (confirmed_point_ids, sample_summary)。"""
        if fix is None or maps is None:
            self.interrupt()
            return (), None
        if fix.region != self.region:
            self.tracks.clear()
            self.region = fix.region
            self.next_sample = -math.inf
            self._scale_cache = None

        if now + 1e-6 < self.next_sample:
            return (), None
        self.next_sample = now + self.sample_interval

        if fix.score < MIN_FIX_SCORE or not (MIN_SCALE <= fix.scale <= MAX_SCALE):
            self.interrupt()
            return (), {
                "at": now, "candidates": 0, "present": 0,
                "absent": 0, "inconclusive": 0, "cooldown": 0, "triggered": 0,
            }

        region_targets = (targets_by_region or {}).get(fix.region)
        if region_targets is None:
            return (), {
                "at": now, "candidates": 0, "present": 0,
                "absent": 0, "inconclusive": 0, "cooldown": 0, "triggered": 0,
            }

        map_data = maps.get(fix.region)
        scale_key = (fix.region, round(fix.scale, 3))
        live_raw = None
        if self._scale_cache is not None and self._scale_cache[:2] == scale_key:
            refined_scale = self._scale_cache[2]
        else:
            # 仅在宽邻域内确有目标点时，首次做一次粗到精比例校准（~10ms 缓存复用，空旷区域零开销）
            probe_nearby = region_targets.around(fix.x, fix.y, (MAX_SAFE_RADIUS + 18.0) * fix.scale)
            if probe_nearby and map_data is not None and frame is not None:
                live_raw = (norm_frame if norm_frame is not None and norm_frame.shape == (*FRAME_SIZE[::-1], 3)
                            else normalized(frame))
                refined_scale = _refine_scale_for_frame(live_raw, fix, map_data, clean=clean, fog=fog)
                self._scale_cache = (scale_key[0], scale_key[1], refined_scale, now)
            else:
                refined_scale = fix.scale

        eff_fix = replace(fix, scale=refined_scale) if refined_scale != fix.scale else fix
        in_ring, active_points = self._select_active(region_targets, eff_fix, now)

        if not in_ring:
            return (), {
                "at": now, "candidates": 0, "present": 0,
                "absent": 0, "inconclusive": 0, "cooldown": 0, "triggered": 0,
            }

        cooldown_count = len(in_ring) - len(active_points)
        if not active_points:
            return (), {
                "at": now, "candidates": len(in_ring), "present": 0,
                "absent": 0, "inconclusive": 0, "cooldown": cooldown_count, "triggered": 0,
            }

        prepared = prepare_minimap_frame(
            frame, eff_fix, map_data, clean=clean, fog=fog,
            norm_frame=live_raw if live_raw is not None else norm_frame,
        )
        # 若跟踪中途因骑乘/上下坐骑发生小地图缩放漂移（inlier_mae 显著恶化），每隔 SCALE_REPROBE_INTERVAL 重校准一次比例
        if (map_data is not None and frame is not None
                and (prepared is None or prepared.inlier_mae > 4.5)
                and self._scale_cache is not None
                and now - self._scale_cache[3] >= SCALE_REPROBE_INTERVAL):
            if live_raw is None:
                live_raw = (norm_frame if norm_frame is not None and norm_frame.shape == (*FRAME_SIZE[::-1], 3)
                            else normalized(frame))
            new_scale = _refine_scale_for_frame(live_raw, fix, map_data, clean=clean, fog=fog)
            self._scale_cache = (scale_key[0], scale_key[1], new_scale, now)
            if abs(new_scale - eff_fix.scale) >= 0.01:
                eff_fix = replace(fix, scale=new_scale)
                in_ring, active_points = self._select_active(region_targets, eff_fix, now)
                cooldown_count = len(in_ring) - len(active_points)
                if not active_points:
                    return (), {
                        "at": now, "candidates": len(in_ring), "present": 0,
                        "absent": 0, "inconclusive": 0, "cooldown": cooldown_count, "triggered": 0,
                    }
                prepared = prepare_minimap_frame(
                    frame, eff_fix, map_data, clean=clean, fog=fog, norm_frame=live_raw,
                )

        if prepared is None:
            self.interrupt()
            return (), {
                "at": now, "candidates": len(in_ring), "present": 0,
                "absent": 0, "inconclusive": len(active_points),
                "cooldown": cooldown_count, "triggered": 0,
            }

        confirmed = []
        counts = {"present": 0, "absent": 0, "inconclusive": 0}
        for point in active_points:
            obs = inspect_point_on_prepared(
                point, eff_fix, prepared, self.icon_templates,
                parent_xy=region_targets.playable_parents.get(point.id),
            )
            counts[obs.status] += 1
            if self.observe_status(eff_fix.region, point.id, obs.status, now, reason=obs.reason):
                confirmed.append(point.id)

        summary = {
            "at": now,
            "candidates": len(in_ring),
            "present": counts["present"],
            "absent": counts["absent"],
            "inconclusive": counts["inconclusive"],
            "cooldown": cooldown_count,
            "triggered": len(confirmed),
        }
        return tuple(confirmed), summary
