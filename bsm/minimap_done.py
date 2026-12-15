"""通过对比游戏实时小地图与干净参考底图，保守确认已探索的目标点位（无图标，或探索挑战右下角出现绿色对勾）。"""
from dataclasses import dataclass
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

MIN_FIX_SCORE = 0.57
MIN_SCALE = 1.10
MAX_SCALE = 2.60

# 安全观测环：避开中心玩家箭头/光晕（r >= 48）与外环边缘（r <= 96，留足图标搜索补丁余量）。
MIN_SAFE_RADIUS = 48.0
MAX_SAFE_RADIUS = 96.0
SEARCH_RADIUS = 13
BOX_HALF = 3
SAFE_CHECK_RADIUS = SEARCH_RADIUS + BOX_HALF
MAX_LOCAL_SHIFT = 2
WORK_HALF = SAFE_CHECK_RADIUS + MAX_LOCAL_SHIFT + 2

# 整帧光度拟合参数
PHOTOMETRIC_PRIOR = 25.0
MIN_TERRAIN_PIXELS = 3600
MIN_INLIER_FRACTION = 0.55
MAX_FRAME_INLIER_MAE = 15.0
MAX_FRAME_MEDIAN_ERR = 18.0

# 多帧确认状态机参数
SAMPLE_INTERVAL = 0.40
CONFIRM_FRAMES = 4
CONFIRM_SPAN = 1.20
PRESENT_COOLDOWN = 5.0
STALE_GAP = 3.5
RETRIGGER_COOLDOWN = 5.0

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
    if dx * dx + dy * dy <= MAX_LOCAL_SHIFT * MAX_LOCAL_SHIFT * 2
)
_LOCAL_SHIFTS_SET = frozenset(_LOCAL_SHIFTS)
_COARSE_SHIFTS = ((0, 0), (-2, 0), (2, 0), (0, -2), (0, 2))


@lru_cache(maxsize=1)
def safe_live_mask():
    """实时小地图允许补丁落入的有效像素区：避开中心箭头内圈、外环及左上/左下 HUD 按钮（含 4px 边缘余量）。"""
    y, x = np.ogrid[:FRAME_SIZE[1], :FRAME_SIZE[0]]
    r2 = (x - CENTER[0]) ** 2 + (y - CENTER[1]) ** 2
    mask = (r2 <= 113 ** 2) & (r2 >= 32 ** 2)
    mask &= ~((x < 65) & (y < 116))
    mask &= ~((x < 67) & (y > 212))
    return mask


@lru_cache(maxsize=8)
def _disc_mask(half, radius):
    size = 2 * half + 1
    y, x = np.ogrid[:size, :size]
    return (x - half) ** 2 + (y - half) ** 2 <= radius ** 2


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

    def __init__(self, points):
        self.points = tuple(points)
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
            snapshot[region] = RegionTargets(eligible)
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
            pred_roi = pred_bgr[y0:y1, x0:x1]
            live_scores = cv2.matchTemplate(live_roi, tpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
            valid = np.isfinite(live_scores) & (live_scores <= 1.001)
            if not np.any(valid):
                continue
            cleaned = np.where(valid, live_scores, -1.0)
            _, peak, _, (px, py) = cv2.minMaxLoc(cleaned)
            if peak <= 0:
                continue
            pred_scores = cv2.matchTemplate(pred_roi, tpl_bgr, cv2.TM_CCOEFF_NORMED, mask=tpl_mask)
            ref_val = float(pred_scores[py, px])
            if not math.isfinite(ref_val) or ref_val > 1.001:
                ref_val = 0.0
            gain = peak - max(0.0, ref_val)
            if peak > best_score:
                best_score = float(peak)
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
    return cv2.magnitude(gx, gy).max(axis=2)


def _glyph_highlight_mask(bgr_float, *, relaxed=False):
    b = bgr_float[:, :, 0]
    g = bgr_float[:, :, 1]
    r = bgr_float[:, :, 2]
    low = np.minimum(np.minimum(b, g), r)
    high = np.maximum(np.maximum(b, g), r)
    spread = high - low
    if relaxed:
        white = low > 188.0
        gold = (r > 188.0) & (g > 128.0) & (b < 156.0)
        vivid = (high >= 128.0) & (spread >= 78.0) & (spread >= 0.48 * high)
    else:
        white = low > 205.0
        gold = (r > 205.0) & (g > 145.0) & (b < 140.0)
        vivid = (high >= 145.0) & (spread >= 95.0) & (spread >= 0.55 * high)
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
    terrain_mask = clean_terrain & ref_covered & safe_live_mask()

    # 使用 uint8 AVX2 高斯模糊 + cv2.LUT 查表完成整帧光度映射，避免整帧 float32 临时大数组分配
    live_blur_u8 = cv2.GaussianBlur(live_raw, (3, 3), 0.8)
    ref_blur_u8 = cv2.GaussianBlur(ref_raw, (3, 3), 0.8)
    model = fit_photometric_model(live_blur_u8, ref_blur_u8, terrain_mask)
    if model is None:
        return None

    scales, offsets, inlier_mae = model
    ramp = np.arange(256, dtype=np.float32)[:, None]
    lut = np.clip(
        np.rint(ramp * scales.reshape(1, 3) + offsets.reshape(1, 3)), 0.0, 255.0
    ).astype(np.uint8).reshape(1, 256, 3)
    pred_raw = cv2.LUT(ref_raw, lut)
    pred_blur_u8 = cv2.LUT(ref_blur_u8, lut)
    valid_live = safe_live_mask() & (fog == 0)
    return PreparedMinimapFrame(
        live_raw=live_raw,
        live_smooth=live_blur_u8,
        pred_raw=pred_raw,
        pred_smooth=pred_blur_u8,
        valid_live=valid_live,
        ref_covered=ref_covered,
        inlier_mae=inlier_mae,
    )


def _locate_challenge_icon_center(prepared: PreparedMinimapFrame, iu, iv, best_shift, tpl_center):
    """定位搜索邻域内挑战原图标主体的实际中心 (cx, cy)，抑制右下角绿勾对质心的牵引。"""
    if tpl_center is not None:
        tcx, tcy = tpl_center
        if math.hypot(tcx - iu, tcy - iv) <= SEARCH_RADIUS + 2.0:
            return float(tcx), float(tcy)

    height, width = prepared.live_raw.shape[:2]
    loc_half = SEARCH_RADIUS + CHALLENGE_ICON_KERNEL_RADIUS + 2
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
    in_search = (xx - iu) ** 2 + (yy - iv) ** 2 <= SEARCH_RADIUS ** 2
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

    # 右下角检查扇区必须完全在安全掩码内、无迷雾/HUD 遮挡且底图覆盖完整
    br_guard = (fdx >= -1.0) & (fdy >= -1.0) & (fdx <= 17.5) & (fdy <= 17.5) & (r2 <= 18.5 ** 2)
    valid_patch = prepared.valid_live[icy - ext:icy + ext + 1, icx - ext:icx + ext + 1]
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

    # 必须同时是显著前景、相对底图有真实绿度/绿纯度增量（彻底隔离绿色草地及边缘混合）、且自身符合 UI 鲜绿
    is_foreground = (fg_env >= 15.0) & (fg_raw >= 19.0)
    has_green_gain = (
        (delta_gdom >= 14.0)
        | ((delta_gdom >= 8.0) & (delta_g >= 18.0) & (live_gdom >= 38.0))
        | ((delta_gratio >= 0.12) & (live_gdom >= 60.0) & (fg_env >= 24.0))
    )
    is_ui_green = (
        (lg >= 115.0)
        & (lg - lr >= 22.0)
        & (lg - lb >= 18.0)
        & (live_gratio >= 0.26)
        & (hh >= 34) & (hh <= 86)
        & (hs >= 80) & (hv >= 115)
    )
    fg_green = usable & is_foreground & has_green_gain & is_ui_green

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

    # 四象限不对称性：前景鲜绿必须显著集中在右下角，排除整图标偏绿或环境绿光特效
    quad_disc = usable & (r2 <= 18.5 ** 2)
    tl_g = int(np.count_nonzero(fg_green & quad_disc & (fdx < -1.5) & (fdy < -1.5)))
    tr_g = int(np.count_nonzero(fg_green & quad_disc & (fdx > 1.5) & (fdy < -1.5)))
    bl_g = int(np.count_nonzero(fg_green & quad_disc & (fdx < -1.5) & (fdy > 1.5)))
    other_g = tl_g + tr_g + bl_g
    if max(tl_g, tr_g, bl_g) > max(2, int(0.28 * best_area)):
        return "none"
    if other_g > max(3, int(0.40 * best_area)):
        return "none"
    if best_area / max(1, best_area + other_g) < 0.72:
        return "none"

    # 原图标主体存在性：中心盘内除绿勾外须有真实图标主体前景，排除空地孤立绿斑
    body_disc = usable & (r2 <= 9.5 ** 2)
    non_green_body = body_disc & (~fg_green) & ((fg_env >= 14.0) | (fg_raw >= 22.0))
    if int(np.count_nonzero(non_green_body)) < CHALLENGE_MIN_BODY_PIXELS:
        return "none"

    return "checked"


def inspect_point_on_prepared(point, fix, prepared: PreparedMinimapFrame, icon_templates=None):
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

    cov_half = SAFE_CHECK_RADIUS + MAX_LOCAL_SHIFT + 1
    cov_disc = _disc_mask(cov_half, cov_half)
    cov_patch = prepared.ref_covered[iv - cov_half:iv + cov_half + 1, iu - cov_half:iu + cov_half + 1]
    if not np.all(cov_patch[cov_disc]):
        return Observation("inconclusive", "uncovered_reference", u=u, v=v)

    # 1. 可选游戏图标模板匹配增强（若本地存在对应 PNG）
    tpl_hit, tpl_score, tpl_center = False, 0.0, None
    if icon_templates is not None:
        tpl_hit, tpl_score, tpl_center = icon_templates.match_with_center(
            point.category, prepared.live_raw, prepared.pred_raw, iu, iv, SEARCH_RADIUS
        )
        if tpl_hit and point.category not in CHALLENGE_CATEGORIES:
            return Observation("present", "game_icon_template", u=u, v=v, template_score=tpl_score)

    # 2. 局部微对齐（吸收 ±2 px 定位量化与亚像素偏移）
    # 取 SAFE_CHECK_RADIUS + 1 (= 17) 的外扩块，保证 3x3 腐蚀/膨胀与 Sobel 后在 SAFE_CHECK_RADIUS (= 16) 上无边界伪影，
    # 再经 7x7 / 9x9 滑窗均值后在完整 SEARCH_RADIUS (= 13) 搜索圆盘内无边缘衰减。
    pad = SAFE_CHECK_RADIUS + 1
    margin = pad - SEARCH_RADIUS  # 4
    live_pad = prepared.live_smooth[iv - pad:iv + pad + 1, iu - pad:iu + pad + 1].astype(np.float32)
    live_ext = live_pad[1:-1, 1:-1]
    ext_disc = _disc_mask(SAFE_CHECK_RADIUS, SAFE_CHECK_RADIUS)
    search_disc = _disc_mask(SEARCH_RADIUS, SEARCH_RADIUS)
    best_shift, best_pred_pad = _find_best_local_shift(
        live_ext, prepared.pred_smooth, iu, iv, pad, ext_disc
    )

    pred_ext = best_pred_pad[1:-1, 1:-1]

    # 3. 颜色/亮度残差（含 3x3 亚像素边缘包络残差与原始残差）
    pred_min_ext = cv2.erode(best_pred_pad, _KERNEL_3)[1:-1, 1:-1]
    pred_max_ext = cv2.dilate(best_pred_pad, _KERNEL_3)[1:-1, 1:-1]
    env_diff_ext = _max3(
        np.maximum(0.0, np.maximum(live_ext - pred_max_ext, pred_min_ext - live_ext))
    ).astype(np.float32, copy=False)
    raw_diff_ext = _max3(np.abs(live_ext - pred_ext)).astype(np.float32, copy=False)

    box7_env = cv2.boxFilter(env_diff_ext, -1, (7, 7), normalize=True, borderType=cv2.BORDER_REPLICATE)
    box7_center = box7_env[BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF]
    peak_env = float(box7_center[search_disc].max())

    box9_raw = cv2.boxFilter(raw_diff_ext, -1, (9, 9), normalize=True, borderType=cv2.BORDER_REPLICATE)
    box9_center = box9_raw[BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF]
    peak_raw9 = float(box9_center[search_disc].max())

    env_diff = env_diff_ext[BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF]
    raw_diff = raw_diff_ext[BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF]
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
    grad_excess_ext = np.maximum(0.0, live_grad_ext - pred_grad_env_ext).astype(np.float32)
    grad_box7 = cv2.boxFilter(grad_excess_ext, -1, (7, 7), normalize=True, borderType=cv2.BORDER_REPLICATE)
    grad_center = grad_box7[BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF]
    grad_peak = float(grad_center[search_disc].max())
    grad_excess = grad_excess_ext[BOX_HALF:-BOX_HALF, BOX_HALF:-BOX_HALF]
    grad_high_count = int(np.count_nonzero((grad_excess >= 30.0) & search_disc))

    # 5. 高亮/金色/高饱和 HUD 字形像素增量
    live_raw_center = prepared.live_raw[
        iv - SEARCH_RADIUS:iv + SEARCH_RADIUS + 1,
        iu - SEARCH_RADIUS:iu + SEARCH_RADIUS + 1,
    ].astype(np.float32)
    live_glyph = _glyph_highlight_mask(live_raw_center, relaxed=False)
    ref_glyph_pad = _glyph_highlight_mask(best_pred_pad, relaxed=True)
    ref_glyph_env = cv2.dilate(ref_glyph_pad, _KERNEL_5)[margin:-margin, margin:-margin]
    new_glyph = (live_glyph > 0) & (ref_glyph_env == 0) & search_disc
    glyph_pixels = int(np.count_nonzero(new_glyph))

    # 严格确认干净无图标 -> absent（对所有白名单分类生效，探索挑战也兼容完全无图标形态）
    if (not tpl_hit
            and peak_env <= 9.5
            and blob_area <= 6
            and sig_count <= 10
            and peak_raw9 <= 13.5
            and mean_raw <= 10.5
            and grad_peak <= 11.0
            and grad_high_count <= 6
            and glyph_pixels <= 3
            and tpl_score < TEMPLATE_ABSENT_CEIL):
        return Observation("absent", "clean_terrain", u=u, v=v, peak_env=peak_env,
                           mean_raw=mean_raw, grad_peak=grad_peak, glyph_pixels=glyph_pixels,
                           template_score=tpl_score)

    present_reason = None
    if tpl_hit:
        present_reason = "game_icon_template"
    elif glyph_pixels >= 10:
        present_reason = "glyph_highlight"
    elif peak_env >= 13.5 or blob_area >= 16 or sig_count >= 26 or peak_raw9 >= 17.5:
        present_reason = "color_residual"
    elif grad_peak >= 16.0 or grad_high_count >= 18:
        present_reason = "gradient_excess"

    # 探索挑战 / 挑战：已完成时小地图保留原图标并在右下角增加绿色对勾
    if point.category in CHALLENGE_CATEGORIES and present_reason is not None:
        center = _locate_challenge_icon_center(prepared, iu, iv, best_shift, tpl_center)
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
            track.absent_count = 0
            track.absent_reason = ""
            track.first_absent = 0.0
            track.last_absent = 0.0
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

        # 预筛选：仅取出投影落在安全观测环 [MIN_SAFE_RADIUS, MAX_SAFE_RADIUS] 内的白名单候选点
        max_map_radius = (MAX_SAFE_RADIUS + 2.0) * fix.scale
        nearby = region_targets.around(fix.x, fix.y, max_map_radius)
        in_ring = []
        in_ring_keys = set()
        for point in nearby:
            if point.category not in MINIMAP_AUTO_CATEGORIES:
                continue
            u, v = project_to_minimap(point.x, point.y, fix)
            if MIN_SAFE_RADIUS <= math.hypot(u - CENTER[0], v - CENTER[1]) <= MAX_SAFE_RADIUS:
                in_ring.append(point)
                in_ring_keys.add((fix.region, point.id))

        # 已离开安全观测环的点清零未完成连续计数（保留 present 冷却）
        for key, track in self.tracks.items():
            if key not in in_ring_keys and track.absent_count:
                track.absent_count = 0
                track.absent_reason = ""
                track.first_absent = 0.0
                track.last_absent = 0.0

        if not in_ring:
            return (), {
                "at": now, "candidates": 0, "present": 0,
                "absent": 0, "inconclusive": 0, "cooldown": 0, "triggered": 0,
            }

        # 过滤掉尚处于 present 冷却或刚触发防抖中的点；若全部在冷却中则跳过整帧仿射与光度拟合
        active_points = []
        for point in in_ring:
            track = self.tracks.get((fix.region, point.id))
            if track is not None and (now < track.cooldown_until or now < track.emitted_until):
                track.absent_count = 0
                track.absent_reason = ""
                continue
            active_points.append(point)

        cooldown_count = len(in_ring) - len(active_points)
        if not active_points:
            return (), {
                "at": now, "candidates": len(in_ring), "present": 0,
                "absent": 0, "inconclusive": 0, "cooldown": cooldown_count, "triggered": 0,
            }

        map_data = maps.get(fix.region)
        prepared = prepare_minimap_frame(
            frame, fix, map_data, clean=clean, fog=fog, norm_frame=norm_frame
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
            obs = inspect_point_on_prepared(point, fix, prepared, self.icon_templates)
            counts[obs.status] += 1
            if self.observe_status(fix.region, point.id, obs.status, now, reason=obs.reason):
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
