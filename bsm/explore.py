"""Explore grid and playable-area estimate."""
import base64
from functools import lru_cache
import logging
import math
import os
import tempfile
from time import perf_counter
import zlib

import cv2
import numpy as np
from PIL import Image, ImageColor

from . import fsutil
from .mapdata import SIZE
from .render import METERS_PER_PIXEL

CELL = 16
SIDE = SIZE // CELL
PACKED_SIZE = SIDE * SIDE // 8
MINIMAP_RADIUS = 120
DEFAULT_SCALE = 1.74
MAX_JUMP = 400
SAVE_DELAY = 30
COVERAGE_ALPHA = .30
HALO_COLOR = (16, 21, 31)
HALO_ALPHA = .55
_KERNEL_3 = np.ones((3, 3), np.uint8)


# 玩家反馈游戏内扫描范围约 100 米；可在「刷奇波」页调整。
DEFAULT_SCAN_METERS, MIN_SCAN_METERS, MAX_SCAN_METERS, SCAN_METERS_STEP = 100, 5, 200, 5


def clamp_scan_meters(value, default=DEFAULT_SCAN_METERS):
    if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
        return default
    return int(min(MAX_SCAN_METERS, max(MIN_SCAN_METERS, round(value))))


def scan_radius(region=None, meters=DEFAULT_SCAN_METERS):
    """扫描半径（大地图像素）。未知区域退回旧的小地图可视半径。"""
    if region in METERS_PER_PIXEL:
        return clamp_scan_meters(meters) / METERS_PER_PIXEL[region]
    return MINIMAP_RADIUS * DEFAULT_SCALE


def cell_point(x, y):
    return min(SIDE - 1, max(0, int(x // CELL))), min(SIDE - 1, max(0, int(y // CELL)))


def playable_mask(points, radius=None):
    """Approximate playable terrain by buffering the region's POIs by 1.2 nominal scan radii."""
    seeds = np.zeros((SIDE, SIDE), np.uint8)
    for point in points:
        x, y = cell_point(point.x, point.y)
        seeds[y, x] = 255
    r = round(1.2 * (radius or scan_radius()) / CELL)
    kernel = np.zeros((2 * r + 1, 2 * r + 1), np.uint8)
    cv2.circle(kernel, (r, r), r, 1, -1)
    return cv2.dilate(seeds, kernel)


class ExploreGrid:
    def __init__(self, path=None):
        self.path = path
        self.cells = np.zeros((SIDE, SIDE), np.uint8)
        self.version = 0
        self.save_due = None
        self.unread = False  # 文件在但暂时读不了：保存前要先合并，不能直接覆盖
        if path is None:
            return
        try:
            self.cells = self._read()
        except FileNotFoundError:
            pass
        except OSError as error:
            self.unread = True
            logging.warning("读取扫图记录失败 %s: %s", path, error)
        except (ValueError, cv2.error) as error:
            logging.warning("扫图记录已损坏 %s: %s", path, error)
            try:  # 坏文件改名留底，免得之后被新记录覆盖后再也找不回
                os.replace(path, path.with_name(f"{path.name}.broken"))
            except OSError:
                pass

    def _read(self):
        raw = self.path.read_bytes()
        if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("invalid PNG header")
        cells = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if (cells is None or cells.shape != self.cells.shape or cells.dtype != np.uint8
                or np.any((cells != 0) & (cells != 255))):
            raise ValueError("invalid coverage grid")
        return cells

    def changed(self):
        self.version += 1
        if self.save_due is None:
            self.save_due = perf_counter() + SAVE_DELAY

    def mark(self, x, y, radius_px):
        self.mark_segment((x, y), (x, y), radius_px)

    def mark_segment(self, p0, p1, radius_px):
        if math.dist(p0, p1) > MAX_JUMP:
            p0 = p1
        x0, y0 = cell_point(*p0)
        x1, y1 = cell_point(*p1)
        r = max(1, round(radius_px / CELL))
        left, top = max(0, min(x0, x1) - r), max(0, min(y0, y1) - r)
        right, bottom = max(x0, x1) + r + 1, max(y0, y1) + r + 1
        cells = self.cells[top:bottom, left:right]
        stroke = np.zeros(cells.shape, np.uint8)
        start, end = (x0 - left, y0 - top), (x1 - left, y1 - top)
        if start != end:
            cv2.line(stroke, start, end, 255, 2 * r)
        else:
            cv2.circle(stroke, end, r, 255, -1)
        if np.any(stroke > cells):
            cv2.bitwise_or(cells, stroke, dst=cells)
            self.changed()

    def fraction(self, playable):
        total = cv2.countNonZero(playable)
        return cv2.countNonZero(cv2.bitwise_and(self.cells, playable)) / total if total else None

    def reset(self):
        # 用户主动清空：之前没读出来的旧记录也不要了（否则保存时会被合并回来）。
        if cv2.countNonZero(self.cells) or self.unread:
            self.unread = False
            self.cells.fill(0)
            self.changed()

    def save(self):
        if self.save_due is None:
            return
        if self.unread:
            try:
                before = cv2.countNonZero(self.cells)
                np.maximum(self.cells, self._read(), out=self.cells)
                if cv2.countNonZero(self.cells) != before:
                    self.version += 1  # 合并进了旧记录：让桌面/手机的覆盖图刷新
            except FileNotFoundError:
                pass
            except (ValueError, cv2.error):
                logging.warning("扫图记录已损坏，将被覆盖 %s", self.path)
            # 仍是 OSError（读不了）就原样抛出：这次不保存，下次再试，不覆盖原记录。
            self.unread = False
        try:
            ok, png = cv2.imencode(".png", self.cells)
        except cv2.error as error:
            raise OSError("could not encode coverage") from error
        if not ok:
            raise OSError("could not encode coverage")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        out = tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False)
        try:
            with out:
                out.write(png.tobytes())
            fsutil.replace(out.name, self.path)
        finally:
            fsutil.discard(out.name)
        self.save_due = None

    def export(self):
        if cv2.countNonZero(self.cells):
            return base64.b64encode(zlib.compress(np.packbits(self.cells).tobytes())).decode("ascii")
        return None

    def merge(self, encoded):
        if not isinstance(encoded, str) or len(encoded) > PACKED_SIZE * 2:
            return
        try:
            decoder = zlib.decompressobj()
            packed = decoder.decompress(base64.b64decode(encoded, validate=True), PACKED_SIZE + 1)
            if len(packed) != PACKED_SIZE or not decoder.eof or decoder.unused_data:
                return
        except (ValueError, zlib.error):
            return
        cells = np.unpackbits(np.frombuffer(packed, np.uint8)).reshape(self.cells.shape) * 255
        if np.any(cells > self.cells):
            cv2.bitwise_or(self.cells, cells, dst=self.cells)
            self.changed()


def _rgb_tuple(color):
    if isinstance(color, str):
        return ImageColor.getrgb(color)[:3]
    return int(color[0]), int(color[1]), int(color[2])


@lru_cache(maxsize=16)
def _blend_lut(color, alpha):
    lut = np.empty((256, 1, 3), dtype=np.uint8)
    values = np.arange(256, dtype=np.float32)
    inv = 1.0 - alpha
    for channel in range(3):
        lut[:, 0, channel] = np.clip(values * inv + color[channel] * alpha + 0.5, 0, 255).astype(np.uint8)
    return lut


def coverage_mask(cells, center, zoom, width, height, offset=(0, 0), size=None):
    """把已扫格子裁剪到可视范围并平滑放大为二值覆盖遮罩（0/255），空白返回 None。"""
    if cells is None:
        return None
    out_w, out_h = size if size is not None else (width, height)
    if out_w <= 0 or out_h <= 0:
        return None
    step = 1 / (CELL * zoom)
    left = center[0] / CELL + (offset[0] + .5 - width / 2) * step - .5
    top = center[1] / CELL + (offset[1] + .5 - height / 2) * step - .5
    c0 = max(0, math.floor(left) - 4)
    r0 = max(0, math.floor(top) - 4)
    c1 = min(SIDE, math.ceil(left + out_w * step) + 5)
    r1 = min(SIDE, math.ceil(top + out_h * step) + 5)
    if c0 >= c1 or r0 >= r1:
        return None
    sub = cells[r0:r1, c0:c1]
    if not cv2.countNonZero(sub):
        return None
    # 先在可视格子窗口内轻微模糊，再线性放大并取阈值，得到圆润边界（与整图模糊在可视区一致）
    soft = cv2.GaussianBlur(sub, (0, 0), 1.0)
    transform = np.array(((step, 0, left - c0), (0, step, top - r0)), dtype=np.float32)
    mask = cv2.warpAffine(soft, transform, (out_w, out_h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    _, inside = cv2.threshold(mask, 109, 255, cv2.THRESH_BINARY)
    return inside if cv2.countNonZero(inside) else None


def coverage_dirty_box(previous, current, width, height, pad=6):
    """计算前后两帧覆盖遮罩的差异包围盒（外扩 pad 像素覆盖描边与光晕），无变化返回 None。"""
    if previous is None and current is None:
        return None
    if previous is None or current is None:
        ref = current if current is not None else previous
        x, y, w, h = cv2.boundingRect(ref)
    else:
        diff = cv2.bitwise_xor(current, previous)
        x, y, w, h = cv2.boundingRect(diff)
    if w == 0 or h == 0:
        return None
    return max(0, x - pad), max(0, y - pad), min(width, x + w + pad), min(height, y + h + pad)


def compose_coverage_box(dst, terrain, fg, inside, color, box):
    """仅在局部脏区 box 内把底图 + 已扫覆盖（填充/描边/光晕）+ 前景图标层合成为 RGB。"""
    ux0, uy0, ux1, uy1 = box
    bh, bw = terrain.shape[:2]
    out = dst[uy0:uy1, ux0:ux1]
    np.copyto(out, terrain[uy0:uy1, ux0:ux1])
    if inside is not None:
        # 形态学运算外扩 2 像素，确保局部脏区边界的轮廓与整图计算完全一致
        mx0, my0 = max(0, ux0 - 2), max(0, uy0 - 2)
        mx1, my1 = min(bw, ux1 + 2), min(bh, uy1 + 2)
        ins_w = inside[my0:my1, mx0:mx1]
        if cv2.countNonZero(ins_w):
            rgb = _rgb_tuple(color)
            ox0, oy0 = ux0 - mx0, uy0 - my0
            ox1, oy1 = ux1 - mx0, uy1 - my0
            ins = ins_w[oy0:oy1, ox0:ox1]
            if cv2.countNonZero(ins):
                cv2.copyTo(cv2.LUT(out, _blend_lut(rgb, COVERAGE_ALPHA)), ins, out)
            edge_w = cv2.morphologyEx(ins_w, cv2.MORPH_GRADIENT, _KERNEL_3)
            halo_w = cv2.dilate(edge_w, _KERNEL_3)
            edge = edge_w[oy0:oy1, ox0:ox1]
            halo = halo_w[oy0:oy1, ox0:ox1]
            if cv2.countNonZero(halo):
                cv2.copyTo(cv2.LUT(out, _blend_lut(HALO_COLOR, HALO_ALPHA)), halo, out)
            if cv2.countNonZero(edge):
                out[edge != 0] = rgb
    if fg is not None:
        fg_sub = fg[uy0:uy1, ux0:ux1]
        fg_a = fg_sub[..., 3]
        if cv2.countNonZero(fg_a):
            ys, xs = np.nonzero(fg_a)
            a = fg_a[ys, xs, None].astype(np.uint16)
            out[ys, xs] = ((fg_sub[ys, xs, :3].astype(np.uint16) * a
                            + out[ys, xs].astype(np.uint16) * (255 - a) + 127) // 255).astype(np.uint8)


def tint_rgb_array(arr, cells, center, zoom, width, height, offset, color):
    """直接在 RGB numpy 数组上原位绘制已扫覆盖区，避免 PIL crop/paste 拷贝。"""
    h_img, w_img = arr.shape[:2]
    inside = coverage_mask(cells, center, zoom, width, height, offset, (w_img, h_img))
    if inside is None:
        return False
    x, y, w, h = cv2.boundingRect(inside)
    if w == 0 or h == 0:
        return False
    x0, y0 = max(0, x - 4), max(0, y - 4)
    x1, y1 = min(w_img, x + w + 4), min(h_img, y + h + 4)
    sub = arr[y0:y1, x0:x1]
    ins = inside[y0:y1, x0:x1]
    rgb = _rgb_tuple(color)
    cv2.copyTo(cv2.LUT(sub, _blend_lut(rgb, COVERAGE_ALPHA)), ins, sub)
    edge = cv2.morphologyEx(ins, cv2.MORPH_GRADIENT, _KERNEL_3)
    halo = cv2.dilate(edge, _KERNEL_3)
    if cv2.countNonZero(halo):
        cv2.copyTo(cv2.LUT(sub, _blend_lut(HALO_COLOR, HALO_ALPHA)), halo, sub)
    if cv2.countNonZero(edge):
        sub[edge != 0] = rgb
    return True


def tint_image(image, cells, center, zoom, width, height, offset, color):
    """在地图上标出已扫区域：半透明暖色填充 + 带深色描边的亮色轮廓，边缘平滑（不再是方格锯齿）。"""
    inside = coverage_mask(cells, center, zoom, width, height, offset, image.size)
    if inside is None:
        return image
    # 只处理覆盖区所在的那一块（外扩几像素留给描边），避免每帧在整张图上做形态学运算
    x, y, w, h = cv2.boundingRect(inside)
    if w == 0 or h == 0:
        return image
    x0, y0 = max(0, x - 4), max(0, y - 4)
    x1, y1 = min(image.width, x + w + 4), min(image.height, y + h + 4)
    box = (x0, y0, x1, y1)
    ins = inside[y0:y1, x0:x1]
    if image.mode == "RGB":
        rgb = _rgb_tuple(color)
        arr = np.array(image.crop(box), dtype=np.uint8)
        cv2.copyTo(cv2.LUT(arr, _blend_lut(rgb, COVERAGE_ALPHA)), ins, arr)
        edge = cv2.morphologyEx(ins, cv2.MORPH_GRADIENT, _KERNEL_3)
        halo = cv2.dilate(edge, _KERNEL_3)
        if cv2.countNonZero(halo):
            cv2.copyTo(cv2.LUT(arr, _blend_lut(HALO_COLOR, HALO_ALPHA)), halo, arr)
        if cv2.countNonZero(edge):
            arr[edge != 0] = rgb
        image.paste(Image.fromarray(arr, "RGB"), box[:2])
        return image
    region = image.crop(box)
    region.paste(color, (0, 0, *region.size), Image.fromarray((ins * COVERAGE_ALPHA).astype(np.uint8)))
    edge = cv2.morphologyEx(ins, cv2.MORPH_GRADIENT, _KERNEL_3)
    halo = cv2.dilate(edge, _KERNEL_3)
    region.paste(HALO_COLOR, (0, 0, *region.size), Image.fromarray((halo * HALO_ALPHA).astype(np.uint8)))
    region.paste(color, (0, 0, *region.size), Image.fromarray(edge))
    image.paste(region, box[:2])
    return image
