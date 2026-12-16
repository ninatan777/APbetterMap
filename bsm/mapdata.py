"""地图坐标与缓存。"""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import batched
import json
import logging
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from .imageio import atomic_write, imread_any as read_image, imwrite_any

# 可写数据目录：源码运行时是项目根目录；打包成 exe 后是 exe 所在目录（设置、缓存、用户数据都放这里）。
ROOT = (Path(sys.executable).resolve().parent if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[1])
# 只读资源目录（图标等）：打包后在 PyInstaller 的解包目录里。
RESOURCES = Path(getattr(sys, "_MEIPASS", ROOT))
REGIONS = {"xysg": "新芽山谷", "fls": "弗利斯城邦", "xll": "夏露露村"}
SIZE = 8192
# 这些区域的底图来自 B站 Wiki 瓦片（z7，8192² 画布）。
TILE_REGIONS = ("xysg", "fls")
# 这些区域只有一张整图（来自星原档案室 promilia.wiki），放在 8192 画布正中，切成同规格瓦片复用整套流程。
# 值：(文件名, 边长, 画布偏移)。点位坐标：x = lng + 偏移，y = 边长 - lat + 偏移。
NATIVE = {"xll": ("tex_minimap_200000.webp", 2048, 3072)}
# 缓存只保留 1/2 和 1/8 缩小版；全分辨率直接读原始瓦片（界面放大、手机网页、离线工具都这样取）。
LEVELS = (2, 8)


def tile_pixel(x, y, px=0, py=0):
    return ((x + 16) * 256 + px, (y + 16) * 256 + py)


def read_tile(path):
    try:
        return _read_tile(path)
    except OSError:
        return None


@lru_cache(maxsize=256)
def _read_tile(path):
    image = read_image(path)
    if image is None or image.shape != (256, 256, 3) or image.dtype != np.uint8:
        raise OSError(f"无法解码地图瓦片或尺寸不符：{path}")
    return image


def clear_tiles():
    _read_tile.cache_clear()


def tile_paths(root, region):
    return [(x, y, path) for x, y, path, _ in _tile_entries(root, region)]


def _tile_entries(root, region, failures=None):
    directory = root / "tiles" / region
    result = []
    try:
        entries = os.scandir(directory)
    except FileNotFoundError:
        return result
    with entries:
        for entry in sorted(entries, key=lambda entry: entry.name):
            path = directory / entry.name
            if path.suffix.lower() != ".png":
                continue
            try:
                x, y = map(int, path.stem.split("_"))
            except ValueError:
                continue
            if -16 <= x < 16 and -16 <= y < 16:
                for attempt in range(2):
                    try:
                        if entry.is_file():
                            result.append((x, y, path, entry.stat()))
                        break
                    except OSError:
                        if attempt == 1 and failures is not None:
                            failures.append(path)
    return result


def cache_paths(cache, region, factor):
    stem = f"{region}_z7" + (f"_d{factor}" if factor > 1 else "")
    return cache / f"{stem}.png", cache / f"{stem}_mask.png"


def ensure_native_tiles(root=ROOT / "maps", regions=None):
    """把整图区域切成 256 像素瓦片（maps/tiles/<区域>/x_y.png），已切好且比原图新就跳过。"""
    for region, (name, size, offset) in NATIVE.items():
        if regions is not None and region not in regions:
            continue
        source = root / "native" / name
        if not source.is_file():
            continue
        target = root / "tiles" / region
        first = offset // 256 - 16
        count = size // 256
        names = [target / f"{first + i}_{first + j}.png" for j in range(count) for i in range(count)]
        mtime = source.stat().st_mtime_ns
        if all(n.is_file() and n.stat().st_mtime_ns >= mtime
               and (tile := read_image(n)) is not None and tile.shape == (256, 256, 3)
               for n in names):
            continue
        (root / "cache" / f"{region}.json").unlink(missing_ok=True)
        image = read_image(source, cv2.IMREAD_UNCHANGED)
        if (image is None or image.shape[:2] != (size, size) or image.dtype != np.uint8
                or (image.ndim != 2 and image.shape[2] not in (3, 4))):
            raise OSError(f"无法解码原始地图或尺寸不符：{source}")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 4:  # 透明处铺深色底
            alpha = image[:, :, 3:4].astype(np.float32) / 255
            image = (image[:, :, :3] * alpha + 24 * (1 - alpha)).astype(np.uint8)
        target.mkdir(parents=True, exist_ok=True)
        for j in range(count):
            for i in range(count):
                tile = image[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256]
                imwrite_any(target / f"{first + i}_{first + j}.png", tile)
        clear_tiles()


def _drop_full_resolution(cache, region):
    """旧版本生成过全分辨率缓存（每张约 100 MB），现在不再使用，顺手删掉。"""
    for path in cache_paths(cache, region, 1):
        path.unlink(missing_ok=True)


LOCKED = object()


def _read_stamp(path, retries=4, sleep=time.sleep):
    """不存在返回 None；被杀毒软件等短暂占用时重试，仍读不了返回 LOCKED。"""
    for attempt in range(retries):
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError:
            if attempt == retries - 1:
                return LOCKED
            sleep(.05 * 2**attempt)


def build_maps(root=ROOT / "maps", status=None, regions=None):
    regions = tuple(regions or REGIONS)
    ensure_native_tiles(root, regions)
    cache = root / "cache"
    available = []
    for region in regions:
        failures = []
        tiles = _tile_entries(root, region, failures)
        stamp = cache / f"{region}.json"
        if not tiles:
            if failures:
                stamp.unlink(missing_ok=True)
            continue
        signature = json.dumps([(p.name, st.st_size, st.st_mtime_ns) for _, _, p, st in tiles]).encode("utf-8")
        current = _read_stamp(stamp)
        # 读不了标记文件但缓存图都在：先用现有缓存（下次启动再核对），别重建时又撞上同一个锁。
        if (not failures and (current == signature or current is LOCKED)
                and all(p.is_file() for d in LEVELS for p in cache_paths(cache, region, d))):
            if current is LOCKED:
                logging.warning("地图缓存标记暂时读不了，先用现有缓存：%s", region)
            _drop_full_resolution(cache, region)
            available.append(region)
            continue
        if status:
            status("正在生成地图缓存")
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise OSError(f"无法创建地图缓存目录 {cache}（{error}）") from error
        stamp.unlink(missing_ok=True)
        canvas = np.zeros((SIZE, SIZE, 3), np.uint8)
        coverage = np.zeros((SIZE, SIZE), np.uint8)
        complete = not failures
        with ThreadPoolExecutor(max_workers=4) as pool:
            for batch in batched(tiles, 64):
                images = pool.map(read_build_tile, (path for _, _, path, _ in batch))
                for (x, y, _, _), tile in zip(batch, images):
                    if tile is None or tile.shape != (256, 256, 3):
                        complete = False
                        continue
                    left, top = tile_pixel(x, y)
                    canvas[top:top+256, left:left+256] = tile
                    coverage[top:top+256, left:left+256] = 255
        if not cv2.countNonZero(coverage):
            raise OSError(f"{REGIONS.get(region, region)}的 {len(tiles)} 张瓦片均无法解码（{root / 'tiles' / region}）")
        for factor in LEVELS:
            for array, path in zip((canvas, coverage), cache_paths(cache, region, factor)):
                level = cv2.resize(array, (SIZE // factor, SIZE // factor), interpolation=cv2.INTER_AREA)
                try:
                    imwrite_any(path, level, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                except OSError as error:
                    raise OSError(f"无法写入地图缓存 {path}（{error}）") from error
        del canvas, coverage, array, level
        _drop_full_resolution(cache, region)
        if complete:
            atomic_write(stamp, signature)
        available.append(region)
    return available


def read_build_tile(path):
    for _ in range(2):
        try:
            tile = read_image(path)
        except (OSError, cv2.error):
            continue
        if tile is not None and tile.shape == (256, 256, 3):
            return tile
    return None


class MapData:
    def __init__(self, region, cache=ROOT / "maps" / "cache"):
        self.region = region
        self.cache = cache
        self.tiles = cache.parent / "tiles" / region
        try:
            self._load_cache()
        except OSError:
            (cache / f"{region}.json").unlink(missing_ok=True)
            build_maps(cache.parent, regions=[region])
            self._load_cache()

    def _load_cache(self):
        self.display = {}
        self.levels = {}
        for factor in LEVELS:
            image, mask = cache_paths(self.cache, self.region, factor)
            size = SIZE // factor
            bgr = read_image(image, cv2.IMREAD_UNCHANGED)
            if bgr is None or bgr.shape != (size, size, 3) or bgr.dtype != np.uint8:
                raise OSError(f"无法解码地图缓存：{image}")
            coverage = read_image(mask, cv2.IMREAD_UNCHANGED)
            if (coverage is None or coverage.shape != (size, size)
                    or coverage.dtype != np.uint8):
                raise OSError(f"无法解码地图遮罩缓存：{mask}")
            self.display[factor] = bgr
            x, y, w, h = cv2.boundingRect(coverage)
            self.levels[factor] = (bgr[y:y+h, x:x+w], coverage[y:y+h, x:x+w], x, y)

    @property
    def image(self):
        """整张全分辨率画布（约 200 MB），只给离线测试和工具用；运行时请用 original_crop 取局部。"""
        return self.original_crop(0, 0, SIZE, SIZE)

    def original_crop(self, left, top, right, bottom):
        crop = np.empty((bottom-top, right-left, 3), np.uint8)
        for ty in range(top//256, (bottom-1)//256+1):
            y = ty*256
            y1, y2 = max(top, y), min(bottom, y+256)
            for tx in range(left//256, (right-1)//256+1):
                x = tx*256
                x1, x2 = max(left, x), min(right, x+256)
                tile = read_tile(self.tiles / f"{tx-16}_{ty-16}.png")
                if tile is None:
                    fallback = self.display[2][y//2:y//2+128, x//2:x//2+128]
                    tile = cv2.resize(fallback, (256, 256), interpolation=cv2.INTER_LINEAR)
                crop[y1-top:y2-top, x1-left:x2-left] = tile[y1-y:y2-y, x1-x:x2-x]
        return crop
