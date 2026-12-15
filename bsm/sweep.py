"""Daily sweep coverage and special catch records."""
from datetime import datetime, timedelta
from functools import lru_cache
import logging
import math
from pathlib import Path
import re
from threading import Lock, Thread
from time import perf_counter, sleep
import uuid

import cv2
import numpy as np

from .explore import CELL, ExploreGrid, cell_point, playable_mask, scan_radius
from .imageio import imwrite_any
from .mapdata import ROOT, SIZE
from .render import METERS_PER_PIXEL, PALETTES, spawn_overlay_png
from .store import BEIJING, DEFAULT_FOOT_RADIUS, DEFAULT_MOUNT_RADIUS, _clean_sweep, accepted_game_day

SPAWN_RANGE_METERS = 40
SWEEP_RADIUS_METERS = DEFAULT_MOUNT_RADIUS
SWEEP_FOOT_RADIUS_METERS = DEFAULT_FOOT_RADIUS
FIX_GAP_SECONDS = 2
MAX_SWEEP_SPEED = 60  # 米/秒，给骑乘、加速和定位波动留余量
SWEEP_FIX_TOLERANCE = 5  # 米
VERSION_INTERVAL_SECONDS = 0.25
MASK_SCALE = 4
MASK_SIZE = SIZE // MASK_SCALE
RESET_HOUR_BEIJING = 4

KIBO_CATEGORIES = frozenset({"可捕捉奇波", "奇波候选出生位置"})
BOSS_CATEGORIES = frozenset({"地区首领"})
EGG_CATEGORIES = frozenset({"奇波蛋", "奇波蛋刷新候选"})
TARGET_CATEGORIES = KIBO_CATEGORIES | BOSS_CATEGORIES


@lru_cache(maxsize=6)
def spawn_mask(region, index):
    """Use the unfiltered POI index as the revision of the source file."""
    mask = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
    if region in METERS_PER_PIXEL:
        shift = 8
        unit = (1 << shift) / MASK_SCALE
        radius = round(radius_px(region, SPAWN_RANGE_METERS) * unit)
        for point in index.points:
            if point.category in KIBO_CATEGORIES:
                cv2.circle(mask, (round(point.x * unit), round(point.y * unit)),
                           radius, 255, -1, shift=shift)
    mask.setflags(write=False)
    return mask


@lru_cache(maxsize=6)
def spawn_layer(region, index):
    mask = spawn_mask(region, index)
    return mask, {theme: spawn_overlay_png(mask, theme) for theme in PALETTES}


@lru_cache(maxsize=6)
def playable_area(region, index):
    return playable_mask(index.points, scan_radius(region))


def sweep_day_key(now=None):
    """按北京时间凌晨 04:00 切分每日刷奇波周期。"""
    dt = now if now is not None else datetime.now(BEIJING)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=BEIJING)
    else:
        dt = dt.astimezone(BEIJING)
    return (dt - timedelta(hours=RESET_HOUR_BEIJING)).strftime("%Y-%m-%d")


def _time_text(now=None):
    dt = now if now is not None else datetime.now(BEIJING)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=BEIJING)
    else:
        dt = dt.astimezone(BEIJING)
    return dt.strftime("%H:%M:%S")


def radius_px(region, radius_m=SWEEP_RADIUS_METERS):
    """返回指定区域对应半径（默认 100 米）的地图像素半径。"""
    return float(radius_m) / METERS_PER_PIXEL[region]


def _safe_stem(label):
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", str(label or "")).strip("._")
    return cleaned[:24] or "special"


def save_catch_image(frame_bgr, day, catch_id, region, label="", root=None, existing_rel=""):
    """保存特殊奇波结算截图（JPEG，支持中文路径），返回相对软件根目录的路径。"""
    if frame_bgr is None or frame_bgr.size == 0:
        return existing_rel or ""
    base = Path(root) if root is not None else ROOT
    catches_root = (base / "data" / "catches").resolve()
    target = catch_image_path(existing_rel, base)
    if target is None:
        safe_day = re.sub(r"[^0-9\-]+", "", str(day or "")) or sweep_day_key()
        safe_reg = re.sub(r"[^A-Za-z0-9_]+", "", str(region or "")) or "map"
        stamp = _time_text().replace(":", "")
        fname = f"{stamp}_{safe_reg}_{_safe_stem(label)}_{re.sub('[^A-Za-z0-9_-]', '', str(catch_id))[:40]}.jpg"
        target = catches_root / safe_day / fname
    target.parent.mkdir(parents=True, exist_ok=True)
    imwrite_any(target, frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    schedule_catch_prune(catches_root, target)
    return target.relative_to(base.resolve()).as_posix()


_PRUNE_LOCK = Lock()
_PRUNE_DUE = {}
_PRUNE_PENDING = {}


def schedule_catch_prune(catches_root, newest):
    with _PRUNE_LOCK:
        running = catches_root in _PRUNE_PENDING
        _PRUNE_PENDING[catches_root] = newest
        if running:
            return

    def run():
        while True:
            with _PRUNE_LOCK:
                remaining = _PRUNE_DUE.get(catches_root, 0) - perf_counter()
            if remaining > 0:
                sleep(remaining)
            with _PRUNE_LOCK:
                target = _PRUNE_PENDING[catches_root]
                _PRUNE_PENDING[catches_root] = None
            try:
                prune_catch_images(catches_root, target)
            except OSError:
                logging.warning("清理抓捕截图失败", exc_info=True)
            with _PRUNE_LOCK:
                _PRUNE_DUE[catches_root] = perf_counter() + 60
                if _PRUNE_PENDING[catches_root] is None:
                    del _PRUNE_PENDING[catches_root]
                    return

    Thread(target=run, daemon=True, name="清理抓捕截图").start()


def prune_catch_images(catches_root, newest, limit=500):
    catches_root, newest = catches_root.resolve(), newest.resolve()
    images = []
    for path in catches_root.glob("*/*.jpg"):
        try:
            images.append((path != newest, -path.stat().st_mtime_ns, path))
        except OSError:
            continue
    for _, timestamp, path in sorted(images)[limit:]:
        try:
            if path.resolve().is_relative_to(catches_root) and path.stat().st_mtime_ns == -timestamp:
                path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        except OSError:
            logging.warning("无法清理旧抓捕截图：%s", path)



def catch_image_path(rel_path, root=None):
    if not rel_path:
        return None
    base = Path(root) if root is not None else ROOT
    catches_root = (base / "data" / "catches").resolve()
    try:
        target = (base / rel_path).resolve()
    except (OSError, ValueError):
        return None
    return target if catches_root in target.parents and target.suffix == ".jpg" else None


def delete_catch_image(rel_path, root=None):
    target = catch_image_path(rel_path, root)
    if target is None:
        return False
    try:
        target.unlink(missing_ok=True)
        return True
    except OSError:
        return False


class SweepTracker:
    """Daily yellow explore coverage and special catch records."""

    def __init__(self, enabled=True, visible=True, day=None, catches=None,
                 mount_radius=SWEEP_RADIUS_METERS, foot_radius=SWEEP_FOOT_RADIUS_METERS,
                 store=None):
        self.enabled = enabled
        self.visible = visible
        self.mount_radius = mount_radius
        self.foot_radius = foot_radius
        self.day = day or sweep_day_key()
        self.catches = [dict(entry) for entry in catches] if isinstance(catches, list) else []
        self.store = store
        self.grids = store.explored if store else {}
        self.version = 0
        self._area_cache = {}
        self._last_fix = None
        self._last_version_mono = -math.inf
        self._pending_coverage = False
        self._dirty_bounds = {}
        self._cleared_today = {}

    @classmethod
    def from_data(cls, raw, now=None, *, store=None):
        raw = _clean_sweep(raw)
        day = max(raw["day"], store.data["explore_day"] if store is not None else "")
        tracker = cls(enabled=raw["enabled"], visible=raw["visible"], day=day or sweep_day_key(now),
                      catches=raw["catches"], mount_radius=raw["mount_radius"],
                      foot_radius=raw["foot_radius"], store=store)
        tracker.ensure_fresh_day(now)
        return tracker

    def to_data(self):
        return dict(enabled=self.enabled, visible=self.visible, day=self.day,
                    mount_radius=self.mount_radius, foot_radius=self.foot_radius,
                    catches=[dict(entry) for entry in self.catches])

    def grid(self, region):
        if self.store is not None:
            return self.store.explore_grid(region)
        if region not in self.grids:
            self.grids[region] = ExploreGrid()
        return self.grids[region]

    def ensure_fresh_day(self, now=None):
        last = max(self.day, self.store.data["explore_day"] if self.store is not None else "")
        today = accepted_game_day(last, sweep_day_key(now))
        store_changed = self.store is not None and self.store.ensure_explore_day(today)
        if today == self.day and not store_changed:
            return False
        self.day = today
        if self.store is None:
            for grid in self.grids.values():
                grid.reset()
        self._cleared_today.clear()
        self._last_fix = None
        self._last_version_mono = -math.inf
        self._pending_coverage = False
        self._dirty_bounds.clear()
        self.version += 1
        return True

    def break_segment(self):
        self._last_fix = None

    def set_enabled(self, value):
        if value != self.enabled:
            self.enabled = value
            self._last_fix = None
            self.version += 1

    def set_visible(self, value):
        if value != self.visible:
            self.visible = value
            self.version += 1

    def flush_coverage(self, mono=None):
        t = perf_counter() if mono is None else mono
        if not self._pending_coverage or t - self._last_version_mono < VERSION_INTERVAL_SECONDS:
            return False
        self._pending_coverage = False
        self._last_version_mono = t
        self.version += 1
        return True

    def record(self, region, x, y, now=None, mono=None, *, mounted=False):
        reset = self.ensure_fresh_day(now)
        if not self.enabled or region not in METERS_PER_PIXEL:
            self._last_fix = None
            return reset
        t = perf_counter() if mono is None else mono
        grid = self.grid(region)
        point = x, y
        last = self._last_fix
        previous = point
        if last and last[0] == region:
            elapsed = t - last[2]
            distance = math.dist(last[1], point) * METERS_PER_PIXEL[region]
            if 0 <= elapsed <= FIX_GAP_SECONDS and distance <= MAX_SWEEP_SPEED * elapsed + SWEEP_FIX_TOLERANCE:
                previous = last[1]
        radius = scan_radius(region, self.mount_radius if mounted else self.foot_radius)
        version = grid.version
        grid.mark_segment(previous, point, radius)
        self._last_fix = region, point, t
        if grid.version != version:
            self._pending_coverage = True
            pad = radius + CELL * 5
            x0, y0 = min(previous[0], point[0]) - pad, min(previous[1], point[1]) - pad
            x1, y1 = max(previous[0], point[0]) + pad, max(previous[1], point[1]) + pad
            existing = self._dirty_bounds.get(region)
            if existing is None:
                self._dirty_bounds[region] = (x0, y0, x1, y1)
            else:
                self._dirty_bounds[region] = (min(existing[0], x0), min(existing[1], y0),
                                              max(existing[2], x1), max(existing[3], y1))
        return self.flush_coverage(t) or reset

    def consume_dirty_bounds(self, region):
        return self._dirty_bounds.pop(region, None)

    def can_undo_clear(self, region):
        return (region, self.day) in self._cleared_today

    def clear(self, region):
        grid = self.grid(region)
        encoded = grid.export()
        if not encoded:
            return False
        self._cleared_today[region, self.day] = encoded
        grid.reset()
        self._last_fix = None
        self._dirty_bounds.pop(region, None)
        self.version += 1
        return True

    def undo_clear(self, region):
        if not self.can_undo_clear(region):
            return False
        self.grid(region).merge(self._cleared_today.pop((region, self.day)))
        self._dirty_bounds.pop(region, None)
        self.version += 1
        return True

    def add_catch(self, region, x, y, name="", prefix="", shiny=False, source="auto", image="", now=None, catch_id=None):
        self.ensure_fresh_day(now)
        entry = {
            "id": catch_id or uuid.uuid4().hex[:12],
            "day": self.day,
            "time": _time_text(now),
            "region": region,
            "x": round(min(float(SIZE), max(0.0, float(x))), 1),
            "y": round(min(float(SIZE), max(0.0, float(y))), 1),
            "name": str(name or "")[:40],
            "prefix": prefix if prefix in ("", "异色", "星彩") else "",
            "shiny": bool(shiny),
            "source": source if source in ("auto", "manual") else "auto",
            "image": str(image or "")[:200],
        }
        self.catches.append(entry)
        self.version += 1
        return entry

    def update_catch(self, catch_id, *, name=None, prefix=None, shiny=None, image=None):
        for entry in self.catches:
            if entry["id"] != catch_id:
                continue
            changed = False
            if name and not entry["name"]:
                entry["name"] = str(name)[:40]
                changed = True
            if prefix in ("异色", "星彩") and entry["prefix"] != prefix:
                entry["prefix"] = prefix
                changed = True
            if shiny and not entry["shiny"]:
                entry["shiny"] = True
                changed = True
            if image and entry.get("image") != str(image)[:200]:
                entry["image"] = str(image)[:200]
                changed = True
            if changed:
                self.version += 1
            return changed
        return False

    def today_catches(self):
        return [entry for entry in self.catches if entry.get("day", self.day) == self.day]

    def undo_catch(self):
        for i in range(len(self.catches) - 1, -1, -1):
            if self.catches[i].get("day", self.day) == self.day:
                self.version += 1
                return self.catches.pop(i)
        return None

    def catch_summary(self):
        catches = self.today_catches()
        return {
            "total": len(catches),
            "shiny": sum(1 for c in catches if c.get("shiny")),
            "star": sum(1 for c in catches if c.get("prefix") == "星彩"),
            "variant": sum(1 for c in catches if c.get("prefix") == "异色"),
        }

    def area_fraction(self, region, index):
        if index is None or region not in METERS_PER_PIXEL:
            return None
        key = self.version, index
        cached = self._area_cache.get(region)
        if cached is None or cached[0] != key:
            cached = key, self.grid(region).fraction(playable_area(region, index))
            self._area_cache[region] = cached
        return cached[1]

    def stats(self, region, points, origin=None):
        cells = self.grid(region).cells
        kc = kt = bc = bt = ec = et = 0
        uncovered = []
        for p in points:
            cat = p.category
            in_kibo = cat in KIBO_CATEGORIES
            in_boss = cat in BOSS_CATEGORIES
            in_egg = cat in EGG_CATEGORIES
            if not (in_kibo or in_boss or in_egg):
                continue
            mx, my = cell_point(p.x, p.y)
            covered = bool(cells[my, mx])
            if in_kibo:
                kt += 1
                if covered:
                    kc += 1
            elif in_boss:
                bt += 1
                if covered:
                    bc += 1
            elif in_egg:
                et += 1
                if covered:
                    ec += 1
            if (in_kibo or in_boss) and not covered:
                uncovered.append(p)
        if origin is not None:
            ox, oy = origin
            uncovered.sort(key=lambda p: (math.hypot(p.x - ox, p.y - oy), p.category != "地区首领", p.category, p.id))
        else:
            uncovered.sort(key=lambda p: (p.category != "地区首领", p.category, p.id))
        return {
            "kibo": (kc, kt),
            "boss": (bc, bt),
            "egg": (ec, et),
            "uncovered": uncovered,
        }
