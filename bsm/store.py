"""本地用户数据：原子保存、自动备份、损坏恢复、字段校验，以及进度导出 / 导入。"""
from copy import copy, deepcopy
from datetime import date, datetime, timedelta, timezone
import base64
import binascii
import json
import logging
import math
import os
import re
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from time import sleep
from urllib.parse import urlsplit
import uuid
import zlib

from . import fsutil
from .mapdata import REGIONS, ROOT, SIZE
from .explore import DEFAULT_SCAN_METERS, PACKED_SIZE, ExploreGrid, clamp_scan_meters
from .regions import _asset_root
from .hotkey import DEFAULT_DONE_KEY, DEFAULT_OVERLAY_KEY, parse_hotkey

BEIJING = timezone(timedelta(hours=8))
EXPORT_KIND = "APbetterMap-progress"
PROGRESS_KEYS = ("done", "markers", "drawings")


def beijing_now():
    return datetime.now(BEIJING).isoformat(timespec="seconds")


def _stamp():
    return datetime.now(BEIJING).strftime("%Y%m%d-%H%M%S")


def overlay_defaults():
    return {"enabled": False, "x": .025, "y": .32, "w": 0, "h": 0,
            "opacity": .85, "zoom": .5, "exclude_capture": False, "hotkey_footer": False,
            "hide_when_unreadable": True,
            "hotkey": DEFAULT_OVERLAY_KEY, "done_hotkey": DEFAULT_DONE_KEY}


def clamp_sweep_radius(value, default):
    return clamp_scan_meters(value, default)


DEFAULT_MOUNT_RADIUS = DEFAULT_SCAN_METERS
DEFAULT_FOOT_RADIUS = 35


def sweep_defaults():
    return dict(enabled=True, visible=True, day="", catches=[],
                mount_radius=DEFAULT_MOUNT_RADIUS, foot_radius=DEFAULT_FOOT_RADIUS)


REGION_LAYER_KEYS = ("region_borders", "region_names", "region_outer")
MAIN_OPACITY_MIN, MAIN_OPACITY_MAX, MAIN_OPACITY_STEP = 40, 100, 10


def clamp_main_opacity(value):
    if not _number(value):
        return MAIN_OPACITY_MAX
    value = min(MAIN_OPACITY_MAX, max(MAIN_OPACITY_MIN, value))
    return round(value / MAIN_OPACITY_STEP) * MAIN_OPACITY_STEP


def defaults():
    return {"done": {}, "hidden": {}, "markers": {}, "filters": {}, "auto_done": True,
            "special_kibo": True, "special_kibo_sound": True, "show_spawn_range": False,
            **dict.fromkeys(REGION_LAYER_KEYS, True),
            "collapsed": False, "hide_done": False, "theme": "dark", "game_icons": True,
            "lan": {"enabled": False, "port": 8765}, "overlay": overlay_defaults(),
            "main_topmost": False, "main_opacity": MAIN_OPACITY_MAX, "game_window": None,
            "dismissed_announcement_version": "",
            "sweep": sweep_defaults(), "explore_day": "", "explored": {},
            # 每张地图分别记住缩放：{"main": {区域: 缩放}, "overlay": {区域: 缩放}}
            "zooms": {"main": {}, "overlay": {}},
            # 玩家自己在地图上画的线（跟跑路线）：{区域: [{"id", "color", "points": [[x, y], ...]}]}
            "drawings": {}, "shown_presets": {},
            # 玩家保存的路线：{区域: [{"id", "name", "region", "created", "strokes"}]}；shown_saved 记录哪些叠加显示
            "saved_routes": {}, "shown_saved": {},
            # 自定义提示音：空 = 系统默认提示音；否则是 data/sounds 里的 WAV 文件名
            "alert_sound": "",
            # 新手提示看完或跳过后不再自动弹出
            "onboarding_done": False}


def _number(value):
    return ((type(value) is float and math.isfinite(value))
            or (type(value) is int and value.bit_length() <= 1023))


def _clean_done(raw):
    if not isinstance(raw, dict):
        return {}
    return {region: sorted({str(i) for i in ids if isinstance(i, (str, int)) and not isinstance(i, bool)})
            for region, ids in raw.items() if isinstance(region, str) and isinstance(ids, list)}


def _clean_markers(raw):
    if not isinstance(raw, dict):
        return {}
    result = {}
    for region, entries in raw.items():
        if not isinstance(region, str) or not isinstance(entries, list):
            continue
        kept = []
        for entry in entries:
            if (isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"]
                    and isinstance(entry.get("name"), str) and _number(entry.get("x")) and _number(entry.get("y"))):
                kept.append({"id": entry["id"], "name": entry["name"][:60], "x": entry["x"], "y": entry["y"]})
            else:
                logging.warning("忽略区域 %s 的无效标记", region)
        result[region] = kept
    return result


DRAW_COLORS = ("#F2C46D", "#FF5A5F", "#38D9F5", "#7CFC8A", "#FFFFFF")
MAX_STROKES, MAX_POINTS = 300, 3000
ROUTE_LIMIT_NOTICE = f"本图路线已满 {MAX_STROKES} 条，请先删除一些"
ROUTE_APP, ROUTE_KIND, ROUTE_VERSION = "APbetterMap", "route", 2
ROUTE_EXTENSION = ".apbroute.json"
ROUTE_FILE_LIMIT = 2 * 1024 * 1024
STROKE_ID_LIMIT = 40
ROUTE_LABEL_LIMIT = 8
ROUTE_TEXT_LIMITS = {"name": 100, "author": 100, "description": 1000}
ROUTE_SOURCE_LIMIT = 2048
SHARE_PREFIX = "APBR1:"
SHARE_LIMIT = 950
SHARE_EPSILONS = (0, 2, 4, 8, 12, 16, 24, 32)  # 画布像素；32 ≈ 地图宽度 0.4%
ROUTE_COLOR = re.compile(r"#[0-9a-fA-F]{6}")
SURROGATE = re.compile(r"[\ud800-\udfff]")


def _clean_drawings(raw, *, strict=False, route_colors=False):
    if not isinstance(raw, dict):
        if strict:
            raise ValueError("路线数据格式不正确")
        return {}
    result = {}
    for region, strokes in raw.items():
        if not isinstance(region, str) or not isinstance(strokes, list):
            if strict:
                raise ValueError("路线数据格式不正确")
            continue
        if strict and (region not in REGIONS or len(strokes) > MAX_STROKES):
            raise ValueError("地图无效或路线条数超出上限")
        kept = []
        for stroke in strokes:
            if (not isinstance(stroke, dict) or not isinstance(stroke.get("id"), str)
                    or not stroke["id"] or not isinstance(stroke.get("points"), list)):
                if strict:
                    raise ValueError("路线格式不正确")
                logging.warning("忽略区域 %s 的无效路线", region)
                continue
            if strict and (len(stroke["id"]) > STROKE_ID_LIMIT
                           or re.search(r"[\ud800-\udfff]", stroke["id"])
                           or not 2 <= len(stroke["points"]) <= MAX_POINTS
                           or any(not isinstance(pt, list) or len(pt) != 2
                                  or any(not _number(v) or not 0 <= v <= SIZE for v in pt)
                                  for pt in stroke["points"])):
                raise ValueError("路线编号或坐标无效，或点数超出上限")
            points = [[float(min(SIZE, max(0, x))), float(min(SIZE, max(0, y)))]
                      for x, y in (pt for pt in stroke["points"][:MAX_POINTS]
                                   if isinstance(pt, (list, tuple)) and len(pt) == 2
                                   and _number(pt[0]) and _number(pt[1]))]
            if len(points) >= 2:
                color = stroke.get("color")
                valid_hex = isinstance(color, str) and ROUTE_COLOR.fullmatch(color)
                if route_colors and not valid_hex:
                    raise ValueError("路线颜色无效")
                if not valid_hex or (strict and not route_colors and color not in DRAW_COLORS):
                    color = DRAW_COLORS[0]
                clean = {"id": stroke["id"][:STROKE_ID_LIMIT], "color": color, "points": points}
                if label := _route_text(stroke.get("label"), ROUTE_LABEL_LIMIT):
                    clean["label"] = label
                kept.append(clean)
            else:
                logging.warning("忽略区域 %s 的无效路线", region)
        result[region] = kept
    return result


def _route_text(value, limit):
    return SURROGATE.sub("", value[:limit]).strip() if isinstance(value, str) else ""


def validate_route(raw):
    if (not isinstance(raw, dict) or raw.get("app") != ROUTE_APP or raw.get("kind") != ROUTE_KIND
            or type(raw.get("version")) is not int or raw["version"] not in (1, ROUTE_VERSION)
            or not isinstance(raw.get("region"), str)):
        raise ValueError("路线文件的格式或版本不支持")
    region = raw["region"]
    strokes = _clean_drawings({region: raw.get("strokes")}, strict=True,
                              route_colors=raw["version"] == ROUTE_VERSION)[region]
    route = {"app": ROUTE_APP, "kind": ROUTE_KIND, "version": raw["version"],
             "region": region, "strokes": strokes}
    if raw["version"] == ROUTE_VERSION:
        for key, limit in ROUTE_TEXT_LIMITS.items():
            if value := _route_text(raw.get(key), limit):
                route[key] = value
        source = raw.get("source", "")
        if source != "":
            if (not isinstance(source, str) or len(source) > ROUTE_SOURCE_LIMIT or SURROGATE.search(source)
                    or any(ch.isspace() or ord(ch) < 32 for ch in source) or "\\" in source):
                raise ValueError("路线来源须为 HTTPS 链接")
            url = urlsplit(source)
            if url.scheme != "https" or not url.hostname or url.username is not None:
                raise ValueError("路线来源须为 HTTPS 链接")
            route["source"] = source
    return route


def _read_route_bytes(path, limit):
    with Path(path).open("rb") as file:
        content = file.read(limit + 1)
    if len(content) > limit:
        raise ValueError("路线文件超过大小上限")
    return content


def _read_route_json(path):
    content = _read_route_bytes(path, ROUTE_FILE_LIMIT)
    try:
        return json.loads(content.decode("utf-8-sig"))
    except (ValueError, RecursionError) as error:
        raise ValueError("文件不是有效的 UTF-8 JSON") from error


def read_route_file(path):
    if Path(path).suffix.lower() == ".txt":
        return decode_share_code(_read_route_bytes(path, ROUTE_FILE_LIMIT).decode("utf-8-sig"))
    raw = _read_route_json(path)
    if isinstance(raw, dict) and raw.get("kind") == EXPORT_KIND and type(raw.get("version")) is int and raw["version"] == 1:
        return _clean_drawings(raw.get("drawings", {}), strict=True)
    route = validate_route(raw)
    return {route["region"]: route["strokes"]}


def _route_payload(region, strokes, metadata):
    return validate_route(dict(metadata, app=ROUTE_APP, kind=ROUTE_KIND,
                               version=ROUTE_VERSION, region=region, strokes=strokes))


def _route_json(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def write_route_file(path, region, strokes, **metadata):
    route = _route_payload(region, strokes, metadata)
    route.setdefault("name", "")
    route.setdefault("author", "")
    content = _route_json(route)
    if len(content) > ROUTE_FILE_LIMIT:
        raise ValueError("路线文件超过 2 MB")
    Path(path).write_bytes(content)


def load_route_presets(asset_root=None):
    directory = (Path(asset_root) if asset_root is not None else _asset_root()) / "routes"
    presets = {}
    for path in sorted(directory.glob(f"*{ROUTE_EXTENSION}")):
        try:
            route = validate_route(_read_route_json(path))
            if route["version"] != ROUTE_VERSION or not route.get("name") or not route.get("author"):
                raise ValueError("预设路线需要 v2 格式、名称和作者")
        except (OSError, ValueError) as error:
            logging.warning("跳过预设路线 %s：%s", path.name, error)
            continue
        presets[path.name[:-len(ROUTE_EXTENSION)]] = route
    return presets


def shown_route_presets(presets, data, region):
    return tuple(presets[pid] for pid in data.get("shown_presets", {}).get(region, ())
                 if pid in presets and presets[pid]["region"] == region)


def toggle_route_preset(data, region, preset_id):
    visible = data["shown_presets"].setdefault(region, [])
    if preset_id in visible:
        visible.remove(preset_id)
    else:
        visible.append(preset_id)


def copy_preset_strokes(current, preset):
    strokes = preset["strokes"]
    count = max(0, MAX_STROKES - len(current))
    return [dict(stroke, id=uuid.uuid4().hex, points=[list(pt) for pt in stroke["points"]])
            for stroke in strokes[:count]]


def _simplify_route_points(points, epsilon):
    if not epsilon or len(points) < 3:
        return points
    keep = {0, len(points) - 1}
    pending = [(0, len(points) - 1)]
    while pending:
        start, end = pending.pop()
        x, y = points[start]
        dx, dy = points[end][0] - x, points[end][1] - y
        length = dx * dx + dy * dy
        farthest, distance = None, epsilon * epsilon
        for index in range(start + 1, end):
            px, py = points[index][0] - x, points[index][1] - y
            t = max(0, min(1, (px * dx + py * dy) / length)) if length else 0
            error = (px - t * dx) ** 2 + (py - t * dy) ** 2
            if error > distance:
                farthest, distance = index, error
        if farthest is not None:
            keep.add(farthest)
            pending.extend(((start, farthest), (farthest, end)))
    return [points[index] for index in sorted(keep)]


def _delta_points(points):
    x = y = 0
    deltas = []
    for nx, ny in points:
        deltas.append([nx - x, ny - y])
        x, y = nx, ny
    return deltas


def encode_share_code(region, strokes, **metadata):
    route = _route_payload(region, strokes, metadata)
    # 分享码不带笔画 id（每条 32 字符），导入时按内容生成稳定 id。
    rounded = [{key: value for key, value in stroke.items() if key != "id"}
               | {"points": [(round(x), round(y)) for x, y in stroke["points"]]}
               for stroke in route["strokes"]]
    for epsilon in SHARE_EPSILONS:
        route["strokes"] = [dict(stroke, points=_delta_points(_simplify_route_points(stroke["points"], epsilon)))
                            for stroke in rounded]
        content = _route_json(route)
        if len(content) > ROUTE_FILE_LIMIT:
            continue
        packed = zlib.compress(content, level=9)
        code = SHARE_PREFIX + base64.urlsafe_b64encode(packed).decode("ascii").rstrip("=")
        if len(code) <= SHARE_LIMIT:
            return code
    raise ValueError("路线太长，请用导出文件分享")


def decode_share_code(text):
    code = text.strip()
    try:
        if len(code) > SHARE_LIMIT or not code.startswith(SHARE_PREFIX):
            raise ValueError
        token = code[len(SHARE_PREFIX):]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", token):
            raise ValueError
        packed = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
        decoder = zlib.decompressobj()
        content = decoder.decompress(packed, ROUTE_FILE_LIMIT + 1)
        if len(content) > ROUTE_FILE_LIMIT or not decoder.eof or decoder.unused_data:
            raise ValueError
        route = json.loads(content.decode("utf-8"))
        if (not isinstance(route, dict) or route.get("version") != ROUTE_VERSION
                or not isinstance(route.get("strokes"), list) or len(route["strokes"]) > MAX_STROKES):
            raise ValueError
        for stroke in route["strokes"]:
            if (not isinstance(stroke, dict) or not isinstance(stroke.get("points"), list)
                    or not 2 <= len(stroke["points"]) <= MAX_POINTS):
                raise ValueError
            points = []
            x = y = 0
            for pt in stroke["points"]:
                if not isinstance(pt, list) or len(pt) != 2 or any(type(v) is not int for v in pt):
                    raise ValueError
                x, y = x + pt[0], y + pt[1]
                if not (0 <= x <= SIZE and 0 <= y <= SIZE):
                    raise ValueError
                points.append([x, y])
            stroke["points"] = points
            if "id" not in stroke:
                identity = json.dumps(stroke, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                stroke["id"] = uuid.uuid5(uuid.NAMESPACE_URL, SHARE_PREFIX + identity).hex
        valid = validate_route(route)
        return {valid["region"]: valid["strokes"]}
    except (ValueError, binascii.Error, zlib.error, RecursionError) as error:
        raise ValueError("无效的路线分享码") from error


def merge_route_strokes(current, incoming):
    """Return the strokes to append, plus counts for full and duplicate entries."""
    existing = {stroke["id"] for stroke in current}
    original_ids = {stroke["id"] for stroke in incoming}
    source = {}
    added = []
    full = duplicates = 0
    for stroke in incoming:
        stroke_id = stroke["id"]
        variants = source.setdefault(stroke_id, [])
        if stroke in variants:
            duplicates += 1
            continue
        variants.append(stroke)
        if len(variants) > 1:
            # Stable IDs let re-imports recognize distinct strokes sharing a file ID.
            identity = json.dumps(stroke, sort_keys=True, separators=(",", ":"))
            stroke_id = uuid.uuid5(uuid.NAMESPACE_OID, identity).hex
            while stroke_id in original_ids:
                stroke_id = uuid.uuid5(uuid.NAMESPACE_OID, stroke_id).hex
            stroke = dict(stroke, id=stroke_id)
        if stroke_id in existing:
            duplicates += 1
        elif len(current) + len(added) >= MAX_STROKES:
            full += 1
        else:
            added.append(stroke)
            existing.add(stroke_id)
    return added, full, duplicates


def _valid_day(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _clean_sweep(raw):
    result = sweep_defaults()
    if not isinstance(raw, dict):
        return result
    for key in ("enabled", "visible"):
        if isinstance(raw.get(key), bool):
            result[key] = raw[key]
    for key in ("mount_radius", "foot_radius"):
        result[key] = clamp_sweep_radius(raw.get(key), result[key])
    day = raw.get("day")
    if _valid_day(day):
        result["day"] = day
    catches = raw.get("catches")
    if isinstance(catches, list):
        kept_catches = []
        seen = set()
        for entry in catches:
            if not isinstance(entry, dict):
                continue
            cid = entry.get("id")
            ctime = entry.get("time")
            catch_day = entry.get("day", result["day"])
            if not isinstance(catch_day, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", catch_day):
                catch_day = ""
            region = entry.get("region")
            x, y = entry.get("x"), entry.get("y")
            name = entry.get("name", "")
            prefix = entry.get("prefix", "")
            shiny = entry.get("shiny", False)
            source = entry.get("source", "auto")
            raw_image = entry.get("image", "")
            image = ""
            if isinstance(raw_image, str) and raw_image:
                p = PurePosixPath(raw_image.replace("\\", "/"))
                if p.parts[:2] == ("data", "catches") and ".." not in p.parts and p.suffix == ".jpg":
                    image = p.as_posix()[:200]
            if (isinstance(cid, str) and cid and isinstance(ctime, str)
                    and isinstance(region, str) and region in REGIONS and _number(x) and _number(y)
                    and isinstance(name, str) and prefix in ("", "异色", "星彩")
                    and isinstance(shiny, bool) and source in ("auto", "manual")):
                cid = cid[:32]
                if cid in seen:
                    continue
                seen.add(cid)
                kept_catches.append({
                    "id": cid, "day": catch_day,
                    "time": ctime[:16],
                    "region": region,
                    "x": round(min(float(SIZE), max(0.0, float(x))), 1),
                    "y": round(min(float(SIZE), max(0.0, float(y))), 1),
                    "name": name[:40],
                    "prefix": prefix,
                    "shiny": shiny,
                    "source": source,
                    "image": image,
                })
        result["catches"] = kept_catches
    return result


SAVED_ROUTE_LIMIT = 50
SAVED_NAME_LIMIT = 40
ALERT_SOUND_NAME = re.compile(r"[A-Za-z0-9_-]{1,40}\.wav")


def clean_saved_name(value):
    return " ".join(_route_text(value, SAVED_NAME_LIMIT * 2).split())[:SAVED_NAME_LIMIT]


def _clean_saved_routes(raw):
    if not isinstance(raw, dict):
        return {}
    result = {}
    for region, entries in raw.items():
        if region not in REGIONS or not isinstance(entries, list):
            continue
        kept, seen = [], set()
        for entry in entries[:SAVED_ROUTE_LIMIT]:
            if not isinstance(entry, dict):
                continue
            route_id, name = entry.get("id"), clean_saved_name(entry.get("name"))
            if (not isinstance(route_id, str) or not re.fullmatch(r"[0-9a-f]{32}", route_id)
                    or route_id in seen or not name):
                continue
            strokes = _clean_drawings({region: entry.get("strokes")}).get(region, [])
            if not strokes:
                continue
            created = entry.get("created") if isinstance(entry.get("created"), str) else ""
            seen.add(route_id)
            kept.append({"id": route_id, "name": name, "region": region,
                         "created": created[:32], "strokes": strokes[:MAX_STROKES]})
        if kept:
            result[region] = kept
    return result


def save_route_snapshot(data, region, name, strokes):
    """把本图当前路线另存为一条命名路线；返回新条目。超过上限抛 ValueError。"""
    name = clean_saved_name(name)
    if not name:
        raise ValueError("名称不能为空")
    if not strokes:
        raise ValueError("本图没有可保存的路线")
    saved = data["saved_routes"].setdefault(region, [])
    if len(saved) >= SAVED_ROUTE_LIMIT:
        raise ValueError(f"本图已保存 {SAVED_ROUTE_LIMIT} 条路线，请先删除一些")
    entry = {"id": uuid.uuid4().hex, "name": name, "region": region,
             "created": datetime.now(BEIJING).strftime("%Y-%m-%d %H:%M"),
             "strokes": [dict(stroke, points=[list(pt) for pt in stroke["points"]]) for stroke in strokes]}
    saved.append(entry)
    return entry


def shown_saved_routes(data, region):
    shown = set(data.get("shown_saved", {}).get(region, ()))
    return tuple(entry for entry in data.get("saved_routes", {}).get(region, ()) if entry["id"] in shown)


def toggle_saved_route(data, region, route_id):
    visible = data["shown_saved"].setdefault(region, [])
    if route_id in visible:
        visible.remove(route_id)
    else:
        visible.append(route_id)


def delete_saved_route(data, region, route_id):
    """删除并返回 (位置, 条目, 是否原本显示)；找不到返回 None。"""
    saved = data["saved_routes"].get(region, [])
    for index, entry in enumerate(saved):
        if entry["id"] == route_id:
            saved.pop(index)
            visible = data["shown_saved"].get(region, [])
            was_shown = route_id in visible
            if was_shown:
                visible.remove(route_id)
            return index, entry, was_shown
    return None


# —— 自定义标记分享（分享码 / 文件） ——
MARKER_PREFIX = "APBM1:"
MARKER_KIND = "APbetterMap-markers"
MARKER_EXTENSION = ".apbmarks.json"
MARKER_SHARE_LIMIT = 950
MARKER_FILE_LIMIT = 1024 * 1024
MARKER_IMPORT_LIMIT = 500
MARKER_NAME_LIMIT = 60


def _marker_payload(region, markers, rounded=False):
    if region not in REGIONS:
        raise ValueError("地图无效")
    items = []
    for marker in markers:
        x, y = marker["x"], marker["y"]
        items.append({"name": marker["name"][:MARKER_NAME_LIMIT],
                      "x": round(x) if rounded else x, "y": round(y) if rounded else y})
    return {"app": ROUTE_APP, "kind": MARKER_KIND, "version": 1, "region": region, "markers": items}


def validate_markers(raw):
    """校验标记分享数据，返回 (区域, [{"name", "x", "y"}])。"""
    if (not isinstance(raw, dict) or raw.get("kind") != MARKER_KIND or raw.get("version") != 1
            or raw.get("region") not in REGIONS or not isinstance(raw.get("markers"), list)):
        raise ValueError("标记文件的格式或版本不支持")
    if len(raw["markers"]) > MARKER_IMPORT_LIMIT:
        raise ValueError(f"标记超过 {MARKER_IMPORT_LIMIT} 个")
    markers = []
    for item in raw["markers"]:
        if not isinstance(item, dict):
            raise ValueError("标记格式不正确")
        name = " ".join(_route_text(item.get("name"), MARKER_NAME_LIMIT * 2).split())[:MARKER_NAME_LIMIT]
        x, y = item.get("x"), item.get("y")
        if not name or not _number(x) or not _number(y) or not (0 <= x <= SIZE and 0 <= y <= SIZE):
            raise ValueError("标记名称或坐标无效")
        markers.append({"name": name, "x": float(x), "y": float(y)})
    return raw["region"], markers


def encode_marker_code(region, markers):
    if not markers:
        raise ValueError("本图没有自定义标记")
    content = _route_json(_marker_payload(region, markers, rounded=True))
    code = MARKER_PREFIX + base64.urlsafe_b64encode(zlib.compress(content, level=9)).decode("ascii").rstrip("=")
    if len(code) > MARKER_SHARE_LIMIT:
        raise ValueError("标记太多，分享码放不下，请用「导出标记」分享文件")
    return code


def decode_marker_code(text):
    code = (text or "").strip()
    try:
        if len(code) > MARKER_SHARE_LIMIT or not code.startswith(MARKER_PREFIX):
            raise ValueError
        token = code[len(MARKER_PREFIX):]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", token):
            raise ValueError
        decoder = zlib.decompressobj()
        content = decoder.decompress(base64.urlsafe_b64decode(token + "=" * (-len(token) % 4)),
                                     MARKER_FILE_LIMIT + 1)
        if len(content) > MARKER_FILE_LIMIT or not decoder.eof or decoder.unused_data:
            raise ValueError
        return validate_markers(json.loads(content.decode("utf-8")))
    except (ValueError, binascii.Error, zlib.error, RecursionError, UnicodeDecodeError) as error:
        raise ValueError("无效的标记分享码") from error


def write_marker_file(path, region, markers):
    if not markers:
        raise ValueError("本图没有自定义标记")
    Path(path).write_bytes(_route_json(_marker_payload(region, markers)))


def read_marker_file(path):
    content = _read_route_bytes(path, MARKER_FILE_LIMIT)
    if Path(path).suffix.lower() == ".txt":
        return decode_marker_code(content.decode("utf-8-sig"))
    try:
        raw = json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError, RecursionError) as error:
        raise ValueError("标记文件不是有效的 JSON") from error
    return validate_markers(raw)


def merge_markers(current, incoming):
    """返回要追加的新标记和重复数；同名且位置相差不到 1 像素算重复。"""
    added, duplicates = [], 0
    known = [(m["name"], m["x"], m["y"]) for m in current]
    for item in incoming:
        if any(name == item["name"] and abs(x - item["x"]) < 1 and abs(y - item["y"]) < 1
               for name, x, y in known):
            duplicates += 1
            continue
        known.append((item["name"], item["x"], item["y"]))
        added.append({"id": uuid.uuid4().hex, "name": item["name"], "x": item["x"], "y": item["y"]})
    return added, duplicates


def sanitize(raw):
    """把任意 JSON 内容整理成合法的用户数据；不合法的单项丢掉，不影响其他项。"""
    data = defaults()
    if not isinstance(raw, dict):
        return data
    raw = _safe_text(raw)
    announcement_version = raw.get("dismissed_announcement_version")
    if isinstance(announcement_version, str) and len(announcement_version) <= 64:
        data["dismissed_announcement_version"] = announcement_version
    window = raw.get("game_window")
    if isinstance(window, dict):
        stem, kind, title = (window.get(key) for key in ("exe_stem", "class", "title"))
        if (isinstance(stem, str) and 0 < len(stem) <= 255 and not re.search(r'[\\/:\x00]', stem)
                and isinstance(kind, str) and 0 < len(kind) <= 255
                and isinstance(title, str)):
            data["game_window"] = {"exe_stem": stem, "class": kind, "title": title[:511]}
    raw_sweep = raw.get("sweep")
    sweep = data["sweep"] = _clean_sweep(raw_sweep)
    if isinstance(raw.get("explore_paused"), bool):
        sweep["enabled"] = not raw["explore_paused"]
    if isinstance(raw.get("show_explored"), bool):
        sweep["visible"] = raw["show_explored"]
    old_radius = clamp_scan_meters(raw.get("scan_meters"))
    if sweep["mount_radius"] == DEFAULT_MOUNT_RADIUS and old_radius != DEFAULT_SCAN_METERS:
        sweep["mount_radius"] = old_radius
    day = raw.get("explore_day")
    if _valid_day(day):
        data["explore_day"] = day
    explored = raw.get("explored")
    if isinstance(explored, dict):
        data["explored"] = {region: value for region, value in explored.items()
                            if region in REGIONS and isinstance(value, str)
                            and len(value) <= PACKED_SIZE * 2}
    data["done"] = _clean_done(raw.get("done"))
    data["hidden"] = _clean_done(raw.get("hidden"))
    data["main_opacity"] = clamp_main_opacity(raw.get("main_opacity"))
    data["markers"] = _clean_markers(raw.get("markers"))
    filters = raw.get("filters")
    if isinstance(filters, dict):
        data["filters"] = {k: v for k, v in filters.items() if isinstance(k, str) and isinstance(v, bool)}
    for key in ("collapsed", "hide_done", "main_topmost", "auto_done",
                "game_icons", "special_kibo", "special_kibo_sound", "show_spawn_range", "onboarding_done",
                *REGION_LAYER_KEYS):
        if isinstance(raw.get(key), bool):
            data[key] = raw[key]
    if raw.get("theme") in ("dark", "light"):
        data["theme"] = raw["theme"]
    lan = raw.get("lan")
    if isinstance(lan, dict):
        if isinstance(lan.get("enabled"), bool):
            data["lan"]["enabled"] = lan["enabled"]
        port = lan.get("port")
        if isinstance(port, int) and not isinstance(port, bool) and 1024 <= port <= 65535:
            data["lan"]["port"] = port
    overlay = raw.get("overlay")
    if isinstance(overlay, dict):
        target = data["overlay"]
        for key in ("enabled", "exclude_capture", "hotkey_footer", "hide_when_unreadable"):
            if isinstance(overlay.get(key), bool):
                target[key] = overlay[key]
        for key, low, high in (("x", 0, 1), ("y", 0, 1), ("opacity", .3, 1), ("zoom", .08, 5)):
            value = overlay.get(key)
            if _number(value):
                target[key] = float(min(high, max(low, value)))
        for key in ("w", "h"):
            value = overlay.get(key)
            if type(value) is int and value > 0:
                target[key] = min(600, max(160, value))
        target["hotkey"] = parse_hotkey(overlay.get("hotkey")) or target["hotkey"]
        combo = parse_hotkey(overlay.get("done_hotkey")) or DEFAULT_DONE_KEY
        target["done_hotkey"] = combo if combo != target["hotkey"] else (
            DEFAULT_OVERLAY_KEY if target["hotkey"] == DEFAULT_DONE_KEY else DEFAULT_DONE_KEY)
    data["drawings"] = _clean_drawings(raw.get("drawings"))
    data["saved_routes"] = _clean_saved_routes(raw.get("saved_routes"))
    shown_saved = raw.get("shown_saved")
    if isinstance(shown_saved, dict):
        data["shown_saved"] = {
            region: [rid for rid in dict.fromkeys(ids) if isinstance(rid, str)
                     and any(entry["id"] == rid for entry in data["saved_routes"].get(region, ()))]
            for region, ids in shown_saved.items() if region in REGIONS and isinstance(ids, list)}
    sound = raw.get("alert_sound")
    if isinstance(sound, str) and ALERT_SOUND_NAME.fullmatch(sound):
        data["alert_sound"] = sound
    shown = raw.get("shown_presets")
    if isinstance(shown, dict):
        data["shown_presets"] = {
            region: list(dict.fromkeys(pid for pid in ids if isinstance(pid, str) and pid))
            for region, ids in shown.items() if region in REGIONS and isinstance(ids, list)
        }
    zooms = raw.get("zooms")
    if isinstance(zooms, dict):
        for view in ("main", "overlay"):
            table = zooms.get(view)
            if isinstance(table, dict):
                data["zooms"][view] = {region: float(min(5, max(.08, value))) for region, value in table.items()
                                       if isinstance(region, str) and _number(value)}
    return data


def _safe_text(value):
    if isinstance(value, str):
        return SURROGATE.sub("\ufffd", value)
    if isinstance(value, list):
        return [_safe_text(item) for item in value]
    if isinstance(value, dict):
        return {_safe_text(key): _safe_text(item) for key, item in value.items()}
    return value


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _read_profile(path):
    raw = _read_json(path)
    if not isinstance(raw, dict):
        raise ValueError("存档格式不正确")
    return raw


def _read_primary(path):
    for attempt in range(3):
        try:
            return _read_profile(path)
        except FileNotFoundError:
            raise
        except OSError:
            if attempt == 2:
                raise
            sleep(.05 * 2**attempt)


def _write_json(path, data):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as output:
            temporary = Path(output.name)
            json.dump(data, output, ensure_ascii=False, indent=2)
            output.flush()
            os.fsync(output.fileno())
        fsutil.replace(temporary, path)
    finally:
        if temporary is not None:
            fsutil.discard(temporary)


MAX_FUTURE_DAYS = 1


def accepted_game_day(last, clock):
    """游戏日只向前走：时钟往回拨一天以内保留当前日；记录的日子比时钟超前一天以上，
    说明之前时钟错了、现在改回来了，按时钟算（否则每日刷新会一直卡住）。"""
    if not last or clock >= last:
        return clock
    try:
        ahead = (date.fromisoformat(last) - date.fromisoformat(clock)).days
    except ValueError:
        return clock
    return clock if ahead > MAX_FUTURE_DAYS else last


class UserStore:
    def __init__(self, path=ROOT / "data" / "user.json"):
        self.path = Path(path)
        self.backup = self.path.with_name(self.path.name + ".bak")
        self.notice = ""  # 启动时若发生过恢复，这里给界面一句中文提示
        self.data = defaults()
        self.explored = {}
        self.primary_unread = False
        self.import_routes_full = False
        broken = None
        try:
            self._load_data(_read_primary(self.path))
            return
        except FileNotFoundError:
            if not self.backup.is_file():
                return
        except OSError as error:
            self.primary_unread = True
            logging.warning("无法读取存档：%s", error)
        except (ValueError, RecursionError) as error:
            logging.warning("用户数据读取失败：%s", error)
            broken = self.path.with_name(f"{self.path.name}.broken-{_stamp()}")
            try:
                os.replace(self.path, broken)
            except OSError:
                broken = self.path
        detail = f"（坏文件：{broken.name}）" if broken else ""
        try:
            self._load_data(_read_profile(self.backup))
        except (OSError, ValueError, RecursionError):
            self.notice = f"没有可用备份，已重新开始{detail}"
        else:
            self.notice = f"存档已从备份恢复{detail} {self.notice}".rstrip()
            if not self.primary_unread:
                try:
                    self._write_primary()
                except (OSError, ValueError):
                    logging.exception("恢复的存档写入失败")
                    self.notice += "，写回失败"
        if self.primary_unread:
            self.notice = "无法读取原存档，已暂停保存。请解除文件占用后重启软件。"
        logging.warning(self.notice)

    def _load_data(self, raw):
        self.data = sanitize(raw)
        if any(len(strokes) > MAX_STROKES for strokes in self.data["drawings"].values()):
            self.notice = f"部分地图的旧路线超过 {MAX_STROKES} 条，删除部分路线后可继续添加"

    def explore_grid(self, region):
        if region not in self.explored:
            grid = self.explored[region] = ExploreGrid()
            grid.merge(self.data["explored"].get(region))
        return self.explored[region]

    def ensure_explore_day(self, today):
        day = self.data["explore_day"]
        today = accepted_game_day(day, today)
        if day and day == today:
            return False
        if not day:
            # Import existing PNGs once. The dated profile becomes authoritative.
            for region in REGIONS:
                legacy = ExploreGrid(self.path.parent / "explored" / f"{region}.png")
                self.explore_grid(region).merge(legacy.export())
        else:
            self.data["explored"].clear()
            for grid in self.explored.values():
                grid.reset()
        self.data["explore_day"] = today
        return True

    def snapshot_explored(self):
        explored = self.data["explored"].copy()
        for region, grid in self.explored.items():
            if grid.save_due is not None:
                encoded = grid.export()
                if encoded:
                    explored[region] = encoded
                else:
                    explored.pop(region, None)
        return explored

    def save(self):
        self._check_writable()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 先把上一份完好的存档留作备份，再原子替换。
        if self.path.exists():
            # 备份也先写到临时文件再替换：中途断电/被杀不会把上一份好的备份写坏。
            staging = self.backup.with_name(f"{self.backup.name}.{os.getpid()}.tmp")
            try:
                _read_profile(self.path)
                shutil.copyfile(self.path, staging)  # 不复制只读等属性
                fsutil.replace(staging, self.backup)
            except (OSError, ValueError, RecursionError):
                pass
            finally:
                fsutil.discard(staging)
        explored = self.snapshot_explored()
        self._write_primary(dict(self.data, explored=explored))
        self.data["explored"] = explored
        for grid in self.explored.values():
            grid.save_due = None

    def _check_writable(self):
        # A retry in this session still holds fallback data. Restart to read the primary.
        if self.primary_unread:
            raise PermissionError(self.notice)

    def _write_primary(self, data=None):
        self._check_writable()
        _write_json(self.path, self.data if data is None else data)

    def done(self, region):
        return set(self.data["done"].get(region, ()))

    def replace_done(self, region, ids):
        if ids:
            self.data["done"][region] = sorted(ids)
        else:
            self.data["done"].pop(region, None)

    def hidden(self, region):
        return set(self.data["hidden"].get(region, ()))

    def hide_point(self, region, point_id):
        self.data["hidden"][region] = sorted(self.hidden(region) | {point_id})

    def restore_hidden(self, region):
        self.data["hidden"].pop(region, None)

    def toggle(self, region, point_id):
        done = point_id not in self.done(region)
        self.set_done(region, point_id, done)
        self.save()
        return done

    def set_done(self, region, point_id, done):
        ids = self.done(region)
        if (point_id in ids) == done:
            return False
        if done:
            ids.add(point_id)
        else:
            ids.remove(point_id)
        self.data["done"][region] = sorted(ids)
        return True

    def markers(self, region):
        return self.data["markers"].setdefault(region, [])

    def add_marker(self, region, name, x, y):
        entry = {"id": uuid.uuid4().hex, "name": name, "x": x, "y": y}
        self.markers(region).append(entry)
        self.save()
        return entry

    # —— 进度导出 / 导入 ——
    def export_to(self, path):
        path = Path(path)
        if path.resolve() == self.path.resolve():
            raise ValueError("不能将进度导出到当前存档文件")
        from .sweep import sweep_day_key
        self.ensure_explore_day(sweep_day_key())
        payload = {"kind": EXPORT_KIND, "version": 1, "exported": beijing_now(),
                   "done": self.data["done"], "markers": self.data["markers"],
                   "auto_done": self.data["auto_done"],
                   "drawings": self.data["drawings"], "saved_routes": self.data["saved_routes"],
                   "explore_day": self.data["explore_day"], "explored": self.snapshot_explored(),
                   "sweep": {"catches": [dict(c, image="") for c in self.data["sweep"]["catches"]]}}
        _write_json(path, payload)
        return sum(map(len, self.data["done"].values())), sum(map(len, self.data["markers"].values()))

    def import_from(self, path, *, current_sweep=None):
        """合并导入：完成记录取并集，自定义标记按 id 去重（已有的保留）。导入前先另存一份当前存档。"""
        try:
            raw = _read_json(path)
        except RecursionError as error:  # 层层嵌套的坏文件
            raise ValueError("进度文件格式不正确") from error
        return self.import_data(raw, current_sweep=current_sweep)

    def has_progress(self):
        return (bool(self.data["sweep"]["catches"] or self.data["explored"])
                or any(grid.cells.any() for grid in self.explored.values())
                or any(any(self.data[key].values()) for key in (*PROGRESS_KEYS, "saved_routes")))

    def import_data(self, raw, *, adopt_settings=False, current_sweep=None, migration_root=None):
        if not isinstance(raw, dict) or raw.get("kind") not in (EXPORT_KIND, None):
            raise ValueError("不是本软件导出的进度文件")
        self._check_writable()
        try:
            incoming = sanitize(raw)
        except RecursionError as error:
            raise ValueError("进度文件格式不正确") from error
        before = dict(self.data, explored=self.snapshot_explored())
        if current_sweep is not None:
            before["sweep"] = _safe_text(current_sweep)
        staged = copy(self)
        staged.data = deepcopy(before)
        staged.explored = {}
        if self.path.exists() or self.has_progress() or before["sweep"]["catches"]:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            backup = self.path.with_name(f"{self.path.name}.before-import-{_stamp()}-{uuid.uuid4().hex[:8]}")
            _write_json(backup, before)
        copied_images = []
        try:
            result = staged._merge_import(raw, incoming, adopt_settings, migration_root, copied_images)
            staged.save()
        except Exception:
            for image in copied_images:
                fsutil.discard(self.path.parent.parent / image)
            raise
        overlay = self.data["overlay"]
        overlay.update(staged.data["overlay"])
        staged.data["overlay"] = overlay
        self.data.update(staged.data)
        self.explored.clear()
        self.explored.update(staged.explored)
        self.import_routes_full = staged.import_routes_full
        return result

    def _merge_import(self, raw, incoming, adopt_settings, migration_root, copied_images):
        from .sweep import sweep_day_key
        today = sweep_day_key()
        migrating = adopt_settings or migration_root is not None
        had_progress = self.has_progress()
        accepted_day = self.data["explore_day"]
        self.ensure_explore_day(today)
        adopt_settings = adopt_settings and not had_progress and not self.has_progress()
        day = incoming["explore_day"]
        if (migrating and day and day >= accepted_day and incoming["explored"]
                and not self.data["explored"] and not any(grid.cells.any() for grid in self.explored.values())):
            self.data["explore_day"] = day
        new_done = new_markers = 0
        self.import_routes_full = False
        if adopt_settings:
            for key in incoming.keys() - {*PROGRESS_KEYS, "sweep", "explore_day", "explored",
                                          "saved_routes", "shown_saved", "alert_sound"}:
                if key in ("hidden", "main_opacity", "special_kibo", "special_kibo_sound") and key not in raw:
                    continue
                if key == "overlay":
                    self.data[key].update(incoming[key])
                else:
                    self.data[key] = incoming[key]
        for region, ids in incoming["done"].items():
            current = self.done(region)
            added = set(ids) - current
            if added:
                self.data["done"][region] = sorted(current | added)
                new_done += len(added)
        for region, entries in incoming["markers"].items():
            existing = {entry["id"] for entry in self.markers(region)}
            for entry in entries:
                if entry["id"] not in existing:
                    self.markers(region).append(entry)
                    existing.add(entry["id"])
                    new_markers += 1
        for region, strokes in incoming["drawings"].items():  # 画的线按 id 合并
            current = self.data["drawings"].setdefault(region, [])
            existing = {stroke["id"] for stroke in current}
            for stroke in strokes:
                if stroke["id"] in existing:
                    continue
                if len(current) >= MAX_STROKES:
                    self.import_routes_full = True
                    break
                current.append(stroke)
                existing.add(stroke["id"])
        for region, entries in incoming["saved_routes"].items():  # 保存的路线按 id 合并
            current = self.data["saved_routes"].setdefault(region, [])
            existing = {entry["id"] for entry in current}
            for entry in entries:
                if entry["id"] in existing:
                    continue
                if len(current) >= SAVED_ROUTE_LIMIT:
                    self.import_routes_full = True
                    break
                current.append(entry)
                existing.add(entry["id"])
        sweep = self.data["sweep"]
        if adopt_settings:
            for key in ("enabled", "visible", "mount_radius", "foot_radius"):
                sweep[key] = incoming["sweep"][key]
        ids = {entry["id"] for entry in sweep["catches"]}
        for entry in incoming["sweep"]["catches"]:
            if entry["id"] in ids:
                continue
            image = ""
            if migration_root is not None:
                from .migrate import copy_catch_image
                image = copy_catch_image(entry["image"], migration_root, self.path.parent.parent)
                if image:
                    copied_images.append(image)
            sweep["catches"].append(dict(entry, image=image))
        if day in ("", self.data["explore_day"]):
            for region, encoded in incoming["explored"].items():
                self.explore_grid(region).merge(encoded)
        return new_done, new_markers
