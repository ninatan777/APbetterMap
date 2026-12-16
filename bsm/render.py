"""地图底图、点位图标和标尺的共用渲染逻辑。"""
from collections import OrderedDict
from functools import lru_cache
import math

import cv2
import numpy as np
from .theme import PALETTES
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .mapdata import SIZE
from .poi import CATEGORIES, FALLBACK, GAME_ICON_DIR, GAME_ICON_MAX_SIZE, GAME_ICONS, ICONS
from .regions import forget_regions, regions_if_ready
from .theme import C

BACKGROUND = "#161D28"
# Fit world X/Z against map lng/(8192-lat), excluding spawners.
# RMS residuals: 1.06e-5 m for xysg and 1.23e-5 m for fls.
METERS_PER_PIXEL = {"xysg": 2100 / SIZE, "fls": 2500 / SIZE, "xll": 350 / 2048}


_EDGE_KERNEL = np.ones((3, 3), np.uint8)
REGION_LABEL_MIN_WIDTH = 120
REGION_LABEL_MAX_ZOOM = .25
REGION_LABEL_SIZE = 16
REGION_TILE_SIZE = 256
REGION_LINE_SHIFT = 4
REGION_LABEL_STROKE = 2
REGION_BORDER_STYLE = ((96, 94, 92), (199, 221, 229), 1, 2)
REGION_OUTER_STYLE = ((58, 55, 56), (208, 231, 245), 2, 3)
REGION_SHADE = {
    "dark": np.rint(np.arange(256) * .52).astype(np.uint8),
    "light": np.rint(np.arange(256) * .58).astype(np.uint8),
}


def _shade_source(source, geometry, factor, left, top, theme_name):
    outside = np.full(source.shape[:2], 255, np.uint8)
    for contour in geometry.outer:
        points = np.rint(contour / factor).astype(np.int32)
        cv2.fillPoly(outside, [points], 0, offset=(-left, -top))
    if not cv2.countNonZero(outside):
        return source
    shaded = source.copy()
    cv2.copyTo(cv2.LUT(source, REGION_SHADE[theme_name]), outside, shaded)
    return shaded


@lru_cache(maxsize=4)
def _shaded_display(data, geometry, factor, theme_name):
    return _shade_source(data.display[factor], geometry, factor, 0, 0, theme_name)


@lru_cache(maxsize=256)
def _shaded_tile(data, geometry, left, top, theme_name):
    size = REGION_TILE_SIZE
    source = data.original_crop(left, top, left + size, top + size)
    return _shade_source(source, geometry, 1, left, top, theme_name)


def _shaded_original_crop(data, geometry, left, top, right, bottom, theme_name):
    crop = np.empty((bottom - top, right - left, 3), np.uint8)
    size = REGION_TILE_SIZE
    for y in range(top // size * size, bottom, size):
        y1, y2 = max(top, y), min(bottom, y + size)
        for x in range(left // size * size, right, size):
            x1, x2 = max(left, x), min(right, x + size)
            tile = _shaded_tile(data, geometry, x, y, theme_name)
            crop[y1-top:y2-top, x1-left:x2-left] = tile[y1-y:y2-y, x1-x:x2-x]
    return crop


def clear_region_render_cache():
    forget_regions()
    _shaded_display.cache_clear()
    _shaded_tile.cache_clear()
    _geometry_boxes.cache_clear()


@lru_cache(maxsize=8)
def _geometry_boxes(geometry):
    def boxes(items):
        result = []
        for pts in items:
            if len(pts):
                xs, ys = pts[:, 0], pts[:, 1]
                result.append((pts, float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())))
        return tuple(result)
    return boxes(geometry.borders), boxes(geometry.outer)


def _draw_region_lines(image, geometry, layers, left, top, sx, sy):
    h, w = image.shape[:2]
    pad = 8.0 / max(1e-6, min(sx, sy))
    min_x, min_y = left - pad, top - pad
    max_x, max_y = left + w / sx + pad, top + h / sy + pad
    border_boxes, outer_boxes = _geometry_boxes(geometry)
    origin = (left, top)
    scale = np.array((sx, sy)) * (1 << REGION_LINE_SHIFT)
    borders = ([np.rint((line - origin) * scale).astype(np.int32)
                for line, x0, y0, x1, y1 in border_boxes
                if x1 >= min_x and x0 <= max_x and y1 >= min_y and y0 <= max_y]
               if layers[0] else [])
    outer = ([np.rint((polygon - origin) * scale).astype(np.int32)
              for polygon, x0, y0, x1, y1 in outer_boxes
              if x1 >= min_x and x0 <= max_x and y1 >= min_y and y0 <= max_y]
             if layers[2] else [])
    for points, closed, (halo, stroke, thickness, halo_width) in (
            (borders, False, REGION_BORDER_STYLE), (outer, True, REGION_OUTER_STYLE)):
        if points:
            cv2.polylines(image, points, closed, halo, halo_width, cv2.LINE_AA, REGION_LINE_SHIFT)
            cv2.polylines(image, points, closed, stroke, thickness, cv2.LINE_AA, REGION_LINE_SHIFT)


@lru_cache(maxsize=32)
def _region_label(name):
    font = ui_font(REGION_LABEL_SIZE)
    left, top, right, bottom = font.getbbox(name, anchor="mm", stroke_width=REGION_LABEL_STROKE)
    label = Image.new("RGBA", (right-left, bottom-top))
    ImageDraw.Draw(label).text((-left, -top), name, font=font, anchor="mm", fill="#fff4da",
                               stroke_width=REGION_LABEL_STROKE, stroke_fill="#29242a")
    return label, left, top


def _draw_region_labels(image, geometry, zoom, left, top, sx, sy):
    if zoom > REGION_LABEL_MAX_ZOOM:
        return
    for region in geometry.regions:
        if region.width * zoom >= REGION_LABEL_MIN_WIDTH:
            x, y = region.anchor
            label, dx, dy = _region_label(region.name)
            screen_x, screen_y = round((x-left)*sx) + dx, round((y-top)*sy) + dy
            if -label.width < screen_x < image.width and -label.height < screen_y < image.height:
                image.paste(label, (screen_x, screen_y), label)


SPAWN_DIM_ALPHA = 0.45
SPAWN_EDGE_ALPHA = 0.28
SPAWN_EDGE_COLOR = {"dark": "#C1A7F8", "light": "#6A44A3"}


def _warp_mask(mask, bounds, size, *, scale=None, origin=(0, 0)):
    left, top, right, bottom = bounds
    width, height = size
    if scale is None:
        scale = SIZE / mask.shape[0]
    matrix = np.array([[(right-left)/(width*scale), 0.0, left/scale - origin[0]],
                       [0.0, (bottom-top)/(height*scale), top/scale - origin[1]]], dtype=np.float32)
    return cv2.warpAffine(mask, matrix, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _spawn_shade(mask, theme_name):
    outside = mask <= 127
    edge = outside & (cv2.dilate(mask, _EDGE_KERNEL) > 127)
    return ((outside & ~edge, PALETTES[theme_name]["CANVAS"], SPAWN_DIM_ALPHA),
            (edge, SPAWN_EDGE_COLOR[theme_name], SPAWN_EDGE_ALPHA))


def _bgr(color):
    return [int(color[i:i+2], 16) for i in (5, 3, 1)]


class SpawnViewport:
    def __init__(self):
        self.mask = self.key = self.shade = None

    def get(self, mask, bounds, size, theme_name):
        key = bounds, size, theme_name
        if self.mask is not mask or self.key != key:
            self.shade = _spawn_shade(_warp_mask(mask, bounds, size), theme_name)
            self.mask, self.key = mask, key
        return self.shade


def composite_spawn_bgr(image, mask, left, top, right, bottom, theme_name="dark", cache=None):
    if not image.size or not mask.size or right <= left or bottom <= top:
        return image
    height, width = image.shape[:2]
    bounds = left, top, right, bottom
    size = width, height
    shade = (cache or SpawnViewport()).get(mask, bounds, size, theme_name)
    for pixels, color, alpha in shade:
        image[pixels] = image[pixels] * (1-alpha) + np.array(_bgr(color)) * alpha
    return image


def spawn_overlay_png(mask, theme_name):
    """Encode the phone's map-aligned dimming and outline with transparent spawn areas."""
    overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
    for pixels, color, alpha in _spawn_shade(mask, theme_name):
        overlay[pixels] = (*_bgr(color), round(255 * alpha))
    return cv2.imencode(".png", overlay)[1].tobytes()


def draw_uncovered_bgr(scaled_bgr, bounds, theme_name, uncovered):
    map_left, map_top, map_right, map_bottom = bounds
    out_h, out_w = scaled_bgr.shape[:2]
    span_x, span_y = map_right - map_left, map_bottom - map_top
    if uncovered:
        border = (255, 255, 255) if theme_name == "light" else (24, 29, 40)
        scale_x = out_w / span_x
        scale_y = out_h / span_y
        for p in uncovered:
            if not (map_left - 8 <= p.x <= map_right + 8 and map_top - 8 <= p.y <= map_bottom + 8):
                continue
            cx = round((p.x - map_left) * scale_x)
            cy = round((p.y - map_top) * scale_y)
            color = (48, 59, 255) if p.category == "地区首领" else (168, 92, 255)
            cv2.circle(scaled_bgr, (cx, cy), 4, border, -1, cv2.LINE_AA)
            cv2.circle(scaled_bgr, (cx, cy), 3, color, -1, cv2.LINE_AA)

    return scaled_bgr


def viewport_image(data, center, zoom, width, height, explored=None, theme_name="dark", uncovered=(),
                   *, region=None, region_layers=(False, False, False), spawn=None, spawn_cache=None):
    factor = 8 if zoom <= .125 else 2
    if zoom >= .75 and hasattr(data, "original_crop"):
        factor = 1
    z = zoom*factor
    limit = SIZE//factor
    left = center[0]/factor-width/(2*z)
    top = center[1]/factor-height/(2*z)
    x1, y1 = max(0, math.floor(left)), max(0, math.floor(top))
    x2, y2 = min(limit, math.ceil(left+width/z)), min(limit, math.ceil(top+height/z))
    if x2 <= x1 or y2 <= y1:
        return None
    geometry = (regions_if_ready() or {}).get(region) if any(region_layers) and region else None
    shade = geometry is not None and region_layers[2]
    if factor == 1:
        crop = (_shaded_original_crop(data, geometry, x1, y1, x2, y2, theme_name)
                if shade else data.original_crop(x1, y1, x2, y2))
    else:
        display = _shaded_display(data, geometry, factor, theme_name) if shade else data.display[factor]
        crop = display[y1:y2, x1:x2]
    size = max(1, round((x2-x1)*z)), max(1, round((y2-y1)*z))
    scaled = cv2.resize(crop, size, interpolation=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR)
    if spawn is not None:
        composite_spawn_bgr(scaled, spawn, x1 * factor, y1 * factor, x2 * factor, y2 * factor,
                            theme_name, spawn_cache)
    if uncovered:
        draw_uncovered_bgr(scaled, (x1 * factor, y1 * factor, x2 * factor, y2 * factor),
                           theme_name, uncovered)
    if geometry:
        sx, sy = size[0] / ((x2-x1)*factor), size[1] / ((y2-y1)*factor)
        _draw_region_lines(scaled, geometry, region_layers, x1*factor, y1*factor, sx, sy)
    rgb = cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB)
    offset = round((x1-left)*z), round((y1-top)*z)
    draw_labels = bool(geometry and region_layers[1] and zoom <= REGION_LABEL_MAX_ZOOM)
    if explored is not None and not draw_labels:
        from .explore import tint_rgb_array
        tint_rgb_array(rgb, explored, center, zoom, width, height, offset, PALETTES[theme_name]["EXPLORED"])
    image = Image.fromarray(rgb)
    if draw_labels:
        _draw_region_labels(image, geometry, zoom, x1*factor, y1*factor, sx, sy)
        if explored is not None:
            from .explore import tint_image
            tint_image(image, explored, center, zoom, width, height, offset, PALETTES[theme_name]["EXPLORED"])
    return image, *offset


def fast_terrain_rgb(data, center, zoom, width, height, bg_rgb, theme_name="dark", *,
                     region=None, outer=False, dst=None):
    """单次内存底图快速缩放（仅读驻留内存的 d2/d8 缓存，供滚轮缩放实时预览补边使用）。"""
    out = dst if (dst is not None and dst.shape == (height, width, 3)) else np.empty((height, width, 3), dtype=np.uint8)
    if data is None or width <= 0 or height <= 0:
        out[:] = bg_rgb
        return out
    factor = 8 if (zoom <= .25 and 8 in data.display) else 2
    display = data.display.get(factor)
    if display is None:
        out[:] = bg_rgb
        return out
    z = zoom * factor
    limit = SIZE // factor
    left = center[0] / factor - width / (2 * z)
    top = center[1] / factor - height / (2 * z)
    x1, y1 = max(0, math.floor(left)), max(0, math.floor(top))
    x2, y2 = min(limit, math.ceil(left + width / z)), min(limit, math.ceil(top + height / z))
    if x2 <= x1 or y2 <= y1:
        out[:] = bg_rgb
        return out
    geometry = (regions_if_ready() or {}).get(region) if outer and region else None
    source = _shaded_display(data, geometry, factor, theme_name) if geometry is not None else display
    crop = source[y1:y2, x1:x2]
    sw, sh = max(1, round((x2 - x1) * z)), max(1, round((y2 - y1) * z))
    scaled = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_LINEAR)
    ox, oy = round((x1 - left) * z), round((y1 - top) * z)
    dx0, dy0 = max(0, ox), max(0, oy)
    sx0, sy0 = dx0 - ox, dy0 - oy
    cw = min(width - dx0, sw - sx0)
    ch = min(height - dy0, sh - sy0)
    if dx0 > 0 or dy0 > 0 or dx0 + cw < width or dy0 + ch < height:
        out[:] = bg_rgb
    if cw > 0 and ch > 0:
        cv2.cvtColor(scaled[sy0:sy0 + ch, sx0:sx0 + cw], cv2.COLOR_BGR2RGB,
                     dst=out[dy0:dy0 + ch, dx0:dx0 + cw])
    return out


PRESET_ROUTE_ALPHA = 217
PRESET_ROUTE_WIDTH = 3
PRESET_SHADOW_WIDTH = 6
PRESET_SHADOW = (16, 21, 31, 150)
PRESET_ARROW_SPACING = 120
PRESET_START_RADIUS = 9
PRESET_END_RADIUS = 4
PRESET_ARROW_SIZE = 7
PRESET_OVERLAY_MARGIN = 48
PRESET_OVERLAY_CACHE_SIZE = 4


def preset_route_layer(presets, center, zoom, width, height, *, allow_empty=False):
    margin = 24
    layer = draw = label_font = None
    for preset in presets:
        for index, stroke in enumerate(preset["strokes"], 1):
            pts = [screen_point(x, y, center, zoom, width, height) for x, y in stroke["points"]]
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            if max(xs) < -margin or min(xs) > width + margin or max(ys) < -margin or min(ys) > height + margin:
                continue
            # 只保留与当前视口/瓦片相交的连续线段子串（两端各多留 1 点保持 curve 拐角一致）
            visible_flags = [
                (max(x1, x2) >= -margin and min(x1, x2) <= width + margin
                 and max(y1, y2) >= -margin and min(y1, y2) <= height + margin)
                for (x1, y1), (x2, y2) in zip(pts, pts[1:])
            ]
            sx0, sy0 = pts[0]
            ex0, ey0 = pts[-1]
            start_vis = (-margin - 16 <= sx0 <= width + margin + 16
                         and -margin - 16 <= sy0 <= height + margin + 16)
            end_vis = (-margin <= ex0 <= width + margin and -margin <= ey0 <= height + margin)
            if not any(visible_flags) and not start_vis and not end_vis:
                continue
            if layer is None:
                layer = Image.new("RGBA", (width, height))
                draw = ImageDraw.Draw(layer)
            hex_color = stroke["color"]
            color = tuple(int(hex_color[i:i+2], 16) for i in (1, 3, 5)) + (PRESET_ROUTE_ALPHA,)
            # 和手绘路线一样先画深色描边，避免在花哨底图上看不清。
            n_segs = len(visible_flags)
            i = 0
            while i < n_segs:
                if not visible_flags[i]:
                    i += 1
                    continue
                j = i
                while j < n_segs and visible_flags[j]:
                    j += 1
                run = pts[max(0, i - 1):min(len(pts), j + 2)]
                draw.line(run, fill=PRESET_SHADOW, width=PRESET_SHADOW_WIDTH, joint="curve")
                draw.line(run, fill=color, width=PRESET_ROUTE_WIDTH, joint="curve")
                i = j
            until_arrow = PRESET_ARROW_SPACING
            size = PRESET_ARROW_SIZE
            for seg_vis, ((x, y), (nx, ny)) in zip(visible_flags, zip(pts, pts[1:])):
                dx, dy = nx - x, ny - y
                length = math.hypot(dx, dy)
                if length < until_arrow:
                    until_arrow -= length
                    continue
                if seg_vis:
                    ux, uy = dx / length, dy / length
                    # Clip the arrow iteration on the dominant axis; the phase still follows the whole stroke.
                    axis, unit, extent = (x, ux, width) if abs(ux) >= abs(uy) else (y, uy, height)
                    near, far = sorted(((-size - axis) / unit, (extent + size - axis) / unit))
                    first = max(0, math.ceil((near - until_arrow) / PRESET_ARROW_SPACING))
                    last = math.floor((min(length, far) - until_arrow) / PRESET_ARROW_SPACING)
                    for step in range(first, last + 1):
                        offset = until_arrow + step * PRESET_ARROW_SPACING
                        px, py = x + ux * offset, y + uy * offset
                        if -size <= px <= width + size and -size <= py <= height + size:
                            bx, by = px - ux * size, py - uy * size
                            draw.line(((bx - uy * size, by + ux * size), (px, py),
                                       (bx + uy * size, by - ux * size)), fill=color, width=PRESET_ROUTE_WIDTH)
                until_arrow = PRESET_ARROW_SPACING - (length - until_arrow) % PRESET_ARROW_SPACING
            if end_vis:
                r = PRESET_END_RADIUS
                draw.ellipse((ex0-r, ey0-r, ex0+r, ey0+r), outline=color, width=PRESET_ROUTE_WIDTH)
            if start_vis:
                label = stroke.get("label", str(index))
                if label_font is None:
                    label_font = ui_font(11)
                r = max(PRESET_START_RADIUS, math.ceil(label_font.getlength(label) / 2) + 3)
                draw.ellipse((sx0-r, sy0-r, sx0+r, sy0+r), fill=color)
                draw.text((sx0, sy0), label, fill=(16, 21, 31, PRESET_ROUTE_ALPHA), font=label_font, anchor="mm")
    if layer is None:
        return None if allow_empty else Image.new("RGBA", (width, height))
    return layer


class PresetOverlayViewport:
    def __init__(self):
        self.layers = OrderedDict()

    def composite(self, image, presets, center, zoom):
        width, height = image.size
        margin = PRESET_OVERLAY_MARGIN
        for preset in presets:
            key = (id(preset), zoom, width, height)
            cached = self.layers.pop(key, None)
            if cached is not None:
                _, origin, layer = cached
                dx = round((origin[0] - center[0]) * zoom)
                dy = round((origin[1] - center[1]) * zoom)
            if cached is None or max(abs(dx), abs(dy)) >= margin:
                layer = preset_route_layer((preset,), center, zoom, width + 2 * margin, height + 2 * margin)
                origin = center
                dx = dy = 0
            self.layers[key] = preset, origin, layer
            if len(self.layers) > PRESET_OVERLAY_CACHE_SIZE:
                self.layers.popitem(last=False)
            left, top = margin - dx, margin - dy
            image.alpha_composite(layer, source=(left, top, left + width, top + height))


def clipped_route(points, screen, width, height):
    """Return visible line runs with the arrow only at the original endpoint."""
    margin = 20
    rect = (-margin, -margin, width + 2 * margin, height + 2 * margin)

    def inside(point):
        return -margin <= point[0] < width + margin and -margin <= point[1] < height + margin

    runs = []
    start = screen(*points[0])
    coords = []
    for point in points[1:]:
        end = screen(*point)
        if inside(start) and inside(end):
            visible, a, b = True, start, end
        else:
            visible, a, b = cv2.clipLine(rect, tuple(map(round, start)), tuple(map(round, end)))
            if inside(start):
                a = start
            if inside(end):
                b = end
        if visible:
            if not coords:
                coords.extend(a)
            coords.extend(b)
        if not inside(end) and coords:
            runs.append((tuple(coords), "none"))
            coords = []
        start = end
    if coords:
        runs.append((tuple(coords), "last"))
    return runs


def screen_point(x, y, center, zoom, width, height):
    return width/2+(x-center[0])*zoom, height/2+(y-center[1])*zoom


GAME_PIN_STYLE = "game"
LEGACY_PIN_STYLE = "legacy"
GAME_PIN_SIZE = 26
# 传送点在游戏/素素地图里是「白色半透明圆底 + 水晶」，单独画水晶会像一团蓝火。
GAME_BADGE_ICONS = frozenset({"mapnode_csd", "mapnode_cjcsd"})
GAME_BADGE_FILL = (255, 255, 255, 165)
GAME_BADGE_RING = (255, 255, 255, 235)


def _game_pin(name, done):
    try:
        with Image.open(ICONS / GAME_ICON_DIR / f"{name}.png") as source:
            if source.format != "PNG" or max(source.size) > GAME_ICON_MAX_SIZE:
                return None
            glyph = source.convert("RGBA")
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError):
        return None
    bounds = glyph.getbbox()
    if bounds is None:
        return None
    glyph = glyph.crop(bounds)
    badge = name in GAME_BADGE_ICONS
    extent = GAME_PIN_SIZE - (9 if badge else 4)
    scale = extent / max(glyph.size)
    glyph = glyph.resize(tuple(max(1, round(side * scale)) for side in glyph.size),
                         Image.Resampling.LANCZOS)
    if done:
        glyph = ImageEnhance.Color(glyph).enhance(.18)
        glyph = ImageEnhance.Brightness(glyph).enhance(.68)
    shape = Image.new("RGBA", (GAME_PIN_SIZE, GAME_PIN_SIZE))
    shape.paste(glyph, ((GAME_PIN_SIZE - glyph.width) // 2, (GAME_PIN_SIZE - glyph.height) // 2))
    halo = Image.new("RGBA", shape.size, "#171A24")
    halo.putalpha(shape.getchannel("A").filter(ImageFilter.MaxFilter(3)))
    halo.alpha_composite(shape)
    if badge:
        disc = Image.new("RGBA", shape.size)
        fill = GAME_BADGE_FILL if not done else (190, 196, 204, 150)
        ImageDraw.Draw(disc).ellipse((1, 1, GAME_PIN_SIZE - 2, GAME_PIN_SIZE - 2), fill=fill,
                                     outline=GAME_BADGE_RING, width=2)
        disc.alpha_composite(halo)
        halo = disc
    if done:
        draw = ImageDraw.Draw(halo)
        draw.ellipse((15, 15, 25, 25), fill="#184732", outline="#A7DFC0")
        draw.line(((17, 20), (19, 22), (23, 18)), fill="#D1F7DD", width=2)
    return halo


@lru_cache(maxsize=256)
def pin(category, done=False, style=LEGACY_PIN_STYLE):
    if style == GAME_PIN_STYLE and (name := GAME_ICONS.get(category)):
        image = _game_pin(name, done)
        if image is not None:
            return image
    icon, color, _ = CATEGORIES.get(category, FALLBACK)
    if done:
        icon, color = "check", "#525A67"
    disk = Image.new("RGBA", (42, 42))
    draw = ImageDraw.Draw(disk)
    draw.ellipse((1, 1, 40, 40), fill=color, outline="#F5F4EB", width=3)
    path = ICONS / f"{icon}.png"
    try:
        with Image.open(path) as source:
            glyph = source.convert("RGBA")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        glyph = None
    if glyph is not None and (bounds := glyph.getbbox()):
        glyph = glyph.crop(bounds)
        glyph.thumbnail((22, 22), Image.Resampling.LANCZOS)  # 保持比例，避免蛋形等图标被拉满整个圆
        gw, gh = glyph.size
        left, top = 21 - gw // 2, 21 - gh // 2
        disk.paste("#FFFFFF", (left, top, left + gw, top + gh), glyph.getchannel("A"))
    elif icon == "boss":
        draw.polygon([(21, 7), (34, 21), (21, 35), (8, 21)], fill="#FFFFFF")
        draw.ellipse((18, 17, 24, 25), fill=color)
    else:
        draw.line((13, 21, 29, 21), fill="white", width=3)
        draw.line((21, 13, 21, 29), fill="white", width=3)
    return disk.resize((21, 21), Image.Resampling.LANCZOS)


def scale_length(zoom):
    target = 100/zoom
    power = 10**math.floor(math.log10(target))
    if power > target:  # 浮点误差：如 1000.0000000000001 的 log10 恰好进位
        power /= 10
    return int(max((value for value in (1, 2, 5) if value*power <= target), default=1)*power)


@lru_cache(maxsize=32)
def scale_pill(region, zoom, theme=None):  # theme 只用于区分缓存
    ratio = METERS_PER_PIXEL.get(region, 1)
    length = scale_length(zoom/ratio)
    line = round(length*zoom/ratio)
    label = f"{length} " + ("米" if region in METERS_PER_PIXEL else "地图像素")
    font = ui_font(13)
    image = Image.new("RGBA", (max(line, math.ceil(font.getlength(label)))+20, 35))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((0, 0, image.width-1, 34), radius=11, fill=C.SCALE_BG)
    draw.text((10, 4), label, font=font, fill=C.SCALE_TEXT)
    draw.line(((10, 23), (10, 27), (10+line, 27), (10+line, 23)), fill=C.SCALE_TEXT, width=2)
    return image


@lru_cache(maxsize=16)
def ui_font(size):
    try:
        return ImageFont.truetype("msyh.ttc", size)
    except OSError:
        return ImageFont.load_default(size=size)


@lru_cache(maxsize=1)
def _player_base():
    """玩家箭头底图（朝北），4 倍超采样后缩小，带柔和阴影与光圈。"""
    k, size = 4, 64
    big = size * k
    image = Image.new("RGBA", (big, big))
    halo = Image.new("RGBA", (big, big))
    ImageDraw.Draw(halo).ellipse((big*.16, big*.16, big*.84, big*.84), fill=(235, 197, 122, 70))
    image.alpha_composite(halo.filter(ImageFilter.GaussianBlur(6*k)))
    c = big / 2
    arrow = [(c, c-17*k), (c+11*k, c+12*k), (c, c+6*k), (c-11*k, c+12*k)]
    shadow = Image.new("RGBA", (big, big))
    ImageDraw.Draw(shadow).polygon([(x+1.5*k, y+2.5*k) for x, y in arrow], fill=(0, 0, 0, 150))
    image.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(2*k)))
    draw = ImageDraw.Draw(image)
    draw.polygon(arrow, fill="#F2C46D", outline="#FFF6E0", width=int(2.2*k))
    draw.polygon([(c, c-17*k+5*k), (c, c+6*k-2*k), (c-11*k+5*k, c+12*k-5*k)], fill="#D9A447")
    return image.resize((size, size), Image.Resampling.LANCZOS)


@lru_cache(maxsize=72)
def player_marker(heading_step):
    """heading_step = 朝向/5° 取整；None 表示没有朝向，画圆点。"""
    if heading_step is None:
        k, size = 4, 64
        big = size * k
        image = Image.new("RGBA", (big, big))
        halo = Image.new("RGBA", (big, big))
        ImageDraw.Draw(halo).ellipse((big*.2, big*.2, big*.8, big*.8), fill=(235, 197, 122, 80))
        image.alpha_composite(halo.filter(ImageFilter.GaussianBlur(5*k)))
        c = big / 2
        ImageDraw.Draw(image).ellipse((c-8*k, c-8*k, c+8*k, c+8*k), fill="#F2C46D",
                                      outline="#FFF6E0", width=int(2.5*k))
        return image.resize((size, size), Image.Resampling.LANCZOS)
    return _player_base().rotate(-heading_step*5, resample=Image.Resampling.BICUBIC)
