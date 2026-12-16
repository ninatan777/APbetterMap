"""小地图匹配与跟踪。"""
from dataclasses import dataclass, replace
from functools import lru_cache
import math

import cv2
import numpy as np

CENTER = (153, 145)
RADIUS = 123
FRAME_SIZE = (310, 290)
FOG_VALUE = 60
FOG_MAX_CHANNEL_SPREAD = 24
FOG_TEXTURE_FLOOR = .5
FOG_TEXTURE_RELATIVE = .025
FOG_TEXTURE_WINDOW = (7, 7)
FOG_MIN_PATCH = 800
FOG_PADDING = (7, 7)
FOG_LIMIT = .60
MIN_USABLE_FRACTION = .30
FOG_STATE = "未探索区域"


def features(bgr, kind):
    if kind == "color":
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if kind == "gradient":
        return cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0),
                             cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return gray


def normalized(frame):
    return frame if frame.shape[1::-1] == FRAME_SIZE else cv2.resize(frame, FRAME_SIZE)


@lru_cache(maxsize=2)
def base_mask(radius=113):
    y, x = np.ogrid[:290, :310]
    r = (x - CENTER[0])**2 + (y - CENTER[1])**2
    mask = (r <= radius**2) & (r >= 39**2)
    mask &= ~((x < 61) & (y < 112))
    mask &= ~((x < 63) & (y > 216))
    return mask.astype(np.uint8)


def fog_mask(frame):
    """Find contiguous dark, locally flat patches in a normalized crop."""
    disc = base_mask().astype(bool)
    b, g, r = cv2.split(frame)
    value = cv2.max(cv2.max(b, g), r)
    spread = value - cv2.min(cv2.min(b, g), r)
    dark = (value < FOG_VALUE) & (spread <= FOG_MAX_CHANNEL_SPREAD) & disc
    if np.count_nonzero(dark) < FOG_MIN_PATCH:
        return np.zeros_like(dark, dtype=np.uint8)
    pixels = frame.astype(np.float32)
    mean = cv2.blur(pixels, FOG_TEXTURE_WINDOW)
    variance = cv2.blur(pixels * pixels, FOG_TEXTURE_WINDOW) - mean * mean
    # Darkening reduces terrain contrast. Scale the tolerance with local brightness.
    tolerance = FOG_TEXTURE_FLOOR + FOG_TEXTURE_RELATIVE * mean.max(axis=2)
    flat = dark & (variance.max(axis=2) <= tolerance**2)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(flat.astype(np.uint8))
    large = stats[:, cv2.CC_STAT_AREA] >= FOG_MIN_PATCH
    large[0] = False
    return cv2.dilate(large[labels].astype(np.uint8), np.ones(FOG_PADDING, np.uint8)) & disc


def fog_fraction(roi):
    return np.count_nonzero(fog_mask(normalized(roi))) / np.count_nonzero(base_mask())


def clean_mask(frame, fog, radius=113):
    # Bright HUD glyphs and gold quest markers can otherwise dominate NCC.
    b, g, r = cv2.split(frame)
    glyphs = ((np.minimum(np.minimum(b, g), r) > 210) |
              ((r > 215) & (g > 160) & (b < 140))).astype(np.uint8)
    return base_mask(radius) & (1 - cv2.dilate(glyphs, np.ones((7, 7), np.uint8))) & (1 - fog)


@dataclass(frozen=True)
class Fix:
    region: str
    x: float
    y: float
    scale: float
    score: float
    margin: float | None = 0


class Matcher:
    def __init__(self, maps, kind="gray"):
        self.kind = kind
        self.levels = {
            region: {d: (features(bgr, kind), cov, x, y)
                     for d, (bgr, cov, x, y) in data.levels.items()}
            for region, data in maps.items()
        }

    @staticmethod
    def template(frame, scale, factor, kind, radius=113, *, clean=None):
        # Resize around the exact minimap center.
        ratio = scale / factor
        half = round(114 * ratio)
        size = 2 * half + 1
        if clean is None:
            clean = clean_mask(frame, fog_mask(frame), radius)
        if np.count_nonzero(clean) < MIN_USABLE_FRACTION * np.count_nonzero(base_mask(radius)):
            clean = np.zeros_like(clean)
        if ratio < 1:
            frame = cv2.GaussianBlur(frame, (0, 0), max(.35, .45 / ratio))
        transform = np.float32([[ratio, 0, half - CENTER[0]*ratio],
                                [0, ratio, half - CENTER[1]*ratio]])
        warped = cv2.warpAffine(frame, transform, (size, size))
        mask = cv2.warpAffine(clean, transform, (size, size), flags=cv2.INTER_NEAREST)
        return features(warped, kind), mask, half

    def peaks(self, region, factor, scale, template, around=None, count=1, distinct=44):
        image, coverage, ox, oy = self.levels[region][factor]
        target, mask, half = template
        h, w = image.shape[:2]
        left = top = 0
        if around:
            x, y, radius = around
            x, y = x / factor - ox, y / factor - oy
            pad = math.ceil(radius / factor) + half
            left, top = max(0, int(x) - pad), max(0, int(y) - pad)
            w, h = min(w, int(x) + pad + 1), min(h, int(y) + pad + 1)
        source = image[top:h, left:w]
        if min(source.shape[:2]) < target.shape[0] or not mask.any():
            return []
        score = cv2.matchTemplate(source, target, cv2.TM_CCOEFF_NORMED, mask=mask)
        cov = coverage[top:h, left:w]
        if cov.min() < 255:
            valid = cv2.matchTemplate(cov, mask, cv2.TM_CCORR)
            score[valid < 255 * int(mask.sum()) * .97] = -np.inf
        if around:
            yy, xx = np.ogrid[:score.shape[0], :score.shape[1]]
            score[(xx+left+half-x)**2 + (yy+top+half-y)**2 > (radius/factor)**2] = -np.inf
        score[~np.isfinite(score) | (score > 1.001)] = -np.inf
        hits = []
        for _ in range(count):
            _, value, _, (x, y) = cv2.minMaxLoc(score)
            if not np.isfinite(value):
                break
            hits.append(Fix(region, (x+left+ox+half)*factor,
                            (y+top+oy+half)*factor, scale, value))
            cv2.circle(score, (x, y), max(1, round(distinct/factor)), -np.inf, -1)
        return hits

    @staticmethod
    def distinct(hits, count, radius=44):
        unique = []
        for hit in sorted(hits, key=lambda fix: fix.score, reverse=True):
            if all(hit.region != old.region or math.hypot(hit.x-old.x, hit.y-old.y) > radius
                   for old in unique):
                unique.append(hit)
                if len(unique) == count:
                    break
        return unique

    @staticmethod
    def best(hits):
        distinct = Matcher.distinct(hits, 2)
        if not distinct:
            return None
        first = distinct[0]
        return replace(first, margin=first.score - distinct[1].score if len(distinct) > 1 else None)

    def global_search(self, frame, scales, region=None, refine_scale=False, *, clean=None):
        frame = normalized(frame)
        if clean is None:
            clean = clean_mask(frame, fog_mask(frame))
        regions = [region] if region in self.levels else list(self.levels) if not region else []
        hits = []
        for scale in scales:
            template = self.template(frame, scale, 8, self.kind, clean=clean)
            for name in regions:
                hits.extend(self.peaks(name, 8, scale, template, count=3))
        refined = []
        for hit in self.distinct(hits, 6):
            ratios = (.94, 1, 1.06) if refine_scale else (1,)
            for ratio in ratios:
                scale = hit.scale * ratio
                tpl = self.template(frame, scale, 2, self.kind, clean=clean)
                refined.extend(self.peaks(hit.region, 2, scale, tpl, (hit.x, hit.y, 24)))
        return self.best(refined)

    def reacquire(self, frame, last, radius, *, clean=None):
        template = self.template(normalized(frame), last.scale, 2, self.kind, clean=clean)
        hits = self.peaks(last.region, 2, last.scale, template,
                          (last.x, last.y, radius), count=2)
        return self.best(hits)

    def continuity(self, frame, last, radius, ratios=(1,), *, clean=None):
        frame = normalized(frame)
        if clean is None:
            clean = clean_mask(frame, fog_mask(frame))
        masks = (clean, clean & base_mask(CONTINUITY_TEMPLATE_RADII[1]))
        around = last.x, last.y, radius
        hits = []
        for ratio in ratios:
            scale = last.scale * ratio
            for template_radius, mask in zip(CONTINUITY_TEMPLATE_RADII, masks):
                tpl = self.template(frame, scale, 2, self.kind, template_radius, clean=mask)
                hits.extend(self.peaks(last.region, 2, scale, tpl, around, count=3))
        return self.best(hits)

    def local(self, frame, last, radius, *, clean=None):
        frame = normalized(frame)
        if clean is None:
            clean = clean_mask(frame, fog_mask(frame))
        scale = last.scale
        tpl = self.template(frame, scale, 2, self.kind, clean=clean)
        hit = next(iter(self.peaks(last.region, 2, scale, tpl, (last.x, last.y, radius))), None)
        if hit and hit.score < TRACK_SCORE:
            # Rim haze can move independently of the terrain. Retry inside the ring
            # with a higher confidence requirement and a tight local search.
            interior = self.template(frame, scale, 2, self.kind, 95, clean=clean & base_mask(95))
            retry = self.peaks(last.region, 2, scale, interior, (last.x, last.y, min(radius, 28)))
            if retry and retry[0].score >= .55:
                return retry[0]
        return hit



SCALES = (1.70, 1.74, 1.78)
GLOBAL_SCORE = .52
GLOBAL_MARGIN = .055
STRONG_SCORE = .62
STRONG_MARGIN = .1
TRACK_SCORE = .47
WEAK_TRACK_SCORE = .40
RELOCK_SCORE = .42
CONTINUITY_MARGIN = .08
CONTINUITY_TEMPLATE_RADII = (113, 95)
RELOCK_SCALE_RATIOS = (1, .96, 1.04)
RELOCK_INTERVAL = .5
RELOCK_MAX_GAP = 1.25
RELOCK_SAMPLES = 3
RELOCK_MAX_AGE = 60
PROVISIONAL_OVERRIDE_SLACK = 60  # 临时定位被远处弱结果覆盖前允许的额外距离（z7 像素）
RELOCK_BASE_RADIUS = 90
RELOCK_MAX_RADIUS = 700
RELOCK_MULTI_SCALE_RADIUS = 300
MAX_SPEED = 70  # z7 像素/秒
SEARCH_INTERVAL = 1.0
RECOVERY_SEARCH_COOLDOWN = 4.0
TEMPORAL_SCORE = .58
TEMPORAL_MARGIN = .02
TEMPORAL_SAMPLES = 3
TEMPORAL_SPAN = 2.0
TEMPORAL_MOTION_PAD = 30
TRACK_HOLD = 1.0
WIDE_SCALES = (1.50, 1.56, 1.62, 1.68, 1.74, 1.80, 1.86, 1.92, 1.98, 2.00)


def eligible(fix):
    return bool(fix and fix.score >= GLOBAL_SCORE
                and (fix.margin is None or fix.margin >= GLOBAL_MARGIN))


def strong(fix):
    return bool(fix and fix.score >= STRONG_SCORE
                and fix.margin is not None and fix.margin >= STRONG_MARGIN)


def temporal_peak(fix):
    return bool(fix and fix.score >= TEMPORAL_SCORE
                and fix.margin is not None and fix.margin >= TEMPORAL_MARGIN)


def locally_unique(fix, score):
    return (isinstance(fix, Fix) and fix.score >= score
            and fix.margin is not None and fix.margin >= CONTINUITY_MARGIN)


@lru_cache(maxsize=1)
def ring_coordinates():
    angle = np.linspace(0, 2*np.pi, 240, endpoint=False)
    return [(np.float32([CENTER[0]+r*np.cos(angle)]),
             np.float32([CENTER[1]+r*np.sin(angle)]))
            for r in (RADIUS-4, RADIUS-1, RADIUS, RADIUS+3)]


def visibility_quadrants(frame):
    gray = cv2.cvtColor(normalized(frame), cv2.COLOR_BGR2GRAY).astype(np.float32)
    outer_left, ridge_left, ridge_right, outer_right = (
        cv2.remap(gray, x, y, cv2.INTER_LINEAR) for x, y in ring_coordinates())
    ridge = np.maximum(ridge_left, ridge_right) - (outer_left+outer_right)*.5
    # A ring must span multiple quadrants, even when a HUD element interrupts it.
    quadrants = (ridge.reshape(4, -1) > 3).mean(axis=1)
    return tuple(map(float, quadrants))


def minimap_visible(frame):
    return sum(value >= .35 for value in visibility_quadrants(frame)) >= 3


class Tracker:
    """The caller supplies sample time and may run global matching separately."""
    def __init__(self, matcher, region=None):
        self.matcher = matcher
        self.region = region
        self.last_fix = None
        self.last_fix_time = None
        self.confirmed_fix = self.confirmed_fix_time = None
        self.matchable = False
        self.prepared_frame = self.prepared_clean = self.prepared_fog = self.prepared_norm = None
        # Provisional fixes keep global search active until it confirms a fix.
        self.provisional = False
        self.next_recovery = -math.inf
        self.visible = None
        self.fogged = False
        self.last_search_s = self.candidate_search_s = 0
        self.search_outcome = None
        self.search_misses = 0
        self.lose()

    def lose(self, *, preserve_global=True):
        self.interrupted_anchor = None
        if not (preserve_global and self.provisional):
            self.candidate = self.temporal = None
            self.next_global = -math.inf
            self.global_interval = SEARCH_INTERVAL
            self.try_last_region = True
            self.search_misses = 0
        elif self.candidate or self.temporal:
            self.try_last_region = False
        if self.provisional:
            self.last_fix, self.last_fix_time = self.confirmed_fix, self.confirmed_fix_time
        self.provisional = False
        self.recovery_hits = None
        self.retry_deadline = None
        self.anchor = self.local_candidate = None
        self.relock_scale_index = 0
        self.next_local = self.next_continuity = self.next_weak_check = -math.inf
        self.weak_verified = False
        self.lost_since = None

    @property
    def search_region(self):
        if self.region is None and not self.provisional and self.try_last_region and self.last_fix:
            return self.last_fix.region
        return self.region

    def lock(self, fix, now):
        self.last_fix = fix
        self.last_fix_time = now
        self.anchor = fix, now
        self.search_misses = 0
        if not self.provisional:
            self.confirmed_fix, self.confirmed_fix_time = fix, now

    @property
    def pair_age(self):
        return min(8, max(2, 2 * self.global_interval
                          + 2 * max(self.last_search_s, self.candidate_search_s)))

    @property
    def freshness(self):
        return min(10, max(5, 2 * self.global_interval + 2 * self.last_search_s))

    def verify_search(self, vote, frame, now, captured, region):
        verified = None
        if eligible(vote) or temporal_peak(vote):
            radius = 10 + MAX_SPEED * (now - captured)
            if self.prepared_clean is not None and frame is self.prepared_frame:
                hit = self.matcher.local(frame, vote, radius, clean=self.prepared_clean)
            else:
                hit = self.matcher.local(frame, vote, radius)
            if (hit and hit.score >= TRACK_SCORE
                    and math.hypot(hit.x - vote.x, hit.y - vote.y) <= radius):
                verified = vote
        if self.finish_search(verified, captured, region, completed=now if now > captured else None):
            self.lock(hit, now)
            return hit
        if (eligible(vote) or temporal_peak(vote)) and verified is None:
            self.search_outcome = "verify-failed"
        return None

    def finish_search(self, vote, captured, region, *, completed=None):
        now = captured if completed is None else completed
        deadline, self.retry_deadline = self.retry_deadline, None
        verifying = (self.candidate is not None
                     and captured - self.candidate[1] <= self.pair_age)
        # The automatic last-region probe cannot establish a global top-1.
        fix = self.offer_global(vote, captured, temporal_scope=region == self.region)
        if fix is not None:
            self.search_misses = 0
        elif (not self.anchor or self.provisional) and not self.candidate and not self.temporal:
            self.search_misses += 1
        if (self.temporal and not self.candidate) or self.search_outcome == "temporal":
            self.global_interval = SEARCH_INTERVAL
            self.next_global = max(now, captured + SEARCH_INTERVAL)
            return fix
        if (not self.anchor or self.provisional) and (not self.candidate or verifying):
            if self.region is None and region is not None:
                self.try_last_region = False
            elif deadline is not None:
                # An extra probe must not push back the regular search on a miss.
                self.next_global = deadline
            else:
                self.global_interval = min(4, 2 * self.global_interval)
                self.next_global = now + self.global_interval
        elif completed is not None and self.candidate:
            self.next_global = now
        return fix

    def temporal_agreement(self, fix, captured, allowed):
        previous, self.temporal = self.temporal, None
        if not allowed or not temporal_peak(fix):
            return False
        first, count = captured, 1
        if previous:
            old, old_time, start, samples = previous
            dt = captured - old_time
            if (old.region == fix.region and 0 < dt <= self.pair_age
                    and math.hypot(fix.x-old.x, fix.y-old.y) <= MAX_SPEED*dt+TEMPORAL_MOTION_PAD):
                first, count = start, samples + 1
        self.temporal = fix, captured, first, count
        return count >= TEMPORAL_SAMPLES and captured - first >= TEMPORAL_SPAN

    def offer_global(self, fix, captured, *, temporal_scope=True):
        if self.anchor and not self.provisional:
            return None
        previous = self.candidate
        self.candidate = None
        self.search_outcome = "weak"
        temporal = self.temporal_agreement(fix, captured, temporal_scope)
        if not eligible(fix) and not temporal:
            return None
        consistent = False
        if previous:
            old, old_time = previous
            dt = captured - old_time
            consistent = (old.region == fix.region and 0 < dt <= self.pair_age
                          and math.hypot(fix.x-old.x, fix.y-old.y) <= MAX_SPEED*dt+20)
        if self.anchor and not strong(fix):
            # 临时定位仍在被本地跟踪：远处的弱结果（哪怕配对/连续第一）不能抢走它。
            # 真传送时本地跟踪会先失败，锚点丢掉后再按正常规则配对。
            held, held_time = self.anchor
            if (held.region != fix.region or math.hypot(fix.x-held.x, fix.y-held.y)
                    > 10 + MAX_SPEED*max(0, captured-held_time) + PROVISIONAL_OVERRIDE_SLACK):
                self.candidate = fix, captured
                self.candidate_search_s = self.last_search_s
                return None
        if strong(fix) or consistent or temporal:
            self.search_outcome = "accepted" if strong(fix) else "paired" if consistent else "temporal"
            self.temporal = None
            self.provisional = not (strong(fix) or consistent)
            self.recovery_hits = None
            self.local_candidate = None
            self.lock(fix, captured)
            return fix
        self.candidate = fix, captured
        self.candidate_search_s = self.last_search_s
        return None

    def search_scales(self):
        # Preserve a wide-search peak through verification, or the last
        # confirmed scale while recovering from weak local tracking.
        evidence = self.candidate or self.temporal
        hint = evidence[0] if evidence else None
        if not hint and self.recovery_hits is not None:
            hint = self.confirmed_fix
        if hint and hint.scale not in SCALES:
            return (*SCALES, hint.scale)
        return SCALES

    def search_due(self, now):
        if now >= self.next_global:
            self.next_global = now + SEARCH_INTERVAL
            return True
        if (self.provisional and self.recovery_hits == 2 and now >= self.next_recovery
                and self.next_global - now >= SEARCH_INTERVAL):
            # Keep temporal samples spaced even if a competing candidate
            # has put ordinary verification into multi-second backoff.
            evidence = self.candidate or self.temporal
            if evidence and now - evidence[1] < SEARCH_INTERVAL:
                return False
            self.retry_deadline = self.next_global
            self.recovery_hits = 3  # One extra probe until the next weak sample.
            self.next_recovery = now + RECOVERY_SEARCH_COOLDOWN
            return True
        return False

    def try_continuity_relock(self, frame, now, **prepared):
        origin = self.confirmed_fix
        if origin is None or self.candidate:
            self.local_candidate = None
            return None
        age = now - self.confirmed_fix_time
        if not 0 < age <= RELOCK_MAX_AGE or now < self.next_continuity:
            return None
        self.next_continuity = now + RELOCK_INTERVAL
        reach = 10 + MAX_SPEED * age
        radius = min(RELOCK_MAX_RADIUS, RELOCK_BASE_RADIUS + MAX_SPEED * age)
        previous = self.local_candidate
        ratios = RELOCK_SCALE_RATIOS
        if radius > RELOCK_MULTI_SCALE_RADIUS:
            # Spread large-window scale probes across samples. While a candidate
            # is viable, keep testing its scale on subsequent samples.
            if previous:
                ratios = (previous[0].scale / origin.scale,)
            else:
                ratios = (ratios[self.relock_scale_index],)
                self.relock_scale_index = (self.relock_scale_index + 1) % len(RELOCK_SCALE_RATIOS)
        hit = self.matcher.continuity(frame, origin, radius, ratios, **prepared)
        self.local_candidate = None
        if (not locally_unique(hit, RELOCK_SCORE)
                or math.hypot(hit.x - origin.x, hit.y - origin.y) > reach):
            return None
        samples = 1
        if previous:
            old, captured, count = previous
            dt = now - captured
            if (0 < dt <= RELOCK_MAX_GAP
                    and math.hypot(hit.x - old.x, hit.y - old.y) <= 10 + MAX_SPEED * dt):
                samples += count
        if samples < RELOCK_SAMPLES:
            self.local_candidate = hit, now, samples
            return None
        self.provisional = True
        return hit

    def step(self, frame, now):
        self.prepared_frame = frame
        self.prepared_clean = self.prepared_fog = self.prepared_norm = None
        visible = frame is not None and minimap_visible(frame)
        interrupted = self.interrupted_anchor
        self.interrupted_anchor = None
        if (frame is not None and not visible and self.matchable and self.anchor
                and not self.provisional and self.last_fix == self.confirmed_fix):
            interrupted = self.anchor
        elif not visible:
            interrupted = None
        if visible != self.visible:
            if not visible or self.visible is not None:
                self.lose(preserve_global=False)
            self.visible = visible
        fogged = False
        matchable = visible
        prepared = {}
        if visible and isinstance(frame, np.ndarray):
            frame = normalized(frame)
            fog = fog_mask(frame)
            self.prepared_norm, self.prepared_fog = frame, fog
            area = np.count_nonzero(base_mask())
            fogged = np.count_nonzero(fog) >= FOG_LIMIT * area
            if not fogged:
                clean = clean_mask(frame, fog)
                self.prepared_clean = clean
                prepared = {"clean": clean}
                matchable = np.count_nonzero(clean) >= MIN_USABLE_FRACTION * area
        matchable = matchable and not fogged
        if fogged != self.fogged or (self.matchable and not matchable):
            self.lose(preserve_global=False)
        self.fogged, self.matchable = fogged, matchable
        if not visible:
            self.interrupted_anchor = interrupted
            return None, "小地图不可见", None
        if fogged:
            return None, FOG_STATE, None
        if not matchable:
            return None, "搜索中", None
        # After one missing HUD frame, use the old position only as a search
        # origin. Never publish it via the weak-tracking hold path.
        if interrupted:
            origin, captured = interrupted
            dt = now - captured
            if 0 < dt <= .5:
                radius = 10 + MAX_SPEED * dt
                hit = self.matcher.continuity(frame, origin, max(radius, RELOCK_BASE_RADIUS), **prepared)
                if (locally_unique(hit, TRACK_SCORE)
                        and math.hypot(hit.x-origin.x, hit.y-origin.y) <= radius):
                    self.lock(hit, now)
                    return hit, "已定位", "tracking"
        if self.anchor:
            previous, captured = self.anchor
            dt = now - captured
            if dt <= 0:
                return None, "搜索中", None
            if dt <= 1.2:
                radius = 10 + MAX_SPEED*dt
                hit = self.matcher.local(frame, previous, radius, **prepared)
                if (hit and hit.score >= TRACK_SCORE
                        and math.hypot(hit.x-previous.x, hit.y-previous.y) <= radius):
                    if self.recovery_hits is not None and self.recovery_hits < 2:
                        self.recovery_hits = min(2, self.recovery_hits + 1) if dt <= RELOCK_INTERVAL else 1
                    self.lock(hit, now)
                    return hit, "已定位", "tracking"
                if self.recovery_hits is not None:
                    self.recovery_hits = 0
                # Look for competitors beyond the motion gate before accepting
                # a weak peak inside it.
                if now >= self.next_weak_check:
                    self.next_weak_check = now + RELOCK_INTERVAL
                    weak = self.matcher.continuity(
                        frame, previous, max(radius, RELOCK_BASE_RADIUS), **prepared)
                    self.weak_verified = (locally_unique(weak, WEAK_TRACK_SCORE)
                                          and math.hypot(weak.x-previous.x, weak.y-previous.y) <= radius)
                else:
                    # Between uniqueness checks, require a fresh local peak.
                    weak = hit
                if (self.weak_verified and weak and weak.score >= WEAK_TRACK_SCORE
                        and math.hypot(weak.x-previous.x, weak.y-previous.y) <= radius):
                    if not self.provisional:
                        self.recovery_hits = 0
                    self.provisional = True
                    self.lock(weak, now)
                    return weak, "已定位", "tracking"
                if dt <= TRACK_HOLD:
                    return previous, "跟踪中(弱)", "tracking"
            self.lose()
            state, mode = "未定位", "tracking"
        else:
            state, mode = "搜索中", None
        origin = self.confirmed_fix
        if origin and now - self.confirmed_fix_time <= RELOCK_MAX_AGE:
            if self.lost_since is None:
                self.lost_since = now
            elapsed = now - self.lost_since
            hit = None
            if elapsed <= 3 and now >= self.next_local and not (self.candidate or self.temporal):
                # Retry once on the next 5 Hz sample after a transient HUD interruption.
                # Subsequent local retries keep the normal throttle and confidence checks.
                self.next_local = now + (.18 if elapsed == 0 else RELOCK_INTERVAL)
                hit = self.matcher.reacquire(frame, origin, 90 + 40 * elapsed, **prepared)
            # Require strong single-frame confidence outside the tracking radius.
            if not strong(hit):
                hit = self.try_continuity_relock(frame, now, **prepared)
            if hit:
                self.lock(hit, now)
                return hit, "已定位", "tracking"
        return None, state, mode

