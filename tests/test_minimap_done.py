from contextlib import ExitStack
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import app
from bsm import config, migrate, minimap_done as md, ui, widgets
from bsm.imageio import imwrite_any
from bsm.locator import CENTER, FRAME_SIZE, RADIUS, Fix, Matcher
from bsm.poi import CATEGORIES, POIIndex, Point
from bsm.store import UserStore
from bsm.theme import C, set_palette


def _draw_minimap_ring(frame):
    """在 310x290 画面上绘制可见的小地图亮环，满足 minimap_visible 判定。"""
    out = frame.copy()
    cv2.circle(out, CENTER, RADIUS + 3, (35, 38, 42), 3, cv2.LINE_AA)
    cv2.circle(out, CENTER, RADIUS - 3, (35, 38, 42), 3, cv2.LINE_AA)
    cv2.circle(out, CENTER, RADIUS, (215, 220, 225), 2, cv2.LINE_AA)
    return out


def _make_textured_map(seed=2026, size=640, ox=120, oy=80):
    """生成带多尺度色彩纹理与非零裁剪偏移 (ox, oy) 的合成 MapData (factor=2 & 8)。"""
    rng = np.random.default_rng(seed)
    base = rng.integers(55, 195, (size, size, 3), dtype=np.uint8)
    d2 = cv2.GaussianBlur(base, (7, 7), 1.6)
    for _ in range(90):
        cx = int(rng.integers(24, size - 24))
        cy = int(rng.integers(24, size - 24))
        rad = int(rng.integers(6, 28))
        color = tuple(int(c) for c in rng.integers(45, 185, 3))
        cv2.circle(d2, (cx, cy), rad, color, -1, cv2.LINE_AA)
    for _ in range(35):
        p1 = int(rng.integers(20, size - 20)), int(rng.integers(20, size - 20))
        p2 = int(rng.integers(20, size - 20)), int(rng.integers(20, size - 20))
        color = tuple(int(c) for c in rng.integers(60, 175, 3))
        cv2.line(d2, p1, p2, color, int(rng.integers(2, 6)), cv2.LINE_AA)
    cov = np.full((size, size), 255, dtype=np.uint8)
    full_d2 = np.zeros((size + oy + 64, size + ox + 64, 3), dtype=np.uint8)
    full_d2[oy:oy + size, ox:ox + size] = d2
    d8 = cv2.resize(full_d2, (full_d2.shape[1] // 4, full_d2.shape[0] // 4), interpolation=cv2.INTER_AREA)
    cov8 = np.zeros((full_d2.shape[0] // 4, full_d2.shape[1] // 4), dtype=np.uint8)
    cov8[oy // 4:(oy + size) // 4, ox // 4:(ox + size) // 4] = 255
    return SimpleNamespace(
        levels={2: (d2, cov, ox, oy), 8: (d8, cov8, 0, 0)},
        display={2: full_d2, 8: d8},
    )


def _make_flat_map(color=(88, 132, 96), size=640):
    d2 = np.full((size, size, 3), color, dtype=np.uint8)
    cov = np.full((size, size), 255, dtype=np.uint8)
    return SimpleNamespace(levels={2: (d2, cov, 0, 0)}, display={2: d2})


def _make_lush_grass_map(seed=2027, size=640):
    """生成鲜艳绿色草地与植被斑块底图，专门检验绿色草地背景防误报能力。"""
    rng = np.random.default_rng(seed)
    grass = np.empty((size, size, 3), dtype=np.uint8)
    grass[:, :, 0] = rng.integers(42, 76, (size, size), dtype=np.uint8)
    grass[:, :, 1] = rng.integers(145, 200, (size, size), dtype=np.uint8)
    grass[:, :, 2] = rng.integers(62, 108, (size, size), dtype=np.uint8)
    grass = cv2.GaussianBlur(grass, (7, 7), 1.3)
    for _ in range(70):
        cx = int(rng.integers(20, size - 20))
        cy = int(rng.integers(20, size - 20))
        rad = int(rng.integers(8, 26))
        shade = (int(rng.integers(38, 72)), int(rng.integers(155, 212)), int(rng.integers(58, 102)))
        cv2.circle(grass, (cx, cy), rad, shade, -1, cv2.LINE_AA)
    cov = np.full((size, size), 255, dtype=np.uint8)
    return SimpleNamespace(levels={2: (grass, cov, 0, 0)}, display={2: grass})


def _draw_challenge_icon(frame, cx, cy, *, check_kind=None):
    """在 (cx, cy) 绘制挑战原图标，可选叠加 'stroke'（纯绿对勾笔画）或 'badge'（绿底白勾小圆标）。"""
    cv2.circle(frame, (cx, cy), 10, (28, 26, 34), -1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 8, (175, 75, 132), -1, cv2.LINE_AA)
    cv2.line(frame, (cx - 4, cy - 4), (cx + 4, cy + 4), (242, 240, 248), 2, cv2.LINE_AA)
    cv2.line(frame, (cx + 4, cy - 4), (cx - 4, cy + 4), (242, 240, 248), 2, cv2.LINE_AA)
    if check_kind == "stroke":
        pts = np.array([[cx + 3, cy + 7], [cx + 6, cy + 10], [cx + 12, cy + 3]], dtype=np.int32)
        cv2.polylines(frame, [pts], False, (24, 42, 24), 4, cv2.LINE_AA)
        cv2.polylines(frame, [pts], False, (56, 234, 64), 2, cv2.LINE_AA)
    elif check_kind == "badge":
        bx, by = cx + 7, cy + 7
        cv2.circle(frame, (bx, by), 6, (24, 38, 24), -1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), 5, (46, 208, 54), -1, cv2.LINE_AA)
        pts = np.array([[bx - 3, by], [bx - 1, by + 2], [bx + 3, by - 2]], dtype=np.int32)
        cv2.polylines(frame, [pts], False, (246, 252, 246), 2, cv2.LINE_AA)


def _synthesize_live_frame(map_data, fix, *, gain=(1.0, 1.0, 1.0), bias=(0.0, 0.0, 0.0),
                           blur_sigma=0.0, noise_std=0.0, seed=1, with_ring=True):
    ref, _ = md.warp_reference_minimap(map_data, fix)
    arr = ref.astype(np.float32) * np.array(gain, dtype=np.float32) + np.array(bias, dtype=np.float32)
    if blur_sigma > 0:
        arr = cv2.GaussianBlur(arr, (3, 3), blur_sigma)
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        arr = arr + rng.normal(0.0, noise_std, arr.shape).astype(np.float32)
    frame = np.clip(arr, 0, 255).astype(np.uint8)
    # 中心画上玩家金色箭头（验证中心箭头存在时不影响安全环内的地形拟合与检测）
    cx, cy = CENTER
    arrow = np.array([[cx, cy - 10], [cx + 7, cy + 8], [cx, cy + 4], [cx - 7, cy + 8]], dtype=np.int32)
    cv2.fillPoly(frame, [arrow], (70, 200, 245))
    return _draw_minimap_ring(frame) if with_ring else frame


class MinimapGeometryAndVisionTests(unittest.TestCase):
    def test_subthreshold_match_keeps_absence_veto_without_reference_match(self):
        templates = md.GameIconTemplates()
        pixels = np.zeros((45, 45, 3), np.uint8)
        template = pixels[:12, :12]
        mask = np.ones((12, 12), np.uint8)
        scores = np.array([[.54, np.inf, np.nan]], np.float32)
        with (patch.object(templates, "templates_for", return_value=((template, mask),)),
              patch.object(cv2, "matchTemplate", return_value=scores) as match):
            hit, score, center = templates.match_with_center("宝箱", pixels, pixels, 22, 22)
        self.assertFalse(hit)
        self.assertIsNone(center)
        self.assertAlmostEqual(score, .54)
        match.assert_called_once()

    def test_projection_matches_locator_matcher_across_scales(self):
        fmap = _make_textured_map(seed=11, ox=140, oy=96)
        matcher = Matcher({"xysg": fmap})
        # 选择与 d2 网格对齐的中心以校验亚像素零偏差，同时覆盖多种缩放比例
        for scale in (1.56, 1.70, 1.74, 1.88):
            with self.subTest(scale=scale):
                half = round(114 * (scale / 2.0))
                fx = (140 + 260 + half) * 2.0
                fy = (96 + 250 + half) * 2.0
                true_fix = Fix("xysg", fx, fy, scale, 0.92, 0.25)
                frame = _synthesize_live_frame(fmap, true_fix, with_ring=True)
                hit = matcher.local(frame, Fix("xysg", fx + 6.0, fy - 4.0, scale, 0.8), radius=24)
                self.assertIsNotNone(hit)
                self.assertAlmostEqual(hit.x, fx, places=5)
                self.assertAlmostEqual(hit.y, fy, places=5)
                self.assertGreater(hit.score, 0.95)

                # 在底图指定地图坐标打一个亮斑，验证 project_to_minimap 投影与图像实际亮斑质心一致
                marker_map = _make_textured_map(seed=12, ox=140, oy=96)
                base_frame = md.warp_reference_minimap(marker_map, true_fix)[0]
                px = fx + 62.0 * scale
                py = fy - 34.0 * scale
                d2_bgr = marker_map.levels[2][0]
                cv2.circle(d2_bgr, (round(px / 2.0 - 140), round(py / 2.0 - 96)), 3, (255, 255, 255), -1)
                marked_frame = md.warp_reference_minimap(marker_map, true_fix)[0]
                diff = np.abs(marked_frame.astype(np.float32) - base_frame.astype(np.float32)).sum(axis=2)
                ys, xs = np.where(diff > 40.0)
                weights = diff[ys, xs]
                cx = float((xs * weights).sum() / weights.sum())
                cy = float((ys * weights).sum() / weights.sum())
                u, v = md.project_to_minimap(px, py, true_fix)
                self.assertLess(abs(cx - u), 0.75)
                self.assertLess(abs(cy - v), 0.75)

    def test_textured_map_triggers_when_absent_and_blocks_all_icon_styles_with_cooldown(self):
        fmap = _make_textured_map(seed=99)
        true_fix = Fix("xysg", 880.0, 820.0, 1.74, 0.82, 0.2)
        # 模拟 1.6 z7 像素的定位微抖动
        noisy_fix = Fix("xysg", 881.6, 818.8, 1.74, 0.74, 0.18)
        point = Point("c1", "山谷宝箱", "宝箱", 880.0 + 66.0 * 1.74, 820.0 - 18.0 * 1.74)
        targets = {"xysg": md.RegionTargets([point])}
        maps = {"xysg": fmap}

        # 1. 无图标（含逐通道亮度/对比度偏移 + 轻度模糊 + 高斯噪点）：连续 3 帧且 >= 0.50s 触发
        monitor = md.MinimapDoneMonitor()
        triggered = []
        for step in range(3):
            now = step * 0.25
            frame = _synthesize_live_frame(
                fmap, true_fix, gain=(0.86, 0.91, 0.83), bias=(18, 12, 24),
                blur_sigma=0.55, noise_std=3.0, seed=100 + step,
            )
            done_ids, summary = monitor.step(frame, noisy_fix, maps, targets, now)
            self.assertEqual(summary["absent"], 1)
            if step < 2:
                self.assertEqual(done_ids, ())
            triggered.extend(done_ids)
        self.assertEqual(triggered, ["c1"])

        # 2. 各类图标（含偏移 6-8 px 的白/金/彩/暗色图标）：坚决判为 present，清零计数并进入 1.2s 冷却
        u, v = md.project_to_minimap(point.x, point.y, true_fix)
        icon_cases = (
            ("white_offset", (240, 242, 245), (7, -4)),
            ("gold_offset", (55, 195, 245), (-6, 5)),
            ("vivid_cyan_offset", (235, 210, 40), (8, 2)),
            ("dark_offset", (28, 30, 26), (-7, -5)),
        )
        for name, bgr_color, (dx, dy) in icon_cases:
            with self.subTest(icon=name):
                mon = md.MinimapDoneMonitor()
                clean_frame = _synthesize_live_frame(
                    fmap, true_fix, gain=(0.90, 0.90, 0.90), bias=(14, 14, 14),
                    blur_sigma=0.4, noise_std=2.5, seed=7,
                )
                # 先累计 2 帧 absent（差 1 帧就要触发）
                for step in range(2):
                    ids, _ = mon.step(clean_frame, noisy_fix, maps, targets, step * 0.25)
                    self.assertEqual(ids, ())

                # 第 3 帧出现带偏移图标 -> 必须判为 present，清零并进入 1.2s 冷却
                icon_frame = clean_frame.copy()
                cv2.circle(icon_frame, (round(u) + dx, round(v) + dy), 7, bgr_color, -1, cv2.LINE_AA)
                ids, summary = mon.step(icon_frame, noisy_fix, maps, targets, 0.50)
                self.assertEqual(ids, ())
                self.assertEqual(summary["present"], 1)

                # 冷却期（0.50 ~ 1.70s）内即使图标消失，也绝不累计或触发
                for step in range(1, 5):
                    t = 0.50 + step * 0.25  # 0.75, 1.00, 1.25, 1.50 < 1.70
                    ids, _ = mon.step(clean_frame, noisy_fix, maps, targets, t)
                    self.assertEqual(ids, ())

                # 冷却期结束后（t >= 1.70），重新连续满 3 帧才触发
                for step in range(2):
                    ids, _ = mon.step(clean_frame, noisy_fix, maps, targets, 1.75 + step * 0.25)
                    self.assertEqual(ids, ())
                ids, _ = mon.step(clean_frame, noisy_fix, maps, targets, 1.75 + 2 * 0.25)
                self.assertEqual(ids, ("c1",))

    def test_flat_map_triggers_when_absent_and_blocks_icons(self):
        fmap = _make_flat_map(color=(86, 134, 94))
        fix = Fix("xysg", 640.0, 640.0, 1.70, 0.85, 0.2)
        point = Point("w1", "草地乌咪", "乌咪", 640.0 - 64.0 * 1.70, 640.0 + 15.0 * 1.70)
        targets = {"xysg": md.RegionTargets([point])}
        maps = {"xysg": fmap}

        # 有暗色偏移图标时坚决不触发（首帧判 present 后进入 1.2s 冷却跳过，每 5 帧冷却期满再次判 present）
        u, v = md.project_to_minimap(point.x, point.y, fix)
        monitor = md.MinimapDoneMonitor()
        for step in range(10):
            now = step * 0.25
            frame = _synthesize_live_frame(
                fmap, fix, gain=(0.92, 0.94, 0.90), bias=(12, 8, 15), noise_std=2.2, seed=200 + step
            )
            cv2.circle(frame, (round(u) + 6, round(v) - 6), 6, (50, 78, 55), -1, cv2.LINE_AA)
            ids, summary = monitor.step(frame, fix, maps, targets, now)
            self.assertEqual(ids, ())
            if step % 5 == 0:
                self.assertEqual(summary["present"], 1)
                self.assertEqual(summary["cooldown"], 0)
            else:
                self.assertEqual(summary["present"], 0)
                self.assertEqual(summary["cooldown"], 1)

        # 无图标平坦底图连续 3 帧自动触发
        monitor.reset()
        fired = []
        for step in range(3):
            frame = _synthesize_live_frame(
                fmap, fix, gain=(0.92, 0.94, 0.90), bias=(12, 8, 15), noise_std=2.2, seed=300 + step
            )
            ids, summary = monitor.step(frame, fix, maps, targets, step * 0.25)
            self.assertEqual(summary["absent"], 1)
            fired.extend(ids)
        self.assertEqual(fired, ["w1"])

    def test_optional_game_icon_template_matching_with_alpha_mask(self):
        with TemporaryDirectory() as tmp:
            icon_dir = Path(tmp)
            # 构造带 alpha 遮罩的 48x48 游戏图标模板（内部含低对比度纹理图案，模拟半透明微弱图标）
            icon = np.zeros((48, 48, 4), dtype=np.uint8)
            cv2.circle(icon, (24, 24), 19, (95, 125, 150, 255), -1)
            cv2.rectangle(icon, (14, 18), (34, 32), (145, 165, 185, 255), -1)
            cv2.line(icon, (14, 24), (34, 24), (65, 80, 95, 255), 3)
            cv2.circle(icon, (24, 24), 4, (175, 185, 195, 255), -1)
            for name in ("mapnode_firstchest", "mapnode_playable_01",
                         "mapnode_playable_02", "mapnode_wumi", "mapnode_oculus"):
                imwrite_any(icon_dir / f"{name}.png", icon)

            fmap = _make_textured_map(seed=55)
            fix = Fix("xysg", 860.0, 840.0, 1.74, 0.88, 0.2)
            point = Point("s1", "星律点", "星律", 860.0 + 64.0 * 1.74, 840.0 + 12.0 * 1.74)
            live = _synthesize_live_frame(fmap, fix, noise_std=1.5, seed=10)

            # 将图标缩放到 20x20 并以半透明 alpha 混合贴到偏移 (+7, -5) 处
            small = cv2.resize(icon, (20, 20), interpolation=cv2.INTER_AREA)
            u, v = md.project_to_minimap(point.x, point.y, fix)
            x0, y0 = round(u) + 7 - 10, round(v) - 5 - 10
            roi = live[y0:y0 + 20, x0:x0 + 20].astype(np.float32)
            alpha = (small[:, :, 3:4].astype(np.float32) / 255.0) * 0.65
            live[y0:y0 + 20, x0:x0 + 20] = np.clip(
                roi * (1.0 - alpha) + small[:, :, :3].astype(np.float32) * alpha, 0, 255
            ).astype(np.uint8)

            templates = md.GameIconTemplates(icon_dir)
            prep = md.prepare_minimap_frame(live, fix, fmap)
            obs = md.inspect_point_on_prepared(point, fix, prep, templates)
            self.assertEqual(obs.status, "present")
            self.assertEqual(obs.reason, "game_icon_template")
            self.assertGreaterEqual(obs.template_score, md.TEMPLATE_PRESENT_SCORE)


class ChallengeGreenCheckmarkTests(unittest.TestCase):
    def test_mint_badge_below_an_unfinished_challenge_is_not_its_check(self):
        fmap = _make_lush_grass_map()
        fix = Fix("fls", 720, 720, 1.7, .83, .2)
        point = Point("unfinished", "未完成挑战", "探索挑战", 720 + 58 * fix.scale, 720)
        x, y = map(round, md.project_to_minimap(point.x, point.y, fix))
        frame = _synthesize_live_frame(fmap, fix)
        _draw_challenge_icon(frame, x, y)
        cv2.circle(frame, (x + 6, y + 14), 5, (48, 56, 52), -1, cv2.LINE_AA)
        tick = np.array([(x + 3, y + 14), (x + 6, y + 16), (x + 9, y + 12)], np.int32)
        cv2.polylines(frame, [tick], False, (176, 232, 122), 2, cv2.LINE_AA)
        templates = Mock()
        templates.match_with_center.return_value = True, .81, (x, y)
        prepared = md.prepare_minimap_frame(frame, fix, fmap)
        self.assertEqual(md.inspect_point_on_prepared(point, fix, prepared, templates).status, "present")

    def test_challenge_stroke_and_badge_checkmarks_trigger_on_textured_and_lush_grass_maps(self):
        maps_to_test = (
            ("textured", _make_textured_map(seed=301)),
            ("lush_grass", _make_lush_grass_map(seed=302)),
        )
        fix = Fix("xysg", 680.0, 680.0, 1.74, 0.88, 0.2)
        noisy_fix = Fix("xysg", 681.4, 679.0, 1.74, 0.79, 0.18)

        for map_name, fmap in maps_to_test:
            for category in ("探索挑战", "挑战"):
                for check_kind, offset in (("stroke", (7, -5)), ("badge", (-6, 6))):
                    with self.subTest(map=map_name, category=category, check=check_kind):
                        pt = Point("ch-ok", category, category,
                                   680.0 + 62.0 * 1.74, 680.0 - 12.0 * 1.74)
                        u, v = md.project_to_minimap(pt.x, pt.y, fix)
                        icx, icy = round(u) + offset[0], round(v) + offset[1]
                        targets = {"xysg": md.RegionTargets([pt])}
                        mon = md.MinimapDoneMonitor()
                        fired = []
                        for step in range(3):
                            frame = _synthesize_live_frame(
                                fmap, fix, gain=(0.94, 0.97, 0.92), bias=(10, 6, 12),
                                blur_sigma=0.35, noise_std=2.0, seed=400 + step,
                            )
                            _draw_challenge_icon(frame, icx, icy, check_kind=check_kind)
                            prep = md.prepare_minimap_frame(frame, noisy_fix, fmap)
                            obs = md.inspect_point_on_prepared(pt, noisy_fix, prep)
                            self.assertEqual((obs.status, obs.reason), ("absent", "challenge_green_check"))
                            ids, _ = mon.step(frame, noisy_fix, {"xysg": fmap}, targets, step * 0.25)
                            fired.extend(ids)
                        self.assertEqual(fired, ["ch-ok"])

        # 同时保留完全无图标时的兼容完成判定，但禁止 clean_terrain 与 challenge_green_check 跨形态拼凑
        fmap = _make_textured_map(seed=303)
        pt = Point("ch-clean", "挑战", "挑战", 680.0 + 60.0 * 1.74, 680.0)
        u, v = md.project_to_minimap(pt.x, pt.y, fix)
        targets = {"xysg": md.RegionTargets([pt])}
        clean_frame = _synthesize_live_frame(fmap, fix, noise_std=1.5, seed=11)
        checked_frame = clean_frame.copy()
        _draw_challenge_icon(checked_frame, round(u), round(v), check_kind="badge")

        mon = md.MinimapDoneMonitor()
        for step in range(2):
            self.assertEqual(mon.step(clean_frame, fix, {"xysg": fmap}, targets, step * 0.25)[0], ())
        # 第 3 帧切换成另一种完成形态 -> 重新计数，不能在第 3 帧拼凑触发
        self.assertEqual(mon.step(checked_frame, fix, {"xysg": fmap}, targets, 0.50)[0], ())
        self.assertEqual(mon.step(checked_frame, fix, {"xysg": fmap}, targets, 0.75)[0], ())
        # 继续保持带绿勾满 3 帧（0.50 .. 1.00）后正常触发
        self.assertEqual(mon.step(checked_frame, fix, {"xysg": fmap}, targets, 1.00)[0], ("ch-clean",))

    def test_unfinished_challenge_on_lush_green_grass_never_false_triggers_and_enters_cooldown(self):
        grass_map = _make_lush_grass_map(seed=505)
        fix = Fix("xysg", 660.0, 660.0, 1.74, 0.90, 0.2)
        for category, offset in (("探索挑战", (7, -4)), ("挑战", (-8, 5)), ("探索挑战", (0, 0))):
            with self.subTest(category=category, offset=offset):
                pt = Point("ch-unfin", category, category, 660.0 + 64.0 * 1.74, 660.0 + 8.0 * 1.74)
                u, v = md.project_to_minimap(pt.x, pt.y, fix)
                icx, icy = round(u) + offset[0], round(v) + offset[1]
                targets = {"xysg": md.RegionTargets([pt])}
                mon = md.MinimapDoneMonitor()

                checked_frame = _synthesize_live_frame(grass_map, fix, noise_std=2.0, seed=12)
                _draw_challenge_icon(checked_frame, icx, icy, check_kind="stroke")
                # 先喂 2 帧带绿勾（差 1 帧完成）
                for step in range(2):
                    self.assertEqual(mon.step(checked_frame, fix, {"xysg": grass_map}, targets, step * 0.25)[0], ())

                # 第 3 帧为鲜绿草地上的未完成挑战图标（无绿勾）-> 绝不误报，必须判 present 并进入 1.2s 冷却
                unfin_frame = _synthesize_live_frame(grass_map, fix, noise_std=2.0, seed=13)
                _draw_challenge_icon(unfin_frame, icx, icy, check_kind=None)
                prep = md.prepare_minimap_frame(unfin_frame, fix, grass_map)
                obs = md.inspect_point_on_prepared(pt, fix, prep)
                self.assertEqual(obs.status, "present")

                ids, summary = mon.step(unfin_frame, fix, {"xysg": grass_map}, targets, 0.50)
                self.assertEqual(ids, ())
                self.assertEqual(summary["present"], 1)

                # 冷却期内（0.50 ~ 1.70s）即使换回带绿勾帧也不触发
                for step in range(1, 5):
                    ids, _ = mon.step(checked_frame, fix, {"xysg": grass_map}, targets, 0.50 + step * 0.25)
                    self.assertEqual(ids, ())

    def test_non_challenge_categories_and_green_interference_or_corner_occlusion_do_not_trigger(self):
        grass_map = _make_lush_grass_map(seed=606)
        fix = Fix("xysg", 700.0, 700.0, 1.74, 0.88, 0.2)
        base_x = 700.0 + 62.0 * 1.74
        base_y = 700.0 - 10.0 * 1.74
        u, v = md.project_to_minimap(base_x, base_y, fix)
        icx, icy = round(u) + 5, round(v) - 3

        # 1. 非挑战分类（宝箱、各系解谜、乌咪、星律）：即使右下角出现绿底白勾或纯绿勾，也一律判为 present 绝不触发
        badge_frame = _synthesize_live_frame(grass_map, fix, noise_std=1.8, seed=21)
        _draw_challenge_icon(badge_frame, icx, icy, check_kind="badge")
        prep_badge = md.prepare_minimap_frame(badge_frame, fix, grass_map)
        for cat in ("宝箱", "奇波解谜", "解谜(雷)", "解谜(风)", "解谜(水)", "乌咪", "星律"):
            with self.subTest(non_challenge=cat):
                pt = Point(f"nc-{cat}", cat, cat, base_x, base_y)
                obs = md.inspect_point_on_prepared(pt, fix, prep_badge)
                self.assertEqual(obs.status, "present")

        # 2. 整图标绿色风特效 / 四象限绿光干扰：被象限不对称校验拦截，判为 present 不触发
        pt_ch = Point("ch-fx", "探索挑战", "探索挑战", base_x, base_y)
        aura_frame = _synthesize_live_frame(grass_map, fix, noise_std=1.8, seed=22)
        _draw_challenge_icon(aura_frame, icx, icy, check_kind=None)
        cv2.circle(aura_frame, (icx, icy), 13, (55, 235, 65), 2, cv2.LINE_AA)
        obs_aura = md.inspect_point_on_prepared(
            pt_ch, fix, md.prepare_minimap_frame(aura_frame, fix, grass_map)
        )
        self.assertEqual(obs_aura.status, "present")

        # 3. 挑战图标右下角被迷雾或未覆盖底图遮挡（点位本身仍在安全区，但偏移后的图标右下角进入遮挡区）
        # 点位在 (u, v)，图标中心偏移 (+10, +8)，右下角延伸区落入底图未覆盖块 -> challenge_corner_occluded
        partial_map = _make_lush_grass_map(seed=606)
        cov = partial_map.levels[2][1]
        occl_icx, occl_icy = round(u) + 10, round(v) + 8
        corner_map_x = fix.x + (occl_icx + 14 - CENTER[0]) * fix.scale
        corner_map_y = fix.y + (occl_icy + 14 - CENTER[1]) * fix.scale
        cdx, cdy = round(corner_map_x / 2.0), round(corner_map_y / 2.0)
        cov[cdy - 4:cdy + 5, cdx - 4:cdx + 5] = 0
        shifted_badge_frame = _synthesize_live_frame(grass_map, fix, noise_std=1.5, seed=23)
        _draw_challenge_icon(shifted_badge_frame, occl_icx, occl_icy, check_kind="badge")
        obs_occl = md.inspect_point_on_prepared(
            pt_ch, fix, md.prepare_minimap_frame(shifted_badge_frame, fix, partial_map)
        )
        self.assertEqual((obs_occl.status, obs_occl.reason), ("inconclusive", "challenge_corner_occluded"))

        # 3b. 点位本身无迷雾，但偏移后的挑战图标右下角触及实时画面迷雾区 -> 同样返回 challenge_corner_occluded
        fog_corner_frame = shifted_badge_frame.copy()
        cv2.circle(fog_corner_frame, (occl_icx + 18, occl_icy + 26), 24, (24, 25, 27), -1)
        obs_fog_corner = md.inspect_point_on_prepared(
            pt_ch, fix, md.prepare_minimap_frame(fog_corner_frame, fix, grass_map)
        )
        self.assertEqual((obs_fog_corner.status, obs_fog_corner.reason),
                         ("inconclusive", "challenge_corner_occluded"))

        # 4. 本地存在 mapnode_playable_01.png 游戏图标模板时：未完成挑战命中模板判 present，加右下角绿勾后准确判完成
        with TemporaryDirectory() as tmp:
            icon_dir = Path(tmp)
            tpl = np.zeros((44, 44, 4), dtype=np.uint8)
            cv2.circle(tpl, (22, 22), 18, (28, 26, 34, 255), -1)
            cv2.circle(tpl, (22, 22), 15, (175, 75, 132, 255), -1)
            cv2.line(tpl, (14, 14), (30, 30), (242, 240, 248, 255), 3, cv2.LINE_AA)
            cv2.line(tpl, (30, 14), (14, 30), (242, 240, 248, 255), 3, cv2.LINE_AA)
            imwrite_any(icon_dir / "mapnode_playable_01.png", tpl)
            templates = md.GameIconTemplates(icon_dir)

            unfin = _synthesize_live_frame(grass_map, fix, noise_std=1.5, seed=24)
            _draw_challenge_icon(unfin, icx, icy, check_kind=None)
            obs_tpl_unfin = md.inspect_point_on_prepared(
                pt_ch, fix, md.prepare_minimap_frame(unfin, fix, grass_map), templates
            )
            self.assertEqual(obs_tpl_unfin.status, "present")

            done_with_tpl = unfin.copy()
            _draw_challenge_icon(done_with_tpl, icx, icy, check_kind="badge")
            obs_tpl_done = md.inspect_point_on_prepared(
                pt_ch, fix, md.prepare_minimap_frame(done_with_tpl, fix, grass_map), templates
            )
            self.assertEqual((obs_tpl_done.status, obs_tpl_done.reason),
                             ("absent", "challenge_green_check"))


class SafetyGuardsAndWhitelistTests(unittest.TestCase):
    def test_geometric_fog_coverage_and_score_guards_never_trigger(self):
        fmap = _make_textured_map(seed=77)
        fix = Fix("xysg", 900.0, 900.0, 1.74, 0.85, 0.2)
        clean_frame = _synthesize_live_frame(fmap, fix, noise_std=1.5, seed=3)

        def pt_at_uv(pid, u, v):
            return Point(
                pid, pid, "宝箱",
                fix.x + (u - CENTER[0]) * fix.scale,
                fix.y + (v - CENTER[1]) * fix.scale,
            )

        # 1. 中心箭头区 (r = 30 < 38) 与临界内侧 (r = 36 < 38)
        p_inner = pt_at_uv("inner", CENTER[0] + 30, CENTER[1])
        p_inner_edge = pt_at_uv("inner_edge", CENTER[0], CENTER[1] - 36)
        # 2. 外环边缘 (r = 90 > 88, r = 112 > 88)
        p_outer_edge = pt_at_uv("outer_edge", CENTER[0] + 90, CENTER[1])
        p_outer = pt_at_uv("outer", CENTER[0], CENTER[1] + 112)
        # 3. 左上 HUD 按钮邻近区：中心 (74, 118) -> r ≈ 83.5 <= 88，但左上侧圆盘触及 (x < 65 & y < 116)
        p_top_left_hud = pt_at_uv("tl_hud", 74, 118)
        # 4. 左下 HUD 按钮邻近区：中心 (76, 202) -> r ≈ 95.8 > 88（被外环禁区拦截）；以及按钮正中心 (50, 235)
        p_bottom_left_hud = pt_at_uv("bl_hud", 76, 202)
        p_bottom_left_btn = pt_at_uv("bl_btn", 50, 235)

        prep = md.prepare_minimap_frame(clean_frame, fix, fmap)
        self.assertIsNotNone(prep)
        self.assertEqual(md.inspect_point_on_prepared(p_inner, fix, prep).reason, "inner_arrow_zone")
        self.assertEqual(md.inspect_point_on_prepared(p_inner_edge, fix, prep).reason, "inner_arrow_zone")
        self.assertEqual(md.inspect_point_on_prepared(p_outer_edge, fix, prep).reason, "outer_ring_zone")
        self.assertEqual(md.inspect_point_on_prepared(p_outer, fix, prep).reason, "outer_ring_zone")
        self.assertEqual(md.inspect_point_on_prepared(p_top_left_hud, fix, prep).reason, "masked_or_fogged")
        self.assertEqual(md.inspect_point_on_prepared(p_bottom_left_hud, fix, prep).reason, "outer_ring_zone")
        self.assertEqual(md.inspect_point_on_prepared(p_bottom_left_btn, fix, prep).status, "inconclusive")
        self.assertFalse(md.safe_live_mask()[235, 50])
        self.assertFalse(md.safe_live_mask()[80, 40])

        # 5. 迷雾区防护：在右侧安全环造一片 >= 800 像素的平坦暗色未探索迷雾
        fog_frame = clean_frame.copy()
        cv2.circle(fog_frame, (CENTER[0] + 68, CENTER[1]), 22, (25, 26, 28), -1)
        p_fog = pt_at_uv("fog_pt", CENTER[0] + 68, CENTER[1])
        prep_fog = md.prepare_minimap_frame(fog_frame, fix, fmap)
        self.assertIsNotNone(prep_fog)
        obs_fog = md.inspect_point_on_prepared(p_fog, fix, prep_fog)
        self.assertEqual((obs_fog.status, obs_fog.reason), ("inconclusive", "masked_or_fogged"))

        # 6. 底图覆盖不全防护：将候选点附近的 coverage 置 0
        partial_map = _make_textured_map(seed=77)
        d2_cov = partial_map.levels[2][1]
        u_cov, v_cov = CENTER[0] + 65, CENTER[1] + 10
        p_uncov = pt_at_uv("uncov", u_cov, v_cov)
        cx_d2 = round(p_uncov.x / 2.0 - partial_map.levels[2][2])
        cy_d2 = round(p_uncov.y / 2.0 - partial_map.levels[2][3])
        d2_cov[cy_d2 - 6:cy_d2 + 7, cx_d2 - 6:cx_d2 + 7] = 0
        prep_partial = md.prepare_minimap_frame(clean_frame, fix, partial_map)
        self.assertIsNotNone(prep_partial)
        obs_uncov = md.inspect_point_on_prepared(p_uncov, fix, prep_partial)
        self.assertEqual((obs_uncov.status, obs_uncov.reason), ("inconclusive", "uncovered_reference"))

        # 7. 极低匹配分数 (score < MIN_FIX_SCORE=0.47) 连续喂 12 帧绝不触发；
        # 边界中低分 (0.47 <= score < 0.57) 在错位/高误差地形下绝不触发，仅紧密对齐地形才允许放行
        p_valid = pt_at_uv("valid_pos", CENTER[0] + 65, CENTER[1])
        low_fix = Fix("xysg", 900.0, 900.0, 1.74, 0.44, 0.1)
        monitor = md.MinimapDoneMonitor()
        targets = {"xysg": md.RegionTargets([
            p_inner, p_inner_edge, p_outer_edge, p_outer,
            p_top_left_hud, p_bottom_left_hud, p_fog, p_valid,
        ])}
        for step in range(12):
            ids, _ = monitor.step(clean_frame, low_fix, {"xysg": fmap}, targets, step * 0.40)
            self.assertEqual(ids, ())
        # 边界分数 0.51 搭配错位坐标（inlier_mae > LOW_SCORE_MAX_INLIER_MAE）必须被拒
        borderline_wrong_fix = Fix("xysg", 930.0, 925.0, 1.74, 0.51, 0.1)
        self.assertIsNone(md.prepare_minimap_frame(clean_frame, borderline_wrong_fix, fmap))
        # 边界分数 0.51 在真实对齐低纹理地形下（inlier_mae 极低）允许正常通过
        borderline_true_fix = Fix("xysg", 900.0, 900.0, 1.74, 0.51, 0.1)
        self.assertIsNotNone(md.prepare_minimap_frame(clean_frame, borderline_true_fix, fmap))

        # 正常高分 fix 下，所有禁区点连续喂 10 帧也绝不触发，只有合法安全区点 p_valid 触发
        monitor.reset()
        fired = []
        for step in range(10):
            ids, _ = monitor.step(fog_frame, fix, {"xysg": fmap}, targets, step * 0.40)
            fired.extend(ids)
        # p_valid 在 (CENTER[0]+65, CENTER[1]) 处正好位于 fog_frame 的迷雾内，因此连 p_valid 也不会误触发！
        self.assertEqual(fired, [])

    def test_strict_category_whitelist(self):
        expected_allowed = {
            "宝箱",
            "奇波解谜", "解谜(雷)", "解谜(风)", "解谜(水)",
            "探索挑战", "挑战",
            "乌咪",
            "星律",
        }
        self.assertEqual(md.MINIMAP_AUTO_CATEGORIES, expected_allowed)

        forbidden = (
            "宝箱刷新候选",
            "传送设施", "传送点", "星脉节点", "出生与传送落点",
            "地区首领", "观景点",
            "阅读物", "精装典籍", "信件",
            "奇波蛋", "奇波蛋刷新候选", "装饰蛋",
            "采集物", "闪光调查点", "建筑修复点", "元素祭坛",
            "场景玩法", "拍照点", "商店",
            "支线任务", "地区委托", "任务配置点", "NPC",
            "可捕捉奇波", "普通生物", "奇波候选出生位置",
            "自定义标记", "特殊奇波",
        )
        for cat in forbidden:
            self.assertNotIn(cat, md.MINIMAP_AUTO_CATEGORIES, cat)
        for cat in CATEGORIES:
            if cat not in expected_allowed:
                self.assertNotIn(cat, md.MINIMAP_AUTO_CATEGORIES, cat)

        fmap = _make_textured_map(seed=33)
        fix = Fix("xysg", 850.0, 850.0, 1.74, 0.88, 0.2)
        frame = _synthesize_live_frame(fmap, fix, noise_std=1.2, seed=9)

        all_categories = [*sorted(expected_allowed), *forbidden]
        points = [
            Point(f"id-{i}", cat, cat, fix.x + 64.0 * fix.scale, fix.y)
            for i, cat in enumerate(all_categories)
        ]
        # 即使把所有分类在 filters 中强制全部打开 True，白名单外的点也绝不能进入快照或被触发
        all_enabled_filters = {cat: True for cat in all_categories}
        snapshot = md.build_target_snapshot({"xysg": POIIndex(points)}, all_enabled_filters, {})
        snap_cats = {p.category for p in snapshot["xysg"].points}
        self.assertEqual(snap_cats, expected_allowed)

        # 即使绕过 build_target_snapshot 强行塞进 RegionTargets，MinimapDoneMonitor.step 也二次拦截非白名单点
        forced_targets = {"xysg": md.RegionTargets(points)}
        monitor = md.MinimapDoneMonitor()
        triggered_ids = set()
        for step in range(5):
            ids, _ = monitor.step(frame, fix, {"xysg": fmap}, forced_targets, step * 0.40)
            triggered_ids.update(ids)
        by_id = {p.id: p.category for p in points}
        self.assertEqual({by_id[pid] for pid in triggered_ids}, expected_allowed)

    def test_state_machine_requires_span_and_clears_stale_gaps(self):
        mon = md.MinimapDoneMonitor(confirm_frames=5, confirm_span=1.20, stale_gap=3.5)
        # 5 帧但总跨度仅 0.4s (< 1.20s) 不触发
        for step in range(5):
            self.assertFalse(mon.observe_status("xysg", "p1", "absent", step * 0.10))
        # 持续到 t = 1.20s 时满跨度才触发
        self.assertTrue(mon.observe_status("xysg", "p1", "absent", 1.20))

        # 累计 4 帧后间隔 3.6s (> 3.5s stale_gap)，旧计数清空，第 5 次只是新序列的第 1 帧
        for step in range(4):
            self.assertFalse(mon.observe_status("xysg", "p2", "absent", 10.0 + step * 0.30))
        self.assertFalse(mon.observe_status("xysg", "p2", "absent", 10.90 + 3.60))

    def test_corrupted_or_flashed_frame_fails_photometric_fit_and_interrupts_streak(self):
        fmap = _make_textured_map(seed=88)
        fix = Fix("xysg", 880.0, 860.0, 1.74, 0.85, 0.2)
        point = Point("p1", "测试宝箱", "宝箱", 880.0 + 62.0 * 1.74, 860.0)
        targets = {"xysg": md.RegionTargets([point])}
        maps = {"xysg": fmap}
        clean_frame = _synthesize_live_frame(fmap, fix, noise_std=1.5, seed=2)
        # 构造一张与该位置底图完全不符的强光/错位画面
        other_map = _make_textured_map(seed=999)
        bad_frame = _synthesize_live_frame(other_map, fix, gain=(1.3, 0.7, 1.2), bias=(40, -30, 50))
        self.assertIsNone(md.prepare_minimap_frame(bad_frame, fix, fmap))

        mon = md.MinimapDoneMonitor()
        for step in range(2):
            ids, _ = mon.step(clean_frame, fix, maps, targets, step * 0.25)
            self.assertEqual(ids, ())
        # 第 3 帧画面失配 -> 返回 inconclusive 并打断连续计数
        ids, summary = mon.step(bad_frame, fix, maps, targets, 0.50)
        self.assertEqual(ids, ())
        self.assertEqual(summary["inconclusive"], 1)
        # 下一帧恢复干净也不能拼凑成第 3 帧触发，必须重新满 3 帧
        ids, _ = mon.step(clean_frame, fix, maps, targets, 0.75)
        self.assertEqual(ids, ())


class WorkerAndUIIntegrationTests(unittest.TestCase):
    def test_worker_runs_without_ocr_and_respects_provisional_overlay_and_background_guards(self):
        fmap = _make_textured_map(seed=123, ox=120, oy=80)
        scale = 1.74
        half = round(114 * (scale / 2.0))
        fx = (120 + 260 + half) * 2.0
        fy = (80 + 250 + half) * 2.0
        true_fix = Fix("xysg", fx, fy, scale, 0.90, 0.25)
        frame = _synthesize_live_frame(fmap, true_fix, noise_std=1.0, seed=5)
        chest = Point("chest-1", "森林宝箱", "宝箱", fx + 64.0 * scale, fy)

        def run_worker_ticks(times, *, foreground=True, overlay_rect=None, provisional=False):
            worker = app.LiveWorker(10, "xysg")
            worker.tracking_maps = {"xysg": fmap}
            worker.auto_done_options = True, overlay_rect
            worker.minimap_done_targets = {"xysg": md.RegionTargets([chest])}
            worker.special_kibo_enabled = False
            worker.stop = Mock()
            worker.stop.is_set.side_effect = [*([False] * len(times)), True]
            worker.stop.wait = Mock(return_value=False)

            minimap_roi = (20, 20, 240, 240)
            capture = Mock(
                window_snapshot=(101, (0, 0, 1920, 1080), minimap_roi),
                client_key=(101, 1920, 1080, 1),
                circle=(140, 130, 110),
                circle_source="prior",
                is_foreground=foreground,
            )
            capture.grab.return_value = frame, None

            fake_tracker = Mock()
            fake_tracker.visible = True
            fake_tracker.matchable = True
            fake_tracker.provisional = provisional
            fake_tracker.candidate = None
            fake_tracker.temporal = None
            fake_tracker.search_due.return_value = False
            fake_tracker.prepared_frame = frame
            fake_tracker.prepared_clean = None
            fake_tracker.step.return_value = (true_fix, "已定位", "tracking")

            with (patch.object(app, "Tracker", return_value=fake_tracker),
                  patch.object(app, "SweepSampler") as sampler_cls,
                  patch.object(app, "perf_counter", side_effect=count(start=1.0, step=0.11))):
                # 模拟 Windows 中文 OCR 完全不可用
                sampler_cls.return_value.ocr = SimpleNamespace(unavailable=True)
                sampler_cls.return_value.mount = SimpleNamespace(state=SimpleNamespace(mounted=False))
                worker.track(capture, Mock(levels={"xysg": fmap.levels}), Mock())
            return worker, list(worker.drain())

        ticks = [0] * 18
        # 1. 临时定位 provisional=True：绝不触发
        _, events_prov = run_worker_ticks(ticks, provisional=True)
        self.assertFalse([e for e in events_prov if e[0] == "minimap_auto_done"])

        # 2. 悬浮窗遮挡小地图：绝不触发
        _, events_occ = run_worker_ticks(ticks, overlay_rect=(50, 50, 200, 200))
        self.assertFalse([e for e in events_occ if e[0] == "minimap_auto_done"])

        # 3. 游戏在后台：绝不触发
        _, events_bg = run_worker_ticks(ticks, foreground=False)
        self.assertFalse([e for e in events_bg if e[0] == "minimap_auto_done"])

        # 4. 正常前台已定位且 OCR 不可用：不依赖 OCR 照常触发 minimap_auto_done，并写入诊断信息
        worker_ok, events_ok = run_worker_ticks(ticks, foreground=True, overlay_rect=None, provisional=False)
        auto_events = [payload for kind, payload in events_ok if kind == "minimap_auto_done"]
        self.assertEqual(len(auto_events), 1)
        self.assertEqual(auto_events[0][:3], (0, "xysg", "chest-1"))
        recog = worker_ok.diagnostic_snapshot[3]["recognition"]
        self.assertTrue(recog["ocr_unavailable"])
        self.assertFalse(recog["minimap_auto_done_failed"])
        self.assertIsNotNone(recog["last_minimap_auto_done_sample"])
        # 保持原有契约不变
        self.assertEqual(set(worker_ok.sampling_errors), {"自动标记", "刷奇波识别"})
        self.assertEqual(len(worker_ok.auto_done_options), 2)

    def test_worker_isolates_minimap_exception_and_recovers_on_resume(self):
        fmap = _make_textured_map(seed=124)
        fix = Fix("xysg", 800.0, 800.0, 1.74, 0.9, 0.2)
        frame = _synthesize_live_frame(fmap, fix)
        worker = app.LiveWorker(10, "xysg")
        worker.tracking_maps = {"xysg": fmap}
        worker.auto_done_options = True, None
        worker.special_kibo_enabled = False
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, False, False, True]
        worker.stop.wait = Mock(return_value=False)

        capture = Mock(
            window_snapshot=(101, (0, 0, 1920, 1080), (20, 20, 240, 240)),
            client_key=(101, 1920, 1080, 1),
            circle=(140, 130, 110),
            circle_source="prior",
            is_foreground=True,
        )
        capture.grab.return_value = frame, None
        fake_tracker = Mock(visible=True, matchable=True, provisional=False,
                            candidate=None, temporal=None, prepared_frame=frame, prepared_clean=None)
        fake_tracker.search_due.return_value = False
        fake_tracker.step.return_value = (fix, "已定位", "tracking")

        with (patch.object(app, "Tracker", return_value=fake_tracker),
              patch.object(app, "SweepSampler") as sampler_cls,
              patch.object(app.minimap_done, "MinimapDoneMonitor") as mon_cls,
              patch.object(app, "perf_counter", side_effect=count(start=1.0, step=0.2)),
              self.assertLogs(level="ERROR") as logs):
            sampler_cls.return_value.ocr = SimpleNamespace(unavailable=False)
            sampler_cls.return_value.mount = SimpleNamespace(state=SimpleNamespace(mounted=False))
            step_mock = mon_cls.return_value.step
            step_mock.side_effect = [RuntimeError("boom"), ((), None)]
            worker.resume_sampling.put("自动标记")
            # 第 1 轮：resume_sampling 先消费 -> step 抛异常 -> minimap_done_failed=True
            # 第 2 轮：因 failed 跳过 step，我们在第 2 轮后测试手动放入 resume_sampling 能否恢复
            worker.track(capture, Mock(levels={"xysg": fmap.levels}), Mock())

        events = list(worker.drain())
        self.assertTrue(any(kind == "frame" for kind, _ in events))
        self.assertFalse(any(kind == "sampling_paused" for kind, _ in events))
        self.assertFalse(any(worker.sampling_errors.values()))
        self.assertTrue(worker.minimap_done_failed)
        self.assertEqual(len(logs.records), 1)

        # 发送 resume_sampling("自动标记") 后重新恢复为 False
        worker.stop.is_set.side_effect = [False, True]
        worker.resume_sampling.put("自动标记")
        with (patch.object(app, "Tracker", return_value=fake_tracker),
              patch.object(app, "SweepSampler") as sampler_cls,
              patch.object(app.minimap_done, "MinimapDoneMonitor") as mon_cls,
              patch.object(app, "perf_counter", side_effect=count(start=5.0, step=0.2))):
            sampler_cls.return_value.ocr = SimpleNamespace(unavailable=False)
            sampler_cls.return_value.mount = SimpleNamespace(state=SimpleNamespace(mounted=False))
            mon_cls.return_value.step.return_value = ((), None)
            worker.track(capture, Mock(levels={"xysg": fmap.levels}), Mock())
        self.assertFalse(worker.minimap_done_failed)
        mon_cls.return_value.step.assert_called_once()

    def test_ui_end_to_end_toggle_filter_hide_undo_and_batch_feedback(self):
        with ExitStack() as stack:
            temp = Path(stack.enter_context(TemporaryDirectory())).resolve()
            install = temp / "install"
            install.mkdir(parents=True)
            stack.enter_context(patch.object(config, "PATH", install / "config.json"))

            def make_store():
                s = UserStore(install / "data" / "user.json")
                s.data["onboarding_done"] = True
                s.data["dismissed_announcement_version"] = ui.VERSION
                return s

            stack.enter_context(patch.object(ui, "UserStore", make_store))
            stack.enter_context(patch.object(ui, "dark_title"))
            stack.enter_context(patch.object(ui, "ancestor"))
            stack.enter_context(patch.object(migrate, "_user_folders", return_value=()))
            stack.callback(set_palette, C.name)
            stack.callback(widgets.set_scale, widgets.SCALE)

            root = tk.Tk()
            root.withdraw()
            stack.callback(lambda: root.winfo_exists() and root.destroy())

            worker = app.LiveWorker(5, "fls")
            hotkey = SimpleNamespace(events=app.SimpleQueue(), start=lambda *_: True, stop=lambda: None)
            win = ui.MapWindow(root, config.load(), worker, Mock(), hotkey, hotkey)
            root.after_cancel(win.poll_timer)

            fix = Fix("fls", 3200.0, 4100.0, 1.74, 0.86, 0.2)
            chest1 = Point("c1", "城邦宝箱一", "宝箱", 3240.0, 4100.0)
            chest2 = Point("c2", "城邦宝箱二", "宝箱", 3250.0, 4110.0)
            puzzle_wind = Point("pw", "风之解谜", "解谜(风)", 3260.0, 4100.0)
            challenge = Point("ch", "限时挑战", "探索挑战", 3270.0, 4100.0)
            respawn_chest = Point("rc", "刷新宝箱候选", "宝箱刷新候选", 3245.0, 4100.0)
            teleport = Point("tp", "星脉传送点", "传送设施", 3230.0, 4100.0)
            book = Point("bk", "旧信件", "信件", 3235.0, 4100.0)

            def emit(*events):
                for ev in events:
                    worker.events.put(ev)
                if win.poll_timer is not None:
                    root.after_cancel(win.poll_timer)
                win.poll()
                root.after_cancel(win.poll_timer)
                win.poll_timer = None
                root.update_idletasks()

            win.region_picker.set("fls")
            win.choose("fls")
            emit(
                ("pois", {"fls": POIIndex([chest1, chest2, puzzle_wind, challenge,
                                           respawn_chest, teleport, book])}),
                ("frame", (win.generation, fix, "已定位", 3.0, 5.0, 45.0)),
            )

            # 快照只包含白名单且默认启用的 4 个点（绝不含宝箱刷新候选、传送设施、信件）
            self.assertEqual({p.id for p in worker.minimap_done_targets["fls"].points},
                             {"c1", "c2", "pw", "ch"})

            # 非白名单事件即使发到主窗口也会被二次校验拦截
            now = app.perf_counter()
            emit(
                ("minimap_auto_done", (win.generation, "fls", "rc", now)),
                ("minimap_auto_done", (win.generation, "fls", "tp", now)),
                ("minimap_auto_done", (win.generation, "fls", "bk", now)),
            )
            self.assertEqual(win.done, set())

            # 多点同时触发：c1 与 pw 同时完成，均记入 done 且状态栏汇总防刷屏
            now = app.perf_counter()
            emit(
                ("minimap_auto_done", (win.generation, "fls", "c1", now)),
                ("minimap_auto_done", (win.generation, "fls", "pw", now)),
            )
            self.assertEqual(win.done, {"c1", "pw"})
            self.assertEqual(win.done_feedback.get(), "✓ 自动标记：城邦宝箱一 等 2 处")
            self.assertEqual({p.id for p in worker.minimap_done_targets["fls"].points}, {"c2", "ch"})

            # Ctrl+Z 撤销最近一个（pw）：记入 auto_undone，不在候选快照中，也不会再次被自动标记
            win.undo_last()
            self.assertEqual(win.done, {"c1"})
            self.assertIn("pw", win.auto_undone["fls"])
            self.assertNotIn("pw", {p.id for p in worker.minimap_done_targets["fls"].points})
            emit(("minimap_auto_done", (win.generation, "fls", "pw", app.perf_counter())))
            self.assertEqual(win.done, {"c1"})

            # 快捷键一键撤销最近一次小地图自动标记（c1）：记入 auto_undone 且不重复标记
            # 先测试对 ch 的单点触发 + 快捷键 10 秒内一键取消完成
            emit(("minimap_auto_done", (win.generation, "fls", "ch", app.perf_counter())))
            self.assertEqual(win.done, {"c1", "ch"})
            self.assertTrue(win.undo_hotkey_mark(app.perf_counter()))
            self.assertEqual(win.done, {"c1"})
            self.assertIn("ch", win.auto_undone["fls"])
            emit(("minimap_auto_done", (win.generation, "fls", "ch", app.perf_counter())))
            self.assertEqual(win.done, {"c1"})

            # 图层筛选关闭「探索挑战」后，快照只剩 c2
            win.auto_undone["fls"].discard("ch")
            win.publish_minimap_done_targets()
            self.assertEqual({p.id for p in worker.minimap_done_targets["fls"].points}, {"c2", "ch"})
            win.store.data["filters"]["探索挑战"] = False
            win.layers_changed()
            self.assertEqual({p.id for p in worker.minimap_done_targets["fls"].points}, {"c2"})
            emit(("minimap_auto_done", (win.generation, "fls", "ch", app.perf_counter())))
            self.assertEqual(win.done, {"c1"})

            # 隐藏点位 c2 后，c2 移出快照且不响应事件
            win.select_point(chest2)
            win.hide_selected_point()
            self.assertNotIn("fls", worker.minimap_done_targets)
            emit(("minimap_auto_done", (win.generation, "fls", "c2", app.perf_counter())))
            self.assertEqual(win.done, {"c1"})

            # 恢复隐藏与图层筛选后，关闭 auto_done 总开关：快照立即清空且停止标记
            win.restore_hidden_points()
            win.store.data["filters"]["探索挑战"] = True
            win.layers_changed()
            self.assertEqual({p.id for p in worker.minimap_done_targets["fls"].points}, {"c2", "ch"})
            win.toggle_auto_done()
            self.assertFalse(worker.auto_done_options[0])
            self.assertEqual(worker.minimap_done_targets, {})
            emit(("minimap_auto_done", (win.generation, "fls", "c2", app.perf_counter())))
            self.assertEqual(win.done, {"c1"})


class RealWorldMinimapRobustnessTests(unittest.TestCase):
    @staticmethod
    def _terrain_edge(rock=False, offset=5):
        # scale=2 时底图与小地图一一对应。次要地形同时穿过外环与搜索圆。
        fix = Fix("fls", 640, 640, 2.0, .88)
        point = Point("edge", "交界", "奇波解谜", 520, 640)
        u, v = map(round, md.project_to_minimap(point.x, point.y, fix))
        x, y = point.x // 2, point.y // 2
        if rock:
            fmap = _make_flat_map((76, 194, 146))
            cv2.circle(fmap.display[2], (x - 5, y - 9), 7, (111, 189, 163), -1)
            frame = _synthesize_live_frame(fmap, fix)
            cv2.circle(frame, (u - 5, v - 9), 7, (133, 181, 165), -1)
        else:
            fmap = _make_flat_map((112, 183, 145))
            fmap.display[2][y - 24:y + 25, x - offset:x + 25] = (196, 218, 143)
            frame = _synthesize_live_frame(fmap, fix)
            frame[v - 24:v + 25, u - offset:u + 25] = (208, 220, 127)
        return fmap, fix, point, frame, u, v

    def test_empty_terrain_edge_with_two_color_biases_is_clean(self):
        for rock in (False, True):
            with self.subTest(rock=rock):
                fmap, fix, point, frame, _, _ = self._terrain_edge(rock)
                prepared = md.prepare_minimap_frame(frame, fix, fmap)
                obs = md.inspect_point_on_prepared(point, fix, prepared)
                self.assertEqual((obs.status, obs.reason), ("absent", "clean_terrain"))

    def test_terrain_edge_small_pillar_by_a_path_needs_matching_outer_samples(self):
        fmap = _make_flat_map((82, 189, 132))
        fix = Fix("fls", 640, 640, 2.0, .60)
        point = Point("pillar", "石碑", "奇波解谜", 520, 640)
        u, v = map(round, md.project_to_minimap(point.x, point.y, fix))
        cv2.line(fmap.display[2], (253, 292), (259, 345), (145, 221, 207), 4)
        cv2.circle(fmap.display[2], (262, 311), 4, (69, 156, 109), -1)
        frame = _synthesize_live_frame(fmap, fix)
        tinted = frame.copy()
        cv2.circle(tinted, (u + 2, v - 9), 4, (65, 141, 122), -1)
        prepared = md.prepare_minimap_frame(tinted, fix, fmap)
        self.assertEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")

        # 只在搜索圆内出现同样色块，外环石柱仍是原色，不能当作材质偏色。
        yy, xx = np.ogrid[:frame.shape[0], :frame.shape[1]]
        inside = (xx - u) ** 2 + (yy - v) ** 2 <= md.SEARCH_RADIUS ** 2
        frame[inside] = tinted[inside]
        prepared = md.prepare_minimap_frame(frame, fix, fmap)
        self.assertIsNotNone(prepared)
        self.assertNotEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")

    def test_terrain_edge_keeps_faint_and_offset_icons(self):
        for rock in (False, True):
            fmap, fix, point, frame, u, v = self._terrain_edge(rock)
            for dx, dy in ((0, 0), (-6, -6), (8, 2)):
                with self.subTest(rock=rock, offset=(dx, dy)):
                    overlay = frame.copy()
                    cv2.circle(overlay, (u + dx, v + dy), 6, (64, 68, 72), 2, cv2.LINE_AA)
                    cv2.line(overlay, (u + dx - 4, v + dy), (u + dx + 4, v + dy),
                             (232, 235, 240), 2, cv2.LINE_AA)
                    live = cv2.addWeighted(overlay, .30, frame, .70, 0)
                    prepared = md.prepare_minimap_frame(live, fix, fmap)
                    self.assertIsNotNone(prepared)
                    self.assertNotEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")

    def test_terrain_edge_cannot_choose_the_other_material_to_erase_an_icon(self):
        fmap, fix, point, frame, u, v = self._terrain_edge(offset=4)
        # 草岸上的小图标恰好等于草地底色加水侧色偏。逐像素取最小残差会抹掉它。
        cv2.circle(frame, (u - 7, v), 3, (113, 184, 129), -1)
        prepared = md.prepare_minimap_frame(frame, fix, fmap)
        self.assertIsNotNone(prepared)
        self.assertNotEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")

    def test_pool_edge_with_only_an_envelope_spike_is_clean(self):
        fix = Fix("fls", 640, 640, 2.0, .85)
        point = Point("pool", "池边", "奇波解谜", 520, 640)
        u, v = map(round, md.project_to_minimap(point.x, point.y, fix))
        fmap = _make_flat_map((118, 148, 79))
        fmap.display[2][296:345, 263:285] = (181, 174, 90)
        frame = _synthesize_live_frame(fmap, fix)
        # 浅蓝水池偏青，岸上有微弱纹理。包络突起约 8.1，原始色差突起约 7.4。
        frame[v - 24:v + 25, u + 3:u + 25] = (185, 174, 72)
        stripes = ((np.arange(49) + 1) // 2 % 2 * 2 - 1) * 3
        frame[v - 24:v + 25, u - 24:u + 3] = np.array([118, 148, 79]) + stripes[:, None, None]
        prepared = md.prepare_minimap_frame(frame, fix, fmap)
        self.assertEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")

    def test_light_terrain_keeps_faint_offset_outlines(self):
        fix = Fix("fls", 640, 640, 2.0, .85)
        point = Point("chest", "宝箱", "宝箱", 520, 640)
        u, v = map(round, md.project_to_minimap(point.x, point.y, fix))
        for color in ((183, 191, 164), (180, 174, 90)):
            fmap = _make_flat_map(color)
            frame = _synthesize_live_frame(fmap, fix)
            prepared = md.prepare_minimap_frame(frame, fix, fmap)
            self.assertEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")
            for dx, dy in ((0, 0), (-7, -5), (0, 9)):
                with self.subTest(color=color, offset=(dx, dy)):
                    # 偏心、淡色的单像素宝箱外框，平滑后几乎没有残差。
                    live = frame.copy()
                    x, y = u + dx, v + dy
                    cv2.rectangle(live, (x - 5, y - 4), (x + 5, y + 4), tuple(c - 10 for c in color), 1)
                    cv2.line(live, (x - 4, y - 3), (x + 4, y - 3), tuple(c + 10 for c in color), 1)
                    prepared = md.prepare_minimap_frame(live, fix, fmap)
                    self.assertIsNotNone(prepared)
                    self.assertNotEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")

    def test_sharper_existing_lines_on_tinted_ground_are_not_icon_strokes(self):
        fmap = _make_flat_map((130, 175, 132))
        fix = Fix("fls", 640, 640, 2.0, .85)
        point = Point("edge", "浅色地形", "奇波解谜", 520, 640)
        u, v = map(round, md.project_to_minimap(point.x, point.y, fix))
        # 实机与底图有相同的边线，实机偏蓝且线条对比度更高。
        for x in range(240, 282, 7):
            cv2.line(fmap.display[2], (x, 296), (x, 344), (122, 167, 124), 1)
        frame = _synthesize_live_frame(fmap, fix)
        frame[v - 24:v + 25, u - 24:u + 25] = (140, 175, 122)
        for x in range(u - 20, u + 22, 7):
            cv2.line(frame, (x, v - 24), (x, v + 24), (124, 159, 106), 1)
        prepared = md.prepare_minimap_frame(frame, fix, fmap)
        self.assertEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")

        # 新增的小图标有相邻明暗笔画，不能因为底图本身有线条而放行。
        for x in range(u + 3, u + 9, 2):
            cv2.line(frame, (x, v - 3), (x, v + 3), (151, 186, 133), 1)
            cv2.line(frame, (x + 1, v - 3), (x + 1, v + 3), (129, 164, 111), 1)
        prepared = md.prepare_minimap_frame(frame, fix, fmap)
        self.assertIsNotNone(prepared)
        self.assertNotEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")

    def test_terrain_edge_preserves_thin_strokes_lost_in_smoothing(self):
        fmap, fix, point, frame, u, v = self._terrain_edge(rock=True)
        for x in range(u - 9, u - 2, 2):
            cv2.line(frame, (x, v - 9), (x, v - 3), (120, 175, 155), 1)
        prepared = md.prepare_minimap_frame(frame, fix, fmap)
        self.assertIsNotNone(prepared)
        self.assertNotEqual(md.inspect_point_on_prepared(point, fix, prepared).status, "absent")

    def test_checked_neighbor_cannot_prove_an_overlapping_puzzle_is_done(self):
        fmap = _make_lush_grass_map()
        fix = Fix("fls", 720, 720, 1.74, .85, .2)
        puzzle = Point("puzzle", "花苞", "奇波解谜", 720 + 58 * fix.scale, 720)
        u, v = map(round, md.project_to_minimap(puzzle.x, puzzle.y, fix))
        for dx, dy in ((4, 0), (-5, 0), (0, 5), (3, -3)):
            for unfinished in (False, True):
                with self.subTest(offset=(dx, dy), unfinished=unfinished):
                    frame = _synthesize_live_frame(fmap, fix)
                    if unfinished:
                        cv2.circle(frame, (u, v), 6, (180, 235, 244), -1, cv2.LINE_AA)
                    _draw_challenge_icon(frame, u + dx, v + dy, check_kind="stroke")
                    prepared = md.prepare_minimap_frame(frame, fix, fmap)
                    self.assertIsNotNone(prepared)
                    self.assertNotEqual(md.inspect_point_on_prepared(puzzle, fix, prepared).status, "absent")

    @staticmethod
    def _apply_fov_cone_and_rim(frame, start_deg, end_deg, *, cone_alpha=0.26, rim_alpha=0.55):
        out = frame.astype(np.float32)
        yy, xx = np.ogrid[:FRAME_SIZE[1], :FRAME_SIZE[0]]
        rr = np.hypot(xx - CENTER[0], yy - CENTER[1])
        ang = np.degrees(np.arctan2(yy - CENTER[1], xx - CENTER[0])) % 360.0
        if start_deg < end_deg:
            in_cone = (ang >= start_deg) & (ang <= end_deg)
        else:
            in_cone = (ang >= start_deg) | (ang <= end_deg)
        in_cone &= (rr >= 18.0) & (rr <= 95.0)
        # 模拟游戏真实半透明白色视角扇形（越靠近中心越亮，外侧渐弱）
        fade = np.clip((100.0 - rr) / 70.0, 0.25, 1.0)
        w = np.where(in_cone, cone_alpha * fade, 0.0)[:, :, None]
        out = out * (1.0 - w) + 255.0 * w
        # 模拟游戏真实圆形小地图外圈半透明羽化（r >= 100 混入亮黄 3D 背景）
        rim = np.clip((rr - 99.0) / 16.0, 0.0, 1.0) * rim_alpha
        rim = np.where(rr <= 122.0, rim, 0.0)[:, :, None]
        bg = np.array([65.0, 205.0, 235.0], dtype=np.float32)
        out = out * (1.0 - rim) + bg * rim
        return _draw_minimap_ring(np.clip(out, 0, 255).astype(np.uint8))

    def test_fov_cone_is_inconclusive_without_cooldown_and_does_not_bias_other_sectors(self):
        fmap = _make_textured_map(seed=701)
        fix = Fix("fls", 880.0, 840.0, 1.70, 0.86, 0.25)
        # p_cone 在 225°（左上扇区，位于视角扇形内）；p_edge 紧贴 185° 扇形边界；p_clear 在 45°（右下扇区）
        p_cone = Point("p-cone", "扇形内乌咪", "乌咪",
                       fix.x - 46.0 * fix.scale, fix.y - 46.0 * fix.scale)
        p_edge = Point("p-edge", "扇形边界解谜", "奇波解谜",
                       fix.x - 52.0 * fix.scale, fix.y - 4.5 * fix.scale)
        p_clear = Point("p-clear", "扇形外宝箱", "宝箱",
                        fix.x + 46.0 * fix.scale, fix.y + 46.0 * fix.scale)
        base = _synthesize_live_frame(
            fmap, fix, gain=(0.94, 0.96, 0.92), bias=(12, 22, 20),
            blur_sigma=0.45, noise_std=2.0, seed=17, with_ring=False,
        )
        # 1. 游戏常规半透明白色视角扇形（cone_alpha=0.22）：前向建模后扇形内与边界处干净地形均可直接判 absent
        frame_normal = self._apply_fov_cone_and_rim(base, 185.0, 275.0, cone_alpha=0.22)
        prep_norm = md.prepare_minimap_frame(frame_normal, fix, fmap)
        self.assertIsNotNone(prep_norm)
        self.assertIsNone(prep_norm.fov_cone)
        self.assertEqual(md.inspect_point_on_prepared(p_cone, fix, prep_norm).status, "absent")
        self.assertEqual(md.inspect_point_on_prepared(p_edge, fix, prep_norm).status, "absent")
        self.assertEqual(md.inspect_point_on_prepared(p_clear, fix, prep_norm).status, "absent")

        # 2. 同一半透明扇形内若存在真实图标（即使压在扇形下方泛白），仍必须严格判 present（绝不误消）
        base_with_icon = base.copy()
        uc, vc = md.project_to_minimap(p_cone.x, p_cone.y, fix)
        cv2.circle(base_with_icon, (round(uc), round(vc)), 7, (50, 70, 95), -1, cv2.LINE_AA)
        cv2.circle(base_with_icon, (round(uc), round(vc)), 5, (75, 195, 240), -1, cv2.LINE_AA)
        frame_icon_cone = self._apply_fov_cone_and_rim(base_with_icon, 185.0, 275.0, cone_alpha=0.22)
        prep_icon_cone = md.prepare_minimap_frame(frame_icon_cone, fix, fmap)
        self.assertIsNotNone(prep_icon_cone)
        self.assertEqual(md.inspect_point_on_prepared(p_cone, fix, prep_icon_cone).status, "present")

        # 3. 极端强白过曝扇形（cone_alpha=0.58 > 安全建模上限 0.35）：保守回退为 inconclusive/fov_cone，
        # 不触发 present 冷却，且中途短暂扫过时保留已累计的 absent 计数
        frame_heavy = self._apply_fov_cone_and_rim(base, 185.0, 275.0, cone_alpha=0.58)
        frame_rotated = self._apply_fov_cone_and_rim(base, 320.0, 50.0, cone_alpha=0.58)
        prep_heavy = md.prepare_minimap_frame(frame_heavy, fix, fmap)
        self.assertIsNotNone(prep_heavy)
        obs_heavy = md.inspect_point_on_prepared(p_cone, fix, prep_heavy)
        obs_clear = md.inspect_point_on_prepared(p_clear, fix, prep_heavy)
        self.assertEqual((obs_heavy.status, obs_heavy.reason), ("inconclusive", "fov_cone"))
        self.assertEqual((obs_clear.status, obs_clear.reason), ("absent", "clean_terrain"))

        mon = md.MinimapDoneMonitor()
        targets = {"fls": md.RegionTargets([p_cone])}
        self.assertEqual(mon.step(frame_rotated, fix, {"fls": fmap}, targets, 0.0)[0], ())
        self.assertEqual(mon.step(frame_rotated, fix, {"fls": fmap}, targets, 0.25)[0], ())
        for t in (0.50, 0.75):
            ids, summary = mon.step(frame_heavy, fix, {"fls": fmap}, targets, t)
            self.assertEqual(ids, ())
            self.assertEqual(summary["present"], 0)
            self.assertEqual(summary["inconclusive"], 1)
        ids, summary = mon.step(frame_rotated, fix, {"fls": fmap}, targets, 1.00)
        self.assertEqual(ids, ("p-cone",))
        self.assertEqual(summary["absent"], 1)

    def test_local_color_drift_nearby_unrelated_icon_and_scale_mismatch_do_not_block_absent(self):
        fmap = _make_textured_map(seed=702)
        true_fix = Fix("fls", 900.0, 860.0, 1.70, 0.90, 0.25)
        # 模拟 WIDE_SCALES 量化误差（真实 1.70，定位锁在 1.74 -> 2.35% 比例误差）
        quant_fix = Fix("fls", 900.0, 860.0, 1.74, 0.78, 0.20)
        p_drift = Point("p-drift", "树冠乌咪", "乌咪",
                        true_fix.x - 64.0 * true_fix.scale, true_fix.y + 8.0 * true_fix.scale)
        p_neighbor = Point("p-nbr", "圆环星律", "星律",
                           true_fix.x + 42.0 * true_fix.scale, true_fix.y + 46.0 * true_fix.scale)

        frame = _synthesize_live_frame(
            fmap, true_fix, gain=(0.95, 0.98, 0.93), bias=(14, 24, 22),
            blur_sigma=0.45, noise_std=2.0, seed=31,
        )
        # 1. 在 p_drift 所在区域叠加平滑局域偏色（模拟黄绿树冠/半透明背景透色 BGR=[-13, +4, -5]）
        u_d, v_d = md.project_to_minimap(p_drift.x, p_drift.y, true_fix)
        yy, xx = np.ogrid[:FRAME_SIZE[1], :FRAME_SIZE[0]]
        blob = np.exp(-((xx - u_d) ** 2 + (yy - v_d) ** 2) / (2.0 * 22.0 ** 2))[:, :, None]
        drifted = np.clip(
            frame.astype(np.float32) + blob * np.array([-13.0, 4.0, -5.0], dtype=np.float32),
            0, 255,
        ).astype(np.uint8)
        # 2. 在 p_neighbor 下方 19px 处绘制无关金色巨型图标（外缘距中心 ~14px，模拟石环金色 ? 图标；旧 r=13 会被误伤）
        u_n, v_n = md.project_to_minimap(p_neighbor.x, p_neighbor.y, true_fix)
        cv2.circle(drifted, (round(u_n) - 5, round(v_n) + 19), 5, (70, 220, 245), -1, cv2.LINE_AA)

        prep = md.prepare_minimap_frame(drifted, quant_fix, fmap)
        self.assertIsNotNone(prep)
        obs_drift = md.inspect_point_on_prepared(p_drift, quant_fix, prep)
        obs_nbr = md.inspect_point_on_prepared(p_neighbor, quant_fix, prep)
        self.assertEqual((obs_drift.status, obs_drift.reason), ("absent", "clean_terrain"))
        self.assertEqual((obs_nbr.status, obs_nbr.reason), ("absent", "clean_terrain"))

        # 同样的局域偏色区域若真的存在未收集图标，仍坚决拦住判 present
        with_icon = drifted.copy()
        cv2.circle(with_icon, (round(u_d) + 3, round(v_d) - 2), 7, (235, 238, 242), -1, cv2.LINE_AA)
        prep_icon = md.prepare_minimap_frame(with_icon, quant_fix, fmap)
        obs_icon = md.inspect_point_on_prepared(p_drift, quant_fix, prep_icon)
        self.assertEqual(obs_icon.status, "present")

    def test_mint_green_challenge_checkmark_on_dark_badge_triggers(self):
        grass_map = _make_lush_grass_map(seed=703)
        fix = Fix("fls", 700.0, 700.0, 1.70, 0.88, 0.25)
        pt = Point("ch-mint", "奇波群落", "挑战", 700.0 + 58.0 * 1.70, 700.0 - 8.0 * 1.70)
        u, v = md.project_to_minimap(pt.x, pt.y, fix)
        icx, icy = round(u), round(v)

        frame = _synthesize_live_frame(grass_map, fix, noise_std=1.5, seed=41)
        # 白色挑战主体 + 游戏真实深灰圆底薄荷绿对勾（高 B 分量导致纯 gratio 仅 0.22-0.25）
        cv2.circle(frame, (icx, icy), 9, (34, 34, 38), -1, cv2.LINE_AA)
        cv2.circle(frame, (icx, icy), 7, (242, 245, 248), -1, cv2.LINE_AA)
        bx, by = icx + 8, icy + 9
        cv2.circle(frame, (bx, by), 5, (48, 56, 52), -1, cv2.LINE_AA)
        pts = np.array([[bx - 2, by], [bx, by + 2], [bx + 3, by - 2]], dtype=np.int32)
        cv2.polylines(frame, [pts], False, (176, 232, 122), 2, cv2.LINE_AA)

        prep = md.prepare_minimap_frame(frame, fix, grass_map)
        obs = md.inspect_point_on_prepared(pt, fix, prep)
        self.assertEqual((obs.status, obs.reason), ("absent", "challenge_green_check"))

        # 右上象限出现自然翠绿草丛亮点（H≈58, B≈R）时，薄荷绿对勾仍应通过薄荷绿通道象限校验
        bush_frame = frame.copy()
        cv2.circle(bush_frame, (icx + 11, icy - 7), 4, (65, 195, 72), -1, cv2.LINE_AA)
        prep_bush = md.prepare_minimap_frame(bush_frame, fix, grass_map)
        obs_bush = md.inspect_point_on_prepared(pt, fix, prep_bush)
        self.assertEqual((obs_bush.status, obs_bush.reason), ("absent", "challenge_green_check"))

        # 但若四象限都出现同类薄荷绿光环（H≈73, B>R+20），仍须拦截为 present
        mint_aura = frame.copy()
        cv2.circle(mint_aura, (icx, icy), 13, (176, 232, 122), 2, cv2.LINE_AA)
        prep_aura = md.prepare_minimap_frame(mint_aura, fix, grass_map)
        obs_aura = md.inspect_point_on_prepared(pt, fix, prep_aura)
        self.assertEqual(obs_aura.status, "present")

    def test_adjacent_bright_icon_at_r11_and_smooth_wood_hue_and_green_grass_glyph_guard(self):
        fmap = _make_lush_grass_map(seed=704)
        fix = Fix("fls", 720.0, 720.0, 1.70, 0.90, 0.25)
        p_adj = Point("p-adj", "邻近解谜", "奇波解谜", 720.0 + 58.0 * 1.70, 720.0 - 10.0 * 1.70)
        p_wood = Point("p-wood", "木桥乌咪", "乌咪", 720.0 - 58.0 * 1.70, 720.0 + 12.0 * 1.70)

        frame = _synthesize_live_frame(
            fmap, fix, gain=(0.96, 0.98, 0.94), bias=(8, 10, 8),
            blur_sigma=0.35, noise_std=1.5, seed=52,
        )
        # 1. 在 p_adj 左侧 22px 处绘制高亮白色邻近图标（外缘距 p_adj 仅 ~11px），掩码 7x7 滑窗绝不能将外侧高梯度漏入 r<=9
        u_a, v_a = md.project_to_minimap(p_adj.x, p_adj.y, fix)
        cv2.circle(frame, (round(u_a) - 21, round(v_a) + 4), 10, (245, 248, 250), -1, cv2.LINE_AA)

        # 2. 在 p_wood 区域叠加大面积平滑暖棕木桥色偏（ΔBGR=[-5, +2, +13]，无新轮廓），仍判 clean_terrain
        u_w, v_w = md.project_to_minimap(p_wood.x, p_wood.y, fix)
        yy, xx = np.ogrid[:FRAME_SIZE[1], :FRAME_SIZE[0]]
        wood_disc = ((xx - u_w) ** 2 + (yy - v_w) ** 2 <= 11.0 ** 2)[:, :, None]
        wood_f = frame.astype(np.float32)
        wood_f = np.where(wood_disc, wood_f + np.array([-5.0, 2.0, 13.0], dtype=np.float32), wood_f)
        # 顺手验证自然绿草高饱和像素 [54, 155, 70] 不会误触发 _glyph_highlight_mask
        grass_px = np.array([[[54.0, 155.0, 70.0]]], dtype=np.float32)
        self.assertEqual(int(md._glyph_highlight_mask(grass_px, relaxed=False)[0, 0]), 0)
        neon_green_px = np.array([[[60.0, 232.0, 64.0]]], dtype=np.float32)
        self.assertEqual(int(md._glyph_highlight_mask(neon_green_px, relaxed=False)[0, 0]), 1)

        live = np.clip(wood_f, 0, 255).astype(np.uint8)
        prep = md.prepare_minimap_frame(live, fix, fmap)
        self.assertIsNotNone(prep)
        obs_adj = md.inspect_point_on_prepared(p_adj, fix, prep)
        obs_wood = md.inspect_point_on_prepared(p_wood, fix, prep)
        self.assertEqual((obs_adj.status, obs_adj.reason), ("absent", "clean_terrain"))
        self.assertEqual((obs_wood.status, obs_wood.reason), ("absent", "clean_terrain"))

        # 3. 同一木桥区域若角落出现真实偏移小图标，必须被 localized_spike / 残差可靠拦截（绝不误判 absent）
        icon_frame = live.copy()
        cv2.circle(icon_frame, (round(u_w) - 7, round(v_w) - 5), 5, (42, 165, 225), -1, cv2.LINE_AA)
        prep_icon = md.prepare_minimap_frame(icon_frame, fix, fmap)
        obs_icon = md.inspect_point_on_prepared(p_wood, fix, prep_icon)
        self.assertNotEqual(obs_icon.status, "absent")

    def test_playable_challenge_reward_chests_trigger_from_checked_parent_and_block_unfinished(self):
        grass_map = _make_lush_grass_map(seed=705)
        fix = Fix("fls", 700.0, 700.0, 1.70, 0.90, 0.25)

        # 1. 场景玩法原点宝箱（父级「场景玩法」默认隐藏，自身在帐篷原点 dist=0）
        sc_x, sc_y = 700.0 + 58.0 * 1.70, 700.0 - 10.0 * 1.70
        p_scene_parent = Point("worldmap_101.json:1200046", "玩法 20060", "场景玩法", sc_x, sc_y)
        p_scene_chest = Point("worldmap_101.json:1200046:playable:20060:0", "金质宝箱", "宝箱", sc_x, sc_y)

        # 2. 挑战关联宝箱（父级「挑战」已完成，子宝箱位于父级帐篷北侧 ~16px 处，受帐篷顶边/旗帜重叠）
        ch_x, ch_y = 700.0 - 52.0 * 1.70, 700.0 + 26.0 * 1.70
        p_ch_parent = Point("worldmap_101.json:4300003", "保龄球小游戏", "挑战", ch_x, ch_y)
        p_ch_chest = Point("worldmap_101.json:4300003:playable:20202:28", "金质宝箱", "宝箱",
                           ch_x - 2.0 * 1.70, ch_y - 16.0 * 1.70)
        # 普通非 playable 宝箱放在场景玩法帐篷同一位置，绝不能被绿勾误消
        p_plain_chest = Point("worldmap_101.json:999999", "普通宝箱", "宝箱", sc_x, sc_y)

        idx = POIIndex([p_scene_parent, p_scene_chest, p_ch_parent, p_ch_chest, p_plain_chest])
        # 父级挑战 4300003 已在 done 中、父级场景玩法默认关闭，build_target_snapshot 仍应保留两者的父级原点映射
        snap = md.build_target_snapshot({"fls": idx}, {}, {"fls": {p_ch_parent.id}})
        rt = snap["fls"]
        self.assertIn(p_scene_chest.id, rt.playable_parents)
        self.assertIn(p_ch_chest.id, rt.playable_parents)
        self.assertNotIn(p_plain_chest.id, rt.playable_parents)

        sc_u, sc_v = md.project_to_minimap(sc_x, sc_y, fix)
        ch_u, ch_v = md.project_to_minimap(ch_x, ch_y, fix)

        def draw_mint_tent(frame, cx, cy, *, checked):
            icx, icy = round(cx), round(cy)
            cv2.circle(frame, (icx, icy), 9, (34, 34, 38), -1, cv2.LINE_AA)
            cv2.circle(frame, (icx, icy), 7, (242, 245, 248), -1, cv2.LINE_AA)
            # 模拟实机帐篷顶部的白色小旗，向上延伸至 dy=-13
            cv2.line(frame, (icx, icy - 8), (icx, icy - 13), (242, 245, 248), 2, cv2.LINE_AA)
            cv2.line(frame, (icx, icy - 13), (icx + 4, icy - 11), (242, 245, 248), 2, cv2.LINE_AA)
            if checked:
                bx, by = icx + 8, icy + 9
                cv2.circle(frame, (bx, by), 5, (48, 56, 52), -1, cv2.LINE_AA)
                pts = np.array([[bx - 2, by], [bx, by + 2], [bx + 3, by - 2]], dtype=np.int32)
                cv2.polylines(frame, [pts], False, (176, 232, 122), 2, cv2.LINE_AA)

        # 未完成帐篷（无绿勾）：所有 playable 宝箱与普通宝箱一律判 present，绝不触发
        unfin_frame = _synthesize_live_frame(grass_map, fix, noise_std=1.5, seed=61)
        draw_mint_tent(unfin_frame, sc_u, sc_v, checked=False)
        draw_mint_tent(unfin_frame, ch_u, ch_v, checked=False)
        prep_unfin = md.prepare_minimap_frame(unfin_frame, fix, grass_map)
        for pt in (p_scene_chest, p_ch_chest, p_plain_chest):
            obs = md.inspect_point_on_prepared(pt, fix, prep_unfin, parent_xy=rt.playable_parents.get(pt.id))
            self.assertEqual(obs.status, "present", pt.id)

        # 已完成帐篷（有薄荷绿勾）：场景玩法宝箱与挑战子宝箱连续 3 帧自动完成，普通非 playable 宝箱仍判 present
        done_frame = _synthesize_live_frame(grass_map, fix, noise_std=1.5, seed=62)
        draw_mint_tent(done_frame, sc_u, sc_v, checked=True)
        draw_mint_tent(done_frame, ch_u, ch_v, checked=True)
        mon = md.MinimapDoneMonitor()
        fired = []
        for step in range(3):
            ids, _ = mon.step(done_frame, fix, {"fls": grass_map}, snap, step * 0.25)
            fired.extend(ids)
        self.assertEqual(set(fired), {p_scene_chest.id, p_ch_chest.id})
        self.assertNotIn(p_plain_chest.id, fired)

    def test_auto_scale_refinement_recovers_from_locked_wrong_scale(self):
        fmap = _make_textured_map(seed=706)
        true_fix = Fix("fls", 900.0, 860.0, 1.71, 0.90, 0.25)
        # 模拟宽搜索锁在偏差 5-12% 的错误比例（如 1.62 或 1.92），外环点位原本会径向偏移 4-9px 导致失败
        point = Point("p-outer", "外环星律", "星律",
                      true_fix.x + 76.0 * true_fix.scale, true_fix.y - 18.0 * true_fix.scale)
        frame = _synthesize_live_frame(
            fmap, true_fix, gain=(0.94, 0.96, 0.92), bias=(12, 16, 14),
            blur_sigma=0.35, noise_std=1.5, seed=77,
        )
        targets = {"fls": md.RegionTargets([point])}
        for wrong_scale in (1.62, 1.92):
            with self.subTest(wrong_scale=wrong_scale):
                bad_fix = Fix("fls", 900.0, 860.0, wrong_scale, 0.80, 0.20)
                mon = md.MinimapDoneMonitor()
                fired = []
                for step in range(3):
                    ids, _ = mon.step(frame, bad_fix, {"fls": fmap}, targets, step * 0.25)
                    fired.extend(ids)
                self.assertEqual(fired, ["p-outer"])
                self.assertIsNotNone(mon._scale_cache)
                self.assertAlmostEqual(mon._scale_cache[2], true_fix.scale, delta=0.025)


if __name__ == "__main__":
    unittest.main()
