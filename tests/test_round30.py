from concurrent.futures import Future
import math
import statistics
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import ANY, Mock, patch

import cv2
import numpy as np

import app
from bsm.ui import MapWindow
from bsm import locator
from bsm.locator import (CENTER, FOG_LIMIT, FOG_STATE, FRAME_SIZE, RADIUS, SCALES,
                         TRACK_SCORE, Fix, Matcher, Tracker, base_mask, fog_fraction)
from bsm.mapdata import ROOT, MapData, cache_paths


REGION = "xysg"
SCALE = 1.74
START = (3220, 6290)
FAR = (5100, 3600)
FPS = 4
LOCATED = "已定位"


def add_ring(frame):
    cv2.circle(frame, CENTER, RADIUS, (185, 185, 185), 2)
    return frame


def crop(matcher, x, y, seed=None):
    image, _, ox, oy = matcher.levels[REGION][2]
    ratio = SCALE / 2
    frame = cv2.warpAffine(
        image, np.float32([[ratio, 0, x / 2 - ox - CENTER[0] * ratio],
                           [0, ratio, y / 2 - oy - CENTER[1] * ratio]]),
        FRAME_SIZE, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )
    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if seed is not None:
        rng = np.random.default_rng(seed)
        frame = cv2.GaussianBlur(frame, (0, 0), 2)
        frame = np.clip(100 + .6 * (frame.astype(np.float32) - 100)
                        + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
        for x, y in [(67, 211), (218, 231), (259, 137), (88, 59), (204, 50), (140, 251)]:
            cv2.circle(frame, (x, y), 15, (30, 30, 30), -1)
    return add_ring(frame)


class Round30Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cache = ROOT / "maps" / "cache"
        if not all(path.is_file() for level in (2, 8)
                   for path in cache_paths(cache, REGION, level)):
            raise unittest.SkipTest("xysg map cache unavailable")
        data = MapData.__new__(MapData)
        data.region, data.cache = REGION, cache
        data._load_cache()
        cls.matcher = Matcher({REGION: data})

    def tracker_with_fix(self):
        tracker = Tracker(self.matcher)
        fix = Fix(REGION, *START, SCALE, .95, .2)
        self.assertEqual(tracker.offer_global(fix, 0), fix)
        return tracker

    def locate_crop(self, frame):
        tracker = Tracker(self.matcher)
        for sample in range(3 * FPS + 1):
            now = sample / FPS
            fix, state, _ = tracker.step(frame, now)
            self.assertNotEqual(state, FOG_STATE)
            if not fix and tracker.search_due(now):
                vote = self.matcher.global_search(frame, SCALES)
                fix = tracker.verify_search(vote, frame, now, now, None)
            if fix:
                self.assertLess(math.hypot(fix.x - START[0], fix.y - START[1]), 12)
                return
        self.fail("No fix within 3 seconds")

    def test_dim_textured_minimap_locates(self):
        frame = crop(self.matcher, *START)
        median = np.median(frame[base_mask().astype(bool)])
        frame = add_ring(np.rint(frame.astype(np.float32) * (40 / median)).astype(np.uint8))
        self.assertLess(fog_fraction(frame), FOG_LIMIT)
        self.locate_crop(frame)

    def test_half_fogged_minimap_locates(self):
        frame = crop(self.matcher, *START)
        frame[:, :CENTER[0]] = 30
        add_ring(frame)
        self.assertAlmostEqual(fog_fraction(frame), .5, delta=.08)
        self.locate_crop(frame)

    def test_blank_and_random_minimaps_do_not_fix(self):
        rng = np.random.default_rng(30)
        tracker = Tracker(self.matcher)
        for now in range(4):
            frame = (rng.integers(0, 255, (*FRAME_SIZE[::-1], 3), dtype=np.uint8)
                     if now % 2 else np.full((*FRAME_SIZE[::-1], 3), 95, dtype=np.uint8))
            add_ring(frame)
            self.assertIsNone(tracker.step(frame, now)[0])
            vote = self.matcher.global_search(frame, SCALES)
            self.assertIsNone(tracker.verify_search(vote, frame, now, now, None))

    def test_blurry_grassland_relocks_and_tracks(self):
        tracker = self.tracker_with_fix()
        blank = add_ring(np.full((*FRAME_SIZE[::-1], 3), 95, dtype=np.uint8))
        for i in range(1, 6):
            tracker.step(blank, i / FPS)
        self.assertIsNone(tracker.anchor)

        located = []
        plain_scores = []
        for i in range(48):
            now = i / FPS
            x, y = START[0] + 7 * now, START[1] + 24 * now
            frame = crop(self.matcher, x, y, i)
            template = self.matcher.template(frame, SCALE, 2, self.matcher.kind)
            plain_scores.append(self.matcher.peaks(
                REGION, 2, SCALE, template, (x, y, 27))[0].score)
            fix, state, _ = tracker.step(frame, (i + 6) / FPS)
            if state == LOCATED:
                self.assertTrue(tracker.provisional)
                self.assertLess(math.hypot(fix.x - x, fix.y - y), 12)
                located.append(now)
        median = statistics.median(plain_scores)
        self.assertTrue(.42 <= median <= .50, median)
        self.assertLess(median, TRACK_SCORE)
        self.assertTrue(located)
        self.assertLessEqual(located[0], 3)
        self.assertGreaterEqual(len(located) / len(plain_scores), .8)

    def test_far_blurry_frames_do_not_relock_old_position(self):
        tracker = self.tracker_with_fix()
        for i in range(1, 10 * FPS + 1):
            frame = crop(self.matcher, FAR[0], FAR[1] + 25 * i / FPS, i)
            _, state, _ = tracker.step(frame, i / FPS)
            self.assertNotEqual(state, LOCATED, i)

    def _provisional_tracker(self):
        matcher = Mock()
        tracker = Tracker(matcher)
        tracker.offer_global(Fix(REGION, *START, SCALE, .95, .2), 0)
        matcher.local.return_value = None
        matcher.continuity.return_value = Fix(REGION, *START, SCALE, .44, .12)
        with patch("bsm.locator.minimap_visible", return_value=True):
            self.assertEqual(tracker.step(object(), .25)[1], LOCATED)
        self.assertTrue(tracker.provisional)
        self.assertIsNone(tracker.search_region)
        return matcher, tracker

    def test_weak_far_pair_does_not_steal_tracked_provisional_fix(self):
        # 真实视频：两次相隔 0.25 s 的弱全局结果在远处“配对”，抢走了正在跟踪的临时定位 3 秒。
        matcher, tracker = self._provisional_tracker()
        vote = Fix("fls", *FAR, SCALE, .56, .09)
        matcher.local.return_value = vote
        self.assertIsNone(tracker.verify_search(vote, object(), .5, .25, None))
        self.assertIsNone(tracker.verify_search(vote, object(), .75, .5, None))
        self.assertTrue(tracker.provisional)
        self.assertEqual(tracker.anchor[0].region, REGION)

    def test_strong_global_can_replace_a_provisional_fix(self):
        matcher, tracker = self._provisional_tracker()
        vote = Fix("fls", *FAR, SCALE, .7, .15)
        matcher.local.return_value = vote
        self.assertEqual(tracker.verify_search(vote, object(), .5, .25, None), vote)
        self.assertFalse(tracker.provisional)

    def test_relock_requires_consecutive_unique_samples_and_expires(self):
        matcher = Mock()
        tracker = Tracker(matcher)
        tracker.offer_global(Fix(REGION, *START, SCALE, .95, .2), 0)
        tracker.lose()
        weak = Fix(REGION, 3400, 6290, SCALE, .44, .10)
        ambiguous = Fix(REGION, 3400, 6290, SCALE, .44, .07)
        matcher.continuity.side_effect = [weak, weak, ambiguous, weak, weak, weak]
        for now in (10, 10.25, 10.5, 11, 11.5, 12):
            self.assertIsNone(tracker.try_continuity_relock(None, now))
        self.assertEqual(tracker.try_continuity_relock(None, 12.5), weak)
        self.assertEqual(matcher.continuity.call_count, 6)
        self.assertEqual(matcher.continuity.call_args.args[2], 700)
        self.assertIsNone(tracker.try_continuity_relock(None, 60.25))
        self.assertEqual(matcher.continuity.call_count, 6)


class FogAndTemporalTests(unittest.TestCase):
    def test_fog_clears_stuck_hint(self):
        frame = add_ring(np.full((*FRAME_SIZE[::-1], 3), 34, dtype=np.uint8))
        for center in (CENTER, (100, 90), (220, 175), (180, 240)):
            cv2.circle(frame, center, 6, (40, 205, 240), -1)
        tracker = Tracker(Mock())
        hints = MapWindow.__new__(MapWindow)
        hints.worker = SimpleNamespace(diagnostic_snapshot=(frame, True, True, {"circle": True}))
        hints.choice = "auto"
        hints.searching_since = hints.last_searching_frame = None
        hints.diagnostic_buttons, hints.status_label = Mock(), Mock()
        hints.diagnostic_buttons.winfo_manager.return_value = ""
        hints.search_hint(None, "搜索中", 0)
        self.assertIn("诊断", hints.search_hint(None, "搜索中", 15))
        self.assertGreaterEqual(fog_fraction(frame), FOG_LIMIT)
        for now in range(16, 37):
            fix, state, _ = tracker.step(frame, now)
            self.assertIsNone(fix)
            self.assertEqual(state, FOG_STATE)
            self.assertEqual(hints.search_hint(fix, state, now),
                             "小地图未开图区域，探索后方可定位")
            self.assertIsNone(hints.searching_since)
        hints.diagnostic_buttons.pack.assert_called_once()
        hints.diagnostic_buttons.pack_forget.assert_called()
        self.assertFalse(tracker.matcher.mock_calls)

    def test_temporal_top_one_requires_three_verified_searches(self):
        matcher = Mock()
        tracker = Tracker(matcher)
        for now in range(3):
            vote = Fix(REGION, START[0] + now * 8, START[1], SCALE, .63, .03)
            matcher.local.return_value = vote
            self.assertTrue(tracker.search_due(now))
            fix = tracker.verify_search(vote, None, now + .25, now, None)
            self.assertEqual(fix, vote if now == 2 else None)
        self.assertEqual(tracker.search_outcome, "temporal")
        self.assertTrue(tracker.provisional)
        self.assertIsNone(tracker.confirmed_fix)
        with patch.object(locator, "minimap_visible", return_value=True):
            self.assertEqual(tracker.step(object(), 3)[0], vote)
        self.assertTrue(tracker.provisional)
        for now in (4, 5):
            self.assertTrue(tracker.search_due(now))
            vote = Fix(REGION, *START, SCALE, .59, .07)
            matcher.local.return_value = vote
            self.assertEqual(tracker.verify_search(vote, None, now + .25, now, None),
                             vote if now == 5 else None)
        self.assertFalse(tracker.provisional)
        self.assertEqual(tracker.confirmed_fix, vote)

    def test_temporal_top_one_resets_on_close_runner_up_or_failed_verification(self):
        matcher = Mock()
        tracker = Tracker(matcher)
        for now, margin in enumerate((.03, .03, .019, .03, .03, .03, .03)):
            vote = Fix(REGION, *START, SCALE, .63, margin)
            matcher.local.return_value = None if now == 5 else vote
            self.assertIsNone(tracker.verify_search(vote, None, now + .25, now, None))

    def test_dark_blue_water_with_textured_shore_is_not_fog(self):
        rng = np.random.default_rng(31)
        frame = rng.integers(75, 160, (*FRAME_SIZE[::-1], 3), dtype=np.uint8)
        frame[:, :CENTER[0] + 50] = (52, 27, 12)
        add_ring(frame)
        self.assertLess(fog_fraction(frame), .05)
        tracker = Tracker(Mock())
        self.assertEqual(tracker.step(frame, 0)[1], "搜索中")
        self.assertTrue(tracker.matchable)

    def test_low_usable_area_without_fog_keeps_capture_recovery_active(self):
        frame = np.full((*FRAME_SIZE[::-1], 3), 240, dtype=np.uint8)
        cv2.circle(frame, CENTER, RADIUS, (255, 255, 255), 2)
        self.assertEqual(fog_fraction(frame), 0)
        worker = app.LiveWorker(5, None)
        source = Mock(circle=None, client_key=None, last_good=-20, is_foreground=True,
                      window_snapshot=(None, None, None))
        source.grab.return_value = frame, None
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, True]
        executor = Mock()
        with patch.object(app, "perf_counter", return_value=0):
            worker.track(source, Mock(levels={}), executor)
        source.report.assert_called_once_with("搜索中", 0)
        self.assertEqual(source.last_good, -20)
        self.assertFalse(source.grab.call_args.kwargs["defer_recovery"])
        executor.submit.assert_not_called()

    def test_interior_template_checks_its_own_usable_fraction(self):
        frame = np.full((*FRAME_SIZE[::-1], 3), 125, dtype=np.uint8)
        clean = base_mask(95).copy()
        clean[:, CENTER[0] - 12:] = 0
        area = np.count_nonzero(clean)
        self.assertGreater(area, locator.MIN_USABLE_FRACTION * np.count_nonzero(base_mask(95)))
        self.assertLess(area, locator.MIN_USABLE_FRACTION * np.count_nonzero(base_mask()))
        self.assertTrue(Matcher.template(frame, SCALE, 2, "gray", 95, clean=clean)[1].any())


class ProvisionalTests(unittest.TestCase):
    @patch.object(locator, "minimap_visible", return_value=True)
    def test_weak_downgrade_can_retry_without_extending_backoff_or_confirming_locally(self, _):
        matcher = Mock()
        tracker = Tracker(matcher)
        confirmed = Fix(REGION, *START, 1.68, .92, .2)
        weak = Fix(REGION, *START, 1.68, .44, .10)
        normal = Fix(REGION, *START, 1.68, .55, None)
        tracker.offer_global(confirmed, 0)
        matcher.local.side_effect = [weak, normal, None, normal, normal]
        matcher.continuity.side_effect = [weak, None]
        frame = object()
        tracker.step(frame, .2)
        self.assertTrue(tracker.search_due(.2))
        tracker.finish_search(None, .2, None, completed=.4)
        for now in (.4, .6, .8):
            tracker.step(frame, now)
            self.assertFalse(tracker.search_due(now))
        tracker.step(frame, 1.)
        self.assertTrue(tracker.search_due(1.))
        self.assertTrue(tracker.provisional)
        self.assertIs(tracker.confirmed_fix, confirmed)
        self.assertEqual(tracker.search_scales(), (*SCALES, 1.68))
        tracker.finish_search(None, 1., None, completed=1.2)
        self.assertAlmostEqual(tracker.next_global, 2.4)
        matcher.local.side_effect = None
        matcher.local.return_value = normal
        for now in (1.4, 1.6, 2.2):
            tracker.step(frame, now)
            self.assertFalse(tracker.search_due(now))
        self.assertTrue(tracker.search_due(2.4))
        self.assertIs(tracker.verify_search(confirmed, frame, 2.6, 2.4, None), normal)
        self.assertFalse(tracker.provisional)

    def test_cooling_wide_search_keeps_evidence_scale_and_temporal_spacing(self):
        tracker = Tracker(Mock())
        vote = Fix(REGION, *START, 1.62, .59, .03)
        tracker.finish_search(vote, 1, None, completed=1.2)
        self.assertEqual(tracker.search_scales(), (*SCALES, 1.62))
        self.assertFalse(tracker.search_due(1.8))
        tracker.finish_search(Fix(REGION, *START, 1.86, .55, .08), 2, None, completed=2.2)
        self.assertEqual(tracker.search_scales(), (*SCALES, 1.86))
        tracker.lose(preserve_global=False)
        self.assertIs(tracker.search_scales(), SCALES)

    @patch.object(locator, "minimap_visible", return_value=True)
    def test_drop_preserves_global_evidence_and_strong_reacquire_confirms(self, _):
        matcher = Mock()
        tracker = Tracker(matcher)
        confirmed = Fix(REGION, *START, SCALE, .93, .2)
        tracker.offer_global(confirmed, 0)
        tracker.provisional = True
        tracker.lock(Fix(REGION, START[0] + 500, START[1], SCALE, .44, .10), 1)
        pending = Fix("fls", *FAR, SCALE, .60, .08)
        tracker.offer_global(pending, 1.5)
        evidence = tracker.candidate, tracker.temporal
        tracker.lose()
        self.assertFalse(tracker.provisional)
        self.assertEqual((tracker.candidate, tracker.temporal), evidence)
        self.assertIsNone(tracker.search_region)
        self.assertEqual(tracker.offer_global(pending, 2), pending)

        tracker.provisional = True
        tracker.lock(confirmed, 3)
        strong = Fix(pending.region, pending.x, pending.y, SCALE, .92, .2)
        matcher.reacquire.return_value = strong
        self.assertEqual(tracker.step(object(), 5)[0], strong)
        matcher.reacquire.assert_called_once_with(ANY, pending, 90)
        self.assertFalse(tracker.provisional)
        self.assertEqual(tracker.confirmed_fix_time, 5)

    def test_provisional_locks_cannot_move_or_extend_relock_window(self):
        matcher = Mock()
        tracker = Tracker(matcher)
        confirmed = Fix(REGION, *START, SCALE, .93, .2)
        tracker.offer_global(confirmed, 0)
        weak = Fix(REGION, START[0] + 550, START[1], SCALE, .44, .10)
        tracker.provisional = True
        tracker.lock(weak, 59)
        tracker.lose()
        matcher.continuity.return_value = weak
        self.assertIsNone(tracker.try_continuity_relock(None, 59.5))
        self.assertIs(matcher.continuity.call_args.args[1], confirmed)
        self.assertIsNone(tracker.try_continuity_relock(None, 60.1))
        matcher.continuity.assert_called_once()

    def test_weak_tracking_reuses_frame_masks_and_throttles_continuity(self):
        matcher = Mock()
        tracker = Tracker(matcher)
        confirmed = Fix(REGION, *START, SCALE, .93, .2)
        weak = Fix(REGION, *START, SCALE, .44, .10)
        tracker.offer_global(confirmed, 0)
        matcher.local.return_value = matcher.continuity.return_value = weak
        frame = add_ring(np.full((*FRAME_SIZE[::-1], 3), 125, dtype=np.uint8))
        with (patch.object(locator, "fog_mask", wraps=locator.fog_mask) as fog,
              patch.object(locator, "clean_mask", wraps=locator.clean_mask) as clean):
            for now in (.1, .2, .3, .4, .5, .61):
                self.assertEqual(tracker.step(frame, now)[0], weak)
            self.assertEqual(fog.call_count, 6)
            self.assertEqual(clean.call_count, 6)
        self.assertEqual(matcher.continuity.call_count, 2)
        self.assertEqual(tracker.confirmed_fix_time, 0)


class SearchLifecycleTests(unittest.TestCase):
    def test_watchdog_waits_and_allows_at_most_one_overlap(self):
        worker = app.LiveWorker(5, None)
        source = Mock(circle=None, client_key=None, last_good=0, is_foreground=True,
                      window_snapshot=(None, None, None))
        source.grab.return_value = object(), None
        old, replacement, spare = Mock(), Mock(), Mock()
        for executor in (old, replacement):
            executor.submit.return_value = Future()
            executor.submit.return_value.set_running_or_notify_cancel()
        times = (0, 11, 14, 27, 38, 60)
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False] * len(times) + [True]
        clock = (t for start in times for t in (start,) * 3)
        with (patch.object(app, "perf_counter", side_effect=clock),
              patch.object(app, "SearchExecutor", side_effect=[replacement, spare]),
              patch.object(locator, "minimap_visible", return_value=True),
              self.assertLogs(level="WARNING")):
            worker.track(source, Mock(levels={"xysg": None}), old)
        old.submit.assert_called_once()
        replacement.submit.assert_called_once()
        spare.submit.assert_not_called()
        durations = [row["elapsed_ms"] for row in worker.diagnostic_snapshot[3]["search_outcomes"]]
        self.assertEqual(durations, [11000, 11000])

    def test_temporal_evidence_blocks_wide_search(self):
        worker = app.LiveWorker(5, None)
        worker.stop = Mock()
        worker.stop.is_set.side_effect = [False, True]
        tracker = Tracker(Mock())
        tracker.offer_global(Fix(REGION, *START, SCALE, .63, .03), 19)
        source = Mock(circle=None, client_key=None, last_good=0, is_foreground=True,
                      window_snapshot=(None, None, None))
        source.grab.return_value = object(), None
        executor = Mock()
        with (patch.object(app, "Tracker", return_value=tracker),
              patch.object(app, "perf_counter", return_value=20),
              patch.object(locator, "minimap_visible", return_value=True)):
            worker.track(source, Mock(levels={}), executor)
        self.assertIs(executor.submit.call_args.args[4], SCALES)

    def test_retry_waits_for_failed_worker_to_finish(self):
        worker = app.LiveWorker(5, None)
        failed, release, restarted = Event(), Event(), Event()

        def run():
            if failed.is_set():
                restarted.set()
                return
            worker.report_worker_failed()
            failed.set()
            release.wait(5)

        worker.run = run
        self.assertTrue(worker.start())
        self.assertTrue(failed.wait(2))
        previous = worker.thread
        try:
            self.assertTrue(worker.retry())
            self.assertTrue(previous.is_alive())
            self.assertFalse(restarted.is_set())
        finally:
            release.set()
        self.assertTrue(restarted.wait(2))
        worker.thread.join(2)
        self.assertFalse(previous.is_alive())
        self.assertFalse(worker.failed.is_set())
