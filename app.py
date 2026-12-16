"""蓝原更好的地图（APbetterMap）入口。"""
import argparse
import uuid
from collections import OrderedDict, deque
from concurrent.futures import Future
from contextlib import ExitStack
import logging
from pathlib import Path
from queue import Empty, SimpleQueue
import sys
from tempfile import TemporaryFile
from threading import Event, Lock, Thread, current_thread
from time import perf_counter, sleep

import cv2
import numpy as np

from bsm.assets import download_all, download_bundle, missing_assets
from bsm import capture as capture_api
from bsm.capture import Capture, configure_process
from bsm.calibrate import prior_circle, prior_distance
from bsm.config import load, setup_logging
from bsm.heading import estimate_heading
from bsm.kibo_catch import CatchMonitor, WinOcr, analyze_catch_frame
from bsm import minimap_done, special_kibo
from bsm.automark import (AUTO_GATE_METERS, AutoMarkMonitor, EXP_INTERVAL, FIX_MAX_AGE, TOAST_INTERVAL,
                         classify_toasts, exp_popup_region, has_exp_badge, has_pickup_text,
                         pickup_region, pickup_text_band, read_exp)
from bsm.overlay import intersects_roi
from bsm.mount import (MountMonitor, MountState, detect_mobile_mount_state, detect_mount_state,
                       has_mount_text_strokes, mount_crop, mount_from_text, mount_text_bands,
                       mount_text_region, mount_view_thumb, mount_view_unchanged)
from bsm.poi import FILES, POIIndex
from bsm.render import METERS_PER_PIXEL
from bsm.locator import FOG_STATE, Matcher, SCALES, WIDE_SCALES, Tracker
from bsm.mapdata import ROOT, MapData, build_maps, read_image


SEARCH_TIMEOUT_MIN = 10
MOUNT_SAMPLE_INTERVAL = .65
SEARCH_TIMEOUT_MULTIPLIER = 5
SEARCH_TIMEOUT_GRACE = 15
WORKER_RETRY_JOIN = .1
POLL_EVENT_LIMIT = 64


class LiveEvents:
    """Replace telemetry in place in the stream, preserving the order of actions."""

    telemetry = frozenset({"frame", "roi", "assets_progress", "ocr_capability"})

    def __init__(self):
        self.pending = OrderedDict()
        self.lock = Lock()

    def put(self, event):
        with self.lock:
            coalesces = event[0] in self.telemetry or event == ("status", "正在校准小地图")
            key = event[0] if coalesces else object()
            self.pending[key] = event
            self.pending.move_to_end(key)

    def get_nowait(self):
        with self.lock:
            if not self.pending:
                raise Empty
            return self.pending.popitem(last=False)[1]


def map_error_message(error):
    return f"地图文件读取失败：{error}。请完整解压到可写的普通文件夹后重试"


def available_region(region, levels):
    return region if region is not None and region in levels else None


class SearchExecutor:
    """Run one search at a time without joining stuck native code at process exit."""

    def __init__(self):
        self.thread = self.future = None
        self.closed = False

    def submit(self, search, *args):
        if self.closed or (self.future is not None and not self.future.done()):
            raise RuntimeError("全图搜索执行器不可用")
        future = self.future = Future()

        def run():
            if future.set_running_or_notify_cancel():
                try:
                    result = search(*args)
                except BaseException as error:
                    future.set_exception(error)
                else:
                    future.set_result(result)

        self.thread = Thread(target=run, daemon=True, name="全图搜索")
        self.thread.start()
        return future

    def shutdown(self, *, wait=True, cancel_futures=False):
        self.closed = True
        if self.future is not None and cancel_futures:
            self.future.cancel()
        if self.thread is not None and wait:
            self.thread.join()


class LiveWorker:
    def __init__(self, hz, region):
        self.events = LiveEvents()
        self.selection = SimpleQueue()
        self.stop = Event()
        self.sweep_active = Event()
        self.mount_reset = Event()  # 界面「重新识别」：清掉骑乘识别的去抖状态
        self.auto_done_options = False, None
        self.auto_mark_targets = None
        self.mount_detect_enabled = True
        self.minimap_done_targets = {}
        self.minimap_done_failed = False
        self.minimap_done_refresh = Event()
        self.special_kibo_enabled = True
        self.special_kibo_failed = False
        self.special_kibo_refresh = Event()
        self.asset_stop = Event()
        self.asset_thread = None
        self.asset_results = SimpleQueue()
        self.map_retry = Event()
        self.failed = Event()
        self.failed_thread = None
        self.calibration_reset = Event()
        self.minimap_shot = Event()          # 界面要一张游戏画面截图，用来手动框选小地图
        self.manual_minimap = SimpleQueue()  # (分辨率, (x, y, r) 或 None)
        self.resume_sampling = SimpleQueue()
        self.thread = None
        self.diagnostic_snapshot = None
        self.search_misses = 0
        self.game_window = None
        self.region = region
        self.tracking_selection = 0, region
        self.tracking_maps = None
        self.sampling_errors = {"自动标记": deque(), "刷奇波识别": deque()}
        self.sampling_logged = set()
        self.sampling_paused = set()
        self.map_error = None
        self.period = 1 / min(15, max(1, hz))

    def take_minimap_shot(self, capture):
        """游戏在前台时截一张完整客户区，交给界面手动框选小地图。"""
        if capture.client_key is None or not capture.foreground_now():
            return
        self.minimap_shot.clear()
        frame = capture.grab_client()
        size = capture.client_size()
        if frame is None or size is None:
            self.minimap_shot.set()  # 被悬浮窗挡住或刚切走：下一轮再试
            return
        self.events.put(("minimap_shot", (size, frame)))

    def drain(self):
        for _ in range(POLL_EVENT_LIMIT):
            try:
                yield self.events.get_nowait()
            except Empty:
                return

    def status(self, value):
        self.events.put(("status", value))

    def start(self):
        if self.stop.is_set() or (self.thread and self.thread.is_alive()):
            return False
        self._start_worker()
        return True

    def _start_worker(self, previous=None):
        def run():
            if previous is not None:
                previous.join()
            if not self.stop.is_set():
                self.run()

        self.failed.clear()
        self.failed_thread = None
        self.thread = Thread(target=run, daemon=True, name="地图定位")
        self.thread.start()

    def retry(self):
        if self.stop.is_set():
            return False
        if self.failed.is_set():
            previous = self.thread
            if previous and previous.is_alive():
                previous.join(timeout=WORKER_RETRY_JOIN)
                if previous.is_alive() and previous is self.failed_thread:
                    self._start_worker(previous)
                    return True
            return self.start()
        if self.start():
            return True
        self.map_retry.set()
        return True

    def report_worker_failed(self):
        self.failed_thread = current_thread()
        self.failed.set()
        self.events.put(("worker_failed", "运行错误，请查看日志"))

    def start_asset_download(self):
        if self.stop.is_set() or (self.asset_thread and self.asset_thread.is_alive()):
            return False
        self.asset_stop = Event()
        self.asset_thread = Thread(target=self.download_assets, args=(self.asset_stop,),
                                   daemon=True, name="素材下载")
        self.asset_thread.start()
        return True

    def cancel_asset_download(self):
        self.asset_stop.set()

    def download_assets(self, stop_event):
        report = lambda *progress: self.events.put(("assets_progress", progress))  # noqa: E731
        failures = []
        try:
            try:
                # 首选本项目 GitHub 发布页的素材包：一次下载，不给原站逐张抓取增加负担。
                download_bundle(report, stop_event)
            except Exception:  # noqa: BLE001 — 素材包不可用时再回退到原站
                if stop_event.is_set():
                    raise
                logging.warning("GitHub 素材包不可用，改从原站下载", exc_info=True)
            if not stop_event.is_set():
                download_all(report, stop_event, report_failures=failures.append)
        except Exception:
            logging.exception("地图素材下载失败")
            self.asset_results.put("下载失败，请检查网络和文件夹写入权限")
        else:
            if failures:
                self.asset_results.put(f"{failures[0]} 个素材下载失败，可重试")
            else:
                self.asset_results.put("已取消下载" if stop_event.is_set() else None)

    def assets_finished(self):
        if self.asset_thread is None or self.asset_thread.is_alive():
            return False, None
        try:
            return True, self.asset_results.get_nowait()
        except Empty:
            return False, None

    def publish_pois(self, regions):
        points = {}
        for region in regions:
            if not (ROOT / "maps" / "poi" / FILES[region]).is_file():
                continue
            try:
                points[region] = POIIndex.load(region)
            except (OSError, ValueError, KeyError):
                logging.exception("区域 %s 的点位载入失败", region)
        self.events.put(("pois", points))

    def load_maps(self):
        """逐个区域准备地图：先上次所在的区域，准备好一个就立刻显示，不必等三张都好。"""
        from bsm.mapdata import REGIONS, cache_paths
        first = self.region or getattr(self, "prefer", None)
        order = sorted(REGIONS, key=lambda region: region != first)
        cache = ROOT / "maps" / "cache"
        maps, points = {}, {}
        errors = []
        for i, region in enumerate(order, 1):
            name = REGIONS[region]
            try:
                cold = not all(path.is_file() for path in cache_paths(cache, region, 2))
                self.events.put(("loading", f"正在生成地图缓存 {i}/{len(order)}：{name}" if cold
                                 else f"正在读取地图 {i}/{len(order)}：{name}"))
                for available in build_maps(regions=[region]):
                    maps[available] = MapData(available)
            except (OSError, cv2.error) as error:
                logging.exception("区域 %s 的地图载入失败", region)
                errors.append(f"{name}：{error}")
                continue
            if region not in maps:
                continue
            self.events.put(("maps", dict(maps)))
            if (ROOT / "maps" / "poi" / FILES[region]).is_file():
                try:
                    points[region] = POIIndex.load(region)
                except (OSError, ValueError, KeyError):
                    logging.exception("区域 %s 的点位载入失败", region)
                self.events.put(("pois", dict(points)))
        self.map_error = map_error_message(errors[0]) if errors else None
        self.events.put(("loading", self.map_error))
        if self.map_error:
            self.status(self.map_error)
        return maps

    def report_missing_assets(self):
        summary = missing_assets()
        if any(tile["missing"] for tile in summary["tiles"].values()) or summary["poi"]["missing"]:
            self.events.put(("assets_missing", summary))

    def reload_requested(self):
        finished, message = self.assets_finished()
        if finished:
            self.map_retry.clear()
            return self.refresh_assets(message)
        if self.map_retry.is_set():
            self.map_retry.clear()
            self.special_kibo_refresh.set()
            self.minimap_done_refresh.set()
            maps = self.load_maps()
            self.report_missing_assets()
            if not maps and self.map_error is None:
                self.events.put(("loading", "地图文件读取失败：未找到地图瓦片"))
            return maps
        return None

    def refresh_assets(self, message=None):
        self.special_kibo_refresh.set()
        self.minimap_done_refresh.set()
        maps = self.load_maps()
        self.events.put(("assets_ready", message or (self.map_error if not maps else None)))
        self.report_missing_assets()
        if not maps and self.map_error is None:
            self.events.put(("loading", "地图文件读取失败：未找到地图瓦片"))
        return maps

    def run(self):
        try:
            # Cache building already discovers usable regions independently,
            # including native maps and regions with partial tile coverage.
            maps = self.load_maps()
            if self.stop.is_set():
                return
            self.report_missing_assets()
            if not maps and self.map_error is None:
                self.events.put(("loading", "地图文件读取失败：未找到地图瓦片"))
            while not maps and not self.stop.wait(.1):
                maps = self.reload_requested() or {}
            if self.stop.is_set() or not maps:
                return
            self.tracking_maps = maps
            failures = deque()
            while not self.stop.is_set():
                try:
                    matcher = Matcher(self.tracking_maps)
                    capture = Capture()
                    try:
                        self.track(capture, matcher)
                    finally:
                        capture.close()
                    return
                except Exception:
                    logging.exception("地图工作线程错误")
                    if self.stop.is_set():
                        return
                    if self.count_recent_failure(failures) > 5:
                        self.report_worker_failed()
                        return
                    self.status("定位出错，正在重启定位…")
                    if self.stop.wait(1):
                        return
        except Exception:
            logging.exception("地图工作线程错误")
            self.report_worker_failed()

    @staticmethod
    def count_recent_failure(failures):
        now = perf_counter()
        while failures and now - failures[0] > 60:
            failures.popleft()
        failures.append(now)
        return len(failures)

    def sample_optional(self, feature, sample, *args):
        if feature in self.sampling_paused:
            return
        try:
            sample(*args)
        except Exception as error:
            key = feature, type(error)
            if key not in self.sampling_logged:
                self.sampling_logged.add(key)
                logging.exception("%s出错", feature)
            if self.count_recent_failure(self.sampling_errors[feature]) >= 3:
                self.sampling_paused.add(feature)
                suffix = "（详见日志）" if feature == "自动标记" else ""
                self.events.put(("sampling_paused", f"{feature}出错，已暂停{suffix}"))

    def track(self, capture, matcher, executor=None):
        with ExitStack() as shutdown:
            def replace_executor():
                shutdown.close()
                replacement = SearchExecutor()
                shutdown.callback(replacement.shutdown, wait=False, cancel_futures=True)
                return replacement

            if executor is None:
                executor = replace_executor()
            else:
                shutdown.callback(executor.shutdown, wait=False, cancel_futures=True)
            self._track(capture, matcher, executor, replace_executor)

    def _track(self, capture, matcher, executor, replace_executor):
        generation, region = self.tracking_selection
        tracker = None
        epoch = 0
        outcomes = deque(maxlen=20)
        next_wide = 0
        scope = None
        last_frame = None
        last_frame_at = None
        diagnostic_transitions = deque(maxlen=32)
        diagnostic_sample = None
        kibo_sample = None
        diagnostic_key = object()
        client_metadata = {}
        missing_selection = None
        pending = None
        retiring_searches = []
        search_durations = deque(maxlen=5)
        last_time = None
        previous_state = None
        previous_window = (None, None, None)
        sweep = SweepSampler(capture, self.events)
        sweep.reset_request = self.mount_reset
        kibo_monitor = special_kibo.SpecialKiboMonitor()
        kibo_template = None
        kibo_scaled = {}
        next_kibo_sample = 0
        kibo_enabled = None
        minimap_monitor = minimap_done.MinimapDoneMonitor()
        minimap_done_sample = None
        minimap_auto_enabled = False
        capture_health = capture_api.CaptureHealth()
        while not self.stop.is_set():
            refreshed = self.reload_requested()
            if refreshed:
                self.tracking_maps = refreshed
                matcher = Matcher(refreshed)
                tracker = None
                epoch += 1
                minimap_monitor.clear_icon_cache()
                minimap_monitor.reset()
            start = perf_counter()
            try:
                while True:
                    generation, region = self.selection.get_nowait()
                    self.tracking_selection = generation, region
                    tracker = None
                    epoch += 1
                    minimap_monitor.reset()
            except Empty:
                pass
            effective = available_region(region, matcher.levels)
            if region is not None and effective is None and missing_selection != generation:
                self.events.put(("region_unavailable", (generation, region)))
                missing_selection = generation
            if tracker is None:
                tracker = Tracker(matcher, effective)
            if pending and not pending[0].done():
                future, request_epoch, sample_time, result_scope = pending
                age = start - sample_time
                typical = sorted(search_durations)[len(search_durations) // 2] if search_durations else 0
                if age > max(SEARCH_TIMEOUT_MIN, SEARCH_TIMEOUT_MULTIPLIER * typical):
                    logging.warning("全图搜索超时（%.1f 秒），等待后重试", age)
                    outcomes.append(search_outcome(None, age * 1000, result_scope, "timeout"))
                    retiring_searches.append((future, start + SEARCH_TIMEOUT_GRACE))
                    executor = replace_executor()
                    pending = None
                    if request_epoch == epoch and tracker.matchable:
                        tracker.finish_search(None, sample_time, result_scope, completed=start)
            while not self.resume_sampling.empty():
                feature = self.resume_sampling.get_nowait()
                self.sampling_paused.discard(feature)
                self.sampling_errors[feature].clear()
                self.sampling_logged = {key for key in self.sampling_logged if key[0] != feature}
                if feature == "刷奇波识别":
                    sweep.context = None
                else:
                    sweep.auto_context = None
                    self.minimap_done_failed = False
                    minimap_monitor.reset()
            if self.calibration_reset.is_set():
                self.calibration_reset.clear()
                try:
                    message = ("已重置小地图校准" if capture.reset_calibration(start)
                               else "未找到游戏，无法重置小地图校准")
                except OSError as error:
                    message = f"重置小地图校准失败：{error}"
                else:
                    tracker = Tracker(matcher, effective)
                    epoch += 1
                    last_frame = None
                    minimap_monitor.reset()
                self.events.put(("tracking_notice", message))
            while not self.manual_minimap.empty():
                size, circle = self.manual_minimap.get_nowait()
                try:
                    capture.set_manual(size, circle, start)
                except (OSError, ValueError) as error:
                    message = f"保存小地图位置失败：{error}"
                else:
                    message = "已使用手动选择的小地图位置" if circle else "已恢复自动识别小地图"
                    tracker = Tracker(matcher, effective)
                    epoch += 1
                    last_frame = None
                    minimap_monitor.reset()
                self.events.put(("tracking_notice", message))
            if self.minimap_shot.is_set():
                self.take_minimap_shot(capture)
            calibrating = False

            def show_calibration():
                nonlocal calibrating
                calibrating = True
                self.status("正在校准小地图")

            previous_key = capture.client_key
            auto_options = self.auto_done_options
            if isinstance(capture, Capture):
                capture.overlay_rect = auto_options[1]
            game_window = self.game_window
            if capture.preferred_window is not game_window:
                capture.preferred_window = game_window
                capture.next_find = start
            try:
                previous_circle = capture.circle
                frame, capture_state = capture.grab(
                    start, show_calibration,
                    defer_recovery=tracker.matchable and bool(pending or tracker.candidate))
            except Exception:
                if previous_state != "抓屏失败":
                    logging.exception("抓屏失败")
                frame, capture_state = None, "抓屏失败"
            snapshot = capture.window_snapshot
            foreground = capture.is_foreground and capture_state != "抓屏失败"
            capture_hint = capture_health.update(
                start, frame, capture_state, getattr(capture, "fullscreen", False) is True,
                capture.is_foreground is True, snapshot[0],
                dark_client=getattr(capture, "dark_client", False) is True)
            if capture.circle != previous_circle or capture.client_key != previous_key:
                tracker = Tracker(matcher, effective)
                epoch += 1
                last_frame = None
                minimap_monitor.reset()
            if snapshot[0] != previous_window[0] or capture.client_key != previous_key:
                kibo_monitor.reset()
                next_kibo_sample = 0
                kibo_sample = None
                minimap_monitor.reset()
            if self.minimap_done_refresh.is_set():
                self.minimap_done_refresh.clear()
                self.minimap_done_failed = False
                minimap_monitor.clear_icon_cache()
                minimap_monitor.reset()
            if snapshot != previous_window:
                previous_window = snapshot
                self.events.put(("roi", snapshot))
            if kibo_enabled != self.special_kibo_enabled or self.special_kibo_refresh.is_set():
                self.special_kibo_refresh.clear()
                kibo_enabled = self.special_kibo_enabled
                self.special_kibo_failed = False
                kibo_template = None
                kibo_scaled.clear()
                kibo_monitor.reset()
                next_kibo_sample = 0
                kibo_sample = None
            was_visible = tracker.visible
            was_matchable = tracker.matchable
            fix, state, _ = tracker.step(frame, start)
            if not tracker.visible:
                kibo_monitor.interrupt()
            if (kibo_enabled and not self.special_kibo_failed and tracker.visible
                    and getattr(frame, "ndim", 0) == 3 and start >= next_kibo_sample):
                next_kibo_sample = start + special_kibo.DETECT_INTERVAL
                try:
                    if kibo_template is None:
                        kibo_template = special_kibo.load_template()
                    hit, score = special_kibo.detect_score(frame, kibo_template, scaled_templates=kibo_scaled)
                    alerted = kibo_monitor.update(hit, start)
                    kibo_sample = start, bool(hit), round(float(score), 3), alerted
                    if alerted:
                        logging.info("特殊奇波提醒 分数 %.2f", score)
                        self.events.put(("special_kibo", start))
                except Exception:
                    self.special_kibo_failed = True
                    logging.exception("特殊奇波提醒出错")
            if (tracker.visible != was_visible or tracker.matchable != was_matchable
                    or (pending and fix and not tracker.provisional)):
                epoch += 1
            if pending and pending[0].done():
                future, request_epoch, sample_time, result_scope = pending
                try:
                    vote, elapsed = future.result()
                    search_durations.append(elapsed / 1000)
                    logging.debug("全图搜索 %.1f 毫秒", elapsed)
                    if request_epoch != epoch or not tracker.matchable:
                        outcome = "epoch-reset"
                    else:
                        tracker.last_search_s = elapsed / 1000
                        if start - sample_time > tracker.freshness:
                            tracker.finish_search(None, sample_time, result_scope, completed=start)
                            outcome = "stale-dropped"
                        else:
                            verified = tracker.verify_search(vote, frame, start, sample_time, result_scope)
                            outcome = tracker.search_outcome
                            if verified:
                                fix = verified
                                state = "已定位"
                    outcomes.append(search_outcome(vote, elapsed, result_scope, outcome))
                except Exception:
                    logging.exception("全图搜索失败")
                    if request_epoch == epoch and tracker.matchable:
                        tracker.finish_search(None, sample_time, result_scope, completed=start)
                pending = None
            state = capture_state or state
            if state == FOG_STATE:
                # A visible fogged minimap is evidence that the crop is still valid.
                capture.last_good = start
            capture.report(state, start)
            retiring_searches = [(future, deadline) for future, deadline in retiring_searches
                                 if future.running()]
            # After the grace period one replacement may overlap a stuck search.
            can_search = (not retiring_searches or
                          (len(retiring_searches) == 1 and start >= retiring_searches[0][1]))
            if (tracker.matchable and (not fix or tracker.provisional)
                    and pending is None and can_search and tracker.search_due(start)):
                scope = tracker.search_region
                wide = ((tracker.provisional or start - capture.last_good >= 10)
                        and start >= next_wide and not (tracker.candidate or tracker.temporal))
                if wide:
                    next_wide = start + 9
                    scales = WIDE_SCALES
                else:
                    scales = tracker.search_scales()
                future = executor.submit(timed_search, matcher, frame, scope, scales,
                                         tracker.prepared_clean)
                pending = future, epoch, start, scope
            if frame is not None and capture.is_foreground:
                last_frame = frame
                last_frame_at = start
            if capture.client_key != diagnostic_key:
                diagnostic_key = capture.client_key
                client = diagnostic_key[1:3] if diagnostic_key else None
                client_metadata = {"client_size": client, "window_dpi": capture.window_dpi(),
                                   "monitor": diagnostic_key[3] if diagnostic_key and len(diagnostic_key) > 3 else None,
                                   "prior": prior_circle(*client) if client else None}
            prior = client_metadata["prior"]
            window_metadata = getattr(game_window, "diagnostics", None)
            metadata = {**client_metadata, **(window_metadata if isinstance(window_metadata, dict) else {}),
                 "game_not_found": capture_state == "未找到游戏",
                 "dpi_awareness_result": capture_api.DPI_AWARENESS_RESULT,
                 "circle": capture.circle, "circle_source": capture.circle_source,
                 "capture_hint": capture_hint,
                 "prior_distance": prior_distance(capture.circle, prior) if capture.circle and prior else None,
                 "region_choice": region or "auto", "searched_scope": scope or "auto",
                 "loaded_regions": list(matcher.levels), "search_outcomes": tuple(outcomes)}
            located = frame is not None and fix is not None and state == "已定位"
            heading = estimate_heading(frame) if located else None
            elapsed = (perf_counter()-start)*1000
            fps = 1/(start-last_time) if last_time is not None else 0
            last_time = start
            if state != previous_state:
                logging.info("%s", state)
                previous_state = state
            display_state = "正在校准小地图" if calibrating and capture_state != "抓屏失败" else state
            self.search_misses = tracker.search_misses if tracker.visible else 0
            self.events.put(("frame", (generation, fix, display_state, elapsed, fps, heading)))
            if foreground and isinstance(capture, Capture):
                foreground = capture.foreground_now()
            recording = self.sweep_active.is_set() and foreground
            if not recording or not located or capture.client_key != previous_key:
                sweep.break_coverage()
            if not foreground or capture.client_key != previous_key:
                sweep.reset(keep_mount=capture.client_key == previous_key)
                sweep.auto_context = None
            sweep.auto_targets = self.auto_mark_targets
            sweep.mount_enabled = self.mount_detect_enabled
            sweep.publish_ocr(recording or (foreground and auto_options[0]))
            if "刷奇波识别" not in self.sampling_paused:
                self.sample_optional("刷奇波识别", sweep.sample, start, snapshot,
                                     fix if located else None, generation, recording)
            self.sample_optional("自动标记", sweep.sample_auto, start, snapshot,
                                 fix if located else None, generation,
                                 auto_options if foreground else (False, auto_options[1]))
            auto_enabled = bool(auto_options[0])
            if auto_enabled != minimap_auto_enabled:
                minimap_auto_enabled = auto_enabled
                minimap_monitor.reset()
                if auto_enabled:
                    self.minimap_done_failed = False
                else:
                    minimap_done_sample = None
            overlay_blocks_minimap = bool(
                auto_options[1] is not None
                and (snapshot[2] is None or intersects_roi(auto_options[1], snapshot[2], margin=0))
            )
            if auto_enabled and not self.minimap_done_failed:
                if not foreground:
                    minimap_monitor.reset()
                elif (not located or calibrating or overlay_blocks_minimap
                      or not tracker.visible or not tracker.matchable or tracker.provisional):
                    minimap_monitor.interrupt()
                elif getattr(frame, "ndim", 0) == 3 and self.tracking_maps:
                    try:
                        same_frame = frame is tracker.prepared_frame
                        done_ids, sample_summary = minimap_monitor.step(
                            frame, fix, self.tracking_maps, self.minimap_done_targets,
                            start,
                            clean=tracker.prepared_clean if same_frame else None,
                            fog=getattr(tracker, "prepared_fog", None) if same_frame else None,
                            norm_frame=getattr(tracker, "prepared_norm", None) if same_frame else None,
                        )
                        if sample_summary is not None:
                            minimap_done_sample = sample_summary
                        for point_id in done_ids:
                            self.events.put(("minimap_auto_done", (generation, fix.region, point_id, start)))
                    except Exception:
                        self.minimap_done_failed = True
                        logging.exception("小地图自动标记出错")
            image, visible = last_frame, tracker.visible
            health = (display_state, bool(foreground), bool(visible), bool(tracker.matchable),
                      capture.circle_source, capture_hint)
            if health != diagnostic_sample:
                diagnostic_sample = health
                diagnostic_transitions.append((start, health))
            metadata.update(
                capture_state=capture_state, tracker_state=display_state,
                capture_flags={"foreground": bool(foreground),
                               "fullscreen": getattr(capture, "fullscreen", False) is True,
                               "cloud": getattr(capture, "cloud", False) is True,
                               "dark": getattr(capture, "dark_client", False) is True,
                               "overlay_present": auto_options[1] is not None,
                               "overlay_over_minimap": bool(auto_options[1] and
                                   intersects_roi(auto_options[1], snapshot[2], margin=0))},
                frame_shape=list(image.shape) if getattr(image, "ndim", 0) == 3 else None,
                frame_age_ms=round((start - last_frame_at) * 1000) if image is not None else None,
                tracking={"matchable": bool(tracker.matchable), "located": located,
                          "search_pending": pending is not None, "fps": round(fps, 1),
                          "tick_ms": round(elapsed, 1), "target_hz": round(1 / self.period, 1)},
                recognition={"sweep_enabled": self.sweep_active.is_set(),
                             "auto_mark_enabled": bool(auto_options[0]),
                             "mount_detected": getattr(sweep.mount.state, "mounted", None) is True,
                             "ocr_unavailable": getattr(sweep.ocr, "unavailable", None) is True,
                             "special_kibo_enabled": bool(kibo_enabled),
                             "special_kibo_failed": self.special_kibo_failed,
                             "last_special_kibo_sample": None if kibo_sample is None else
                             {"age_ms": round((start - kibo_sample[0]) * 1000),
                              "hit": kibo_sample[1], "score": kibo_sample[2], "alerted": kibo_sample[3]},
                             "minimap_auto_done_failed": self.minimap_done_failed,
                             "last_minimap_auto_done_sample": None if minimap_done_sample is None else
                             {"age_ms": round((start - minimap_done_sample["at"]) * 1000),
                              "candidates": minimap_done_sample["candidates"],
                              "present": minimap_done_sample["present"],
                              "absent": minimap_done_sample["absent"],
                              "inconclusive": minimap_done_sample["inconclusive"],
                              "triggered": minimap_done_sample["triggered"]},
                             "paused_features": sorted(self.sampling_paused)},
                recent_transitions=[
                    {"ago_ms": round((start - observed) * 1000),
                     **dict(zip(("state", "foreground", "visible", "matchable",
                                 "circle_source", "hint"), values))}
                    for observed, values in diagnostic_transitions],
            )
            self.diagnostic_snapshot = image, foreground, visible, metadata
            period = 1 if capture_state == "未找到游戏" else self.period
            self.stop.wait(max(0, period - (perf_counter()-start)))


class SweepSampler:
    """游戏前台时读取按键状态和结算/HUD 像素。"""

    def __init__(self, capture, events):
        self.capture, self.events = capture, events
        self.reset_request = None
        self.mount = MountMonitor()
        self.catch = CatchMonitor()
        self.ocr = WinOcr()
        self.context = None
        self.auto_context = None
        self.auto_targets = None
        self.mount_enabled = True
        self.mount_thumb = None
        self.coverage_generation = None
        self.ocr_notice = object()
        self.mount_reported = None
        self.reset()

    def break_coverage(self):
        if self.coverage_generation is not None:
            self.events.put(("sweep_break", self.coverage_generation))
            self.coverage_generation = None

    def publish_ocr(self, requested):
        if requested:
            self.ocr.initialize()
        notice = self.ocr.notice if requested else None
        if notice != self.ocr_notice:
            self.ocr_notice = notice
            self.events.put(("ocr_capability", notice))

    def sample_auto(self, now, snapshot, fix, generation, options):
        enabled, overlay_rect = options
        hwnd, client, _ = snapshot
        context = hwnd, client[2:] if client else None, generation, enabled
        if context != self.auto_context:
            self.auto_context = context
            self.auto = AutoMarkMonitor()
            self.auto_fix = self.auto_start_fix = None
            self.next_exp = self.next_pickup = 0
        if not enabled or not client or self.ocr.unavailable:
            return
        if fix is not None:
            self.auto_fix = now, fix
        fresh = self.auto_fix is not None and now - self.auto_fix[0] <= FIX_MAX_AGE
        if not fresh:
            self.auto.finish(now, next_episode=True)
            self.auto_start_fix = None
            if self.auto.pending_puzzle is None:
                return
        in_progress = (
            self.auto.started is not None
            or self.auto.pending_puzzle is not None
            or self.auto_start_fix is not None
        )
        auto_targets = getattr(self, "auto_targets", None)
        if not in_progress and auto_targets is not None:
            anchor_fix = fix if fix is not None else (self.auto_fix[1] if fresh else None)
            if not minimap_done.has_target_within_meters(
                auto_targets, anchor_fix, METERS_PER_PIXEL, AUTO_GATE_METERS
            ):
                return
        size = client[2:]
        if now >= self.next_exp:
            self.next_exp = now + EXP_INTERVAL
            exp = exp_popup_region(*size)
            exp_screen = exp[0] + client[0], exp[1] + client[1], *exp[2:]
            crop = (None if overlay_rect is not None and intersects_roi(overlay_rect, exp_screen, margin=0)
                    else self.capture.grab_client(region=exp))
            if crop is None:
                self.auto.pending_puzzle = None
            else:
                visible = has_exp_badge(crop) and read_exp(crop, self.ocr.recognize) is not None
                started = self.auto.observe(now, visible, self.auto_fix[0] if fresh else None)
                puzzle = self.auto.finish_puzzle(now)
                if puzzle is not None:
                    self.events.put(("auto_done", (generation, puzzle[1], "puzzle_loot", now)))
                event = self.auto.finish(now, next_episode=started)
                if event and self.auto_start_fix is not None:
                    self.events.put(("auto_done", (generation, self.auto_start_fix, event[2], now)))
                    self.auto_start_fix = None
                if started:
                    self.auto.start(now)
                    self.auto_start_fix = self.auto_fix[1]
        if fresh and now >= self.next_pickup:
            self.next_pickup = now + TOAST_INTERVAL
            left = pickup_region(*size)
            left_screen = left[0] + client[0], left[1] + client[1], *left[2:]
            if overlay_rect is not None and intersects_roi(overlay_rect, left_screen, margin=0):
                return
            pickup = self.capture.grab_client(region=left)
            if pickup is None:
                return
            band = pickup_text_band(pickup)
            if has_pickup_text(band):
                hint = self.auto.observe_toast(now, classify_toasts(self.ocr.recognize(band)),
                                               self.auto_fix[1])
                if hint:
                    self.events.put(("auto_done", (generation, self.auto_fix[1], hint, now)))

    def reset(self, keep_mount=False):
        """keep_mount：只是游戏暂时失去焦点（比如点了地图软件切页签）时保留骑乘状态，不回到步行。"""
        self.active = False
        self.anchor = None
        self.mount_thumb = None
        self.next_mount = self.next_catch = 0
        if not keep_mount:
            self.mount.reset()
            self.mount_reported = None
        self.catch.reset()

    def sample_mount(self, now, client, generation):
        """游戏在前台且已定位时识别步行 / 骑乘；不需要开着「扫图」。结果变化时单独发给界面。"""
        if now < self.next_mount:
            return
        self.next_mount = now + MOUNT_SAMPLE_INTERVAL
        viewport = getattr(self.capture, "viewport", None)
        if getattr(self.capture, "cloud", False) is True and isinstance(viewport, tuple):
            # 云游戏多为手机版界面：在游戏画面里看右下角按钮。
            view = self.capture.grab_client(region=tuple(viewport))
            state = detect_mobile_mount_state(view)
            if state is None and view is not None:
                state = detect_mount_state(view)
        else:
            state = self.read_pc_mount(client[2:])
        if state is None:
            return
        mounted = self.mount.update(state).mounted
        if mounted != self.mount_reported:
            self.mount_reported = mounted
            self.events.put(("mount_state", (generation, mounted)))

    def read_pc_mount(self, size):
        """电脑版：先认右侧文字（退出骑乘 / Space = 骑乘，开启骑乘轮盘 = 步行），认不出再看技能栏形状。"""
        x, y, _, _ = region = mount_text_region(*size)
        view = self.capture.grab_client(region=region)
        if not isinstance(view, np.ndarray) or view.ndim != 3:
            return None
        if not self.ocr.unavailable:
            has_stable_state = (
                getattr(self, "mount_reported", None) is not None
                and getattr(self.mount, "_absent", 0) == 0
            )
            thumb = mount_view_thumb(view) if view.size else None
            if has_stable_state and mount_view_unchanged(getattr(self, "mount_thumb", None), thumb):
                return MountState(bool(self.mount.state.mounted))
            precheck = isinstance(self.ocr, WinOcr) or getattr(self, "precheck_mount_strokes", False)
            # 文字读不出（地图、菜单、过场、遮挡）就保持上一状态；形状判断误报较多，只在 OCR 不可用时用。
            for band in mount_text_bands(view, size[1]):
                if precheck and not has_mount_text_strokes(band):
                    continue
                state = mount_from_text(self.ocr.recognize(band))
                if state is not None:
                    self.mount_thumb = thumb
                    return state
            self.mount_thumb = None
            if not self.ocr.unavailable:
                return None
        mx, my = mount_crop(*size)
        return detect_mount_state(view[max(0, my - y):, max(0, mx - x):], size)

    def sample(self, now, snapshot, fix, generation, recording=True):
        force_mount = False
        if self.reset_request is not None and self.reset_request.is_set():
            self.reset_request.clear()
            self.mount.reset()
            self.mount_reported = None
            self.mount_thumb = None
            self.next_mount = 0
            force_mount = True
        if getattr(self.capture, "is_foreground", None) is False:
            self.break_coverage()
            if self.active:
                self.reset(keep_mount=True)
            return
        hwnd, client, _ = snapshot
        context = hwnd, client[2:] if client else None, generation
        if context != self.context:
            self.context = context
            self.reset()
        if fix is not None and client and (force_mount or getattr(self, "mount_enabled", True)):
            self.sample_mount(now, client, generation)
        if not recording:
            self.break_coverage()
            if self.active:
                self.reset(keep_mount=True)
            return
        if not client or (fix is None and self.capture.character_keys() is None):
            if self.active:
                self.reset(keep_mount=True)
            return
        self.active = True
        if fix is not None:
            self.catch.observe_absent()
            self.anchor = now, fix
            if recording:
                self.coverage_generation = generation
                self.events.put(("sweep_fix", (generation, fix, self.mount.state.mounted, now)))
            return
        if self.ocr.unavailable or not self.anchor or now < self.next_catch:
            return
        anchor_time, anchor = self.anchor
        # 结算会隐藏小地图，只使用进入结算前的近期位置。
        if now - anchor_time > 30:
            return
        self.next_catch = now + .6
        frame = self.capture.grab_client()
        if frame is None:
            return
        result = analyze_catch_frame(frame, self.ocr.recognize, enhance=True)
        action = self.catch.evaluate(result, now)
        if action is None:
            return
        if action[0] == "new":
            catch_id = uuid.uuid4().hex[:12]
            self.catch.bind_id(catch_id)
        else:
            catch_id = action[1]
        self.events.put(("sweep_catch", (generation, anchor, catch_id, action[0], result, frame)))


def search_outcome(vote, elapsed, scope, outcome):
    return {"region": vote.region if vote else scope, "score": vote.score if vote else None,
            "margin": vote.margin if vote else None, "scale": vote.scale if vote else None,
            "elapsed_ms": round(elapsed, 1), "outcome": outcome}


def timed_search(matcher, frame, region, scales=SCALES, clean=None):
    start = perf_counter()
    if clean is None:
        fix = matcher.global_search(frame, scales, region)
    else:
        fix = matcher.global_search(frame, scales, region, clean=clean)
    elapsed = (perf_counter()-start)*1000
    if scales is WIDE_SCALES:
        logging.info("宽范围搜索 %.1f 毫秒，最佳比例 %s，分数 %s", elapsed,
                     f"{fix.scale:.2f}" if fix else "—", f"{fix.score:.3f}" if fix else "—")
    return fix, elapsed


def replay(folder, matcher, region=None):
    tracker = Tracker(matcher, region)
    paths = sorted(folder.glob("*.png"))
    if not paths:
        raise ValueError(f"目录中没有截图 {folder}")
    for index, path in enumerate(paths):
        now = int(path.stem)/5 if path.stem.isdecimal() else index/5
        frame = read_image(path)
        start = perf_counter()
        fix, state, mode = tracker.step(frame, now)
        tracking_ms = (perf_counter()-start)*1000 if mode else None
        global_ms = None
        if (not fix or tracker.provisional) and tracker.matchable and tracker.search_due(now):
            scope = tracker.search_region
            vote, global_ms = timed_search(matcher, frame, scope, tracker.search_scales(), tracker.prepared_clean)
            verified = tracker.verify_search(vote, frame, now, now, scope)
            if verified:
                fix = verified
                state = "已定位"
        yield path, now, fix, state, tracking_ms, global_ms


def selftest(folder):
    maps = {region: MapData(region) for region in build_maps(status=print)}
    matcher = Matcher(maps)
    total = locked = 0
    for path, now, fix, state, _, _ in replay(folder, matcher):
        frame = read_image(path)
        heading = estimate_heading(frame) if state != "小地图不可见" else None
        total += state != "小地图不可见"
        locked += state == "已定位"
        coordinates = (f"{fix.region} {fix.x:.0f},{fix.y:.0f} "
                       f"分数={fix.score:.3f}") if fix else "—"
        angle = "—" if heading is None else f"{heading:.0f}°"
        print(f"{path.name} {state} {coordinates} 朝向={angle}")
    if total:
        print(f"定位 {locked}/{total} ({locked/total:.1%})")


def make_lan(maps_getter):
    from bsm.lan import LanServer
    return LanServer(maps_getter)


def wait_for_existing_window(find, timeout=5):
    deadline = perf_counter() + timeout
    while True:
        hwnd = find()
        if hwnd:
            return hwnd
        remaining = deadline - perf_counter()
        if remaining <= 0:
            return None
        sleep(min(.1, remaining))


def bring_existing_window_to_front():
    """已经开着一个时：把它的窗口调到最前面（用户主动双击启动，属于正常激活）；
    如果窗口所在的显示器已断开（窗口在所有屏幕之外），先挪回主屏幕。"""
    import ctypes
    from ctypes import wintypes as w
    user = ctypes.windll.user32
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except OSError:
        pass
    user.FindWindowW.restype = w.HWND
    hwnd = wait_for_existing_window(lambda: user.FindWindowW(None, "蓝原更好的地图 · APbetterMap"))
    if not hwnd:
        return
    hwnd = w.HWND(hwnd)
    if user.IsIconic(hwnd):
        user.ShowWindow(hwnd, 9)  # SW_RESTORE
    user.MonitorFromWindow.restype = w.HMONITOR
    if not user.MonitorFromWindow(hwnd, 0):  # MONITOR_DEFAULTTONULL：不在任何显示器上
        user.SetWindowPos(hwnd, None, 80, 80, 0, 0, 0x0001 | 0x0004)  # NOSIZE | NOZORDER
    user.ShowWindow(hwnd, 5)  # SW_SHOW
    user.SetForegroundWindow(hwnd)


def main():
    parser = argparse.ArgumentParser(description="蓝原更好的地图 APbetterMap")
    parser.add_argument("--selftest", type=Path, metavar="截图目录", help="离线跟踪截图")
    args = parser.parse_args()
    if args.selftest:
        cv2.setNumThreads(1)
        selftest(args.selftest)
        return
    try:
        run_window()
    except Exception as error:
        logging.exception("蓝原更好的地图启动失败")
        show_startup_error(error)


def show_startup_error(error):
    import ctypes
    ctypes.windll.user32.MessageBoxW(
        None, f"蓝原更好的地图启动失败：{error}，详见 logs\\bsm.log",
        "蓝原更好的地图", 0x10)


def acquire_instance_mutex(kernel):
    mutex = kernel.CreateMutexW(None, False, "Local\\APbetterMap.single")
    error = kernel.GetLastError()
    if not mutex:
        raise OSError(f"无法创建单实例互斥锁（Windows 错误 {error}）")
    return mutex, error == 183


def run_window():
    import ctypes
    from ctypes import wintypes as w
    kernel = ctypes.windll.kernel32
    kernel.CreateMutexW.restype = w.HANDLE
    _mutex, exists = acquire_instance_mutex(kernel)
    if exists:
        kernel.CloseHandle(w.HANDLE(_mutex))
        bring_existing_window_to_front()
        return
    startup_error = None
    try:
        with TemporaryFile(dir=ROOT):
            pass
        setup_logging(console=sys.stderr is not None)
    except OSError as error:
        startup_error = map_error_message(f"软件目录或日志目录无法写入（{error}）")
    cv2.setNumThreads(1)
    configure_process()
    import tkinter as tk
    from bsm.ui import MapWindow
    settings = load()
    settings.pop("calibration", None)
    from bsm.hotkey import GlobalHotkey
    hotkey = GlobalHotkey()
    done_hotkey = GlobalHotkey(binding_id=2)
    try:
        from bsm.capture import foreground
        previous = foreground()  # 启动前的前台窗口（通常是游戏），稍后还给它
        try:  # 让任务栏显示本软件自己的图标，而不是 Python 的
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("APbetterMap")
        except (AttributeError, OSError):
            pass
        root = tk.Tk()
        root.withdraw()
        from bsm.mapdata import RESOURCES
        icon = RESOURCES / "assets" / "app.ico"
        if icon.exists():
            try:
                root.iconbitmap(default=str(icon))
            except tk.TclError:
                logging.warning("无法设置窗口图标", exc_info=True)
        worker = LiveWorker(float(settings["hz"]),
                            None if settings["region"] == "auto" else settings["region"])
        worker.prefer = settings.get("last_region")  # 先加载上次所在的区域
        if startup_error:
            worker.events.put(("loading", startup_error))
            worker.status(startup_error)
        worker.start()
        window = MapWindow(root, settings, worker, make_lan, hotkey, done_hotkey)
        window.show(previous)
        if not hotkey.start(window.overlay.settings["hotkey"]):
            window.overlay_key_notice.set("快捷键被占用")
        if not done_hotkey.start(window.overlay.settings["done_hotkey"]):
            window.done_key_notice.set("快捷键被占用")
        window.search_migration()
        root.mainloop()
    finally:
        hotkey.stop()
        done_hotkey.stop()
        kernel.CloseHandle(w.HANDLE(_mutex))


if __name__ == "__main__":
    main()

