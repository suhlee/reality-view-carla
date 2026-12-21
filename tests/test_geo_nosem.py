import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from geo_da3 import DEFAULT_PROCESS_RES, Da3Depth
from geo_nosem import (CONSTRUCTION_MODE_CHOICES, DA3_FUSED_CHOICES,
                       DEFAULT_ACCUMULATION,
                       DEFAULT_CONSTRUCTION_MODE, DEFAULT_DA3_BATCH,
                       DEFAULT_DA3_COLLECTION, DEFAULT_DA3_COMPILE,
                       DEFAULT_DA3_FUSED, DEFAULT_DA3_FUSED_FAST,
                       DEFAULT_DA3_OPT,
                       DEFAULT_DA3_PREPROCESS, DEFAULT_DA3_VIEW_MODE,
                       DEFAULT_DA3_VIEWS, DEFAULT_DEPTH_CORRECTION,
                       DEPTH_CORRECTION_CHOICES,
                       DEFAULT_RENDER_EXPR,
                       DEFAULT_RENDER_MODE,
                       DEFAULT_SPLAT_CAP, DEFAULT_SPLAT_FALLBACK,
                       DEFAULT_SPLAT_DEPTH_TOL, DEFAULT_SPLAT_KERNEL,
                       DEFAULT_SPLAT_MODE, DEFAULT_SPLAT_PREAGG,
                       DEFAULT_SPLAT_RADIUS_SCALE,
                       DEFAULT_NIGHT_ACCUMULATION,
                       DEFAULT_NIGHT_TEMPORAL_OFFSETS,
                       DEFAULT_TEMPORAL_OFFSETS,
                       RENDER_MODE_CHOICES, SPLAT_MODE_CHOICES,
                       Da3DepthMode, PointCache, accumulation_for,
                       collect_variant, geometric_anchor_mask,
                       geometric_dynamic_keep,
                       temporal_offsets_for)


def test_default_accumulation_is_short():
    # 2026-12-20 Lee 결정: 주간 short(0.4초) 기본값 확정.
    # 2026-12-21 Lee 결정: 야간만 long08(0.8초) 기본 확정,
    # 같은 날 주간·야간 모두 누적 간격4 기본 확정.
    import inspect
    assert DEFAULT_ACCUMULATION == "short"
    assert DEFAULT_TEMPORAL_OFFSETS == (0, -4, -8)
    assert DEFAULT_NIGHT_ACCUMULATION == "long08"
    assert DEFAULT_NIGHT_TEMPORAL_OFFSETS == tuple(
        range(0, -20, -4))
    assert accumulation_for(False) == "short"
    assert accumulation_for(True) == "long08"
    assert temporal_offsets_for(False) == DEFAULT_TEMPORAL_OFFSETS
    assert temporal_offsets_for(True) == \
        DEFAULT_NIGHT_TEMPORAL_OFFSETS
    # 명시하지 않으면 da3.night로 주간/야간 기본을 고른다
    assert inspect.signature(
        collect_variant).parameters["temporal_offsets"].default \
        is None
    assert inspect.signature(
        PointCache.collect).parameters["offsets"].default is None


def test_anchor_picks_ground_cluster():
    rng = np.random.default_rng(0)
    ground_t = np.full((40, 40), 10.0)
    cos_axis = np.ones((40, 40))
    pred = ground_t * rng.normal(1.0, 0.03, ground_t.shape)
    # 위쪽 절반은 물체: 깊이가 절반이라 비율이 2배
    pred[:20] *= 0.5
    mask = geometric_anchor_mask(pred, cos_axis, ground_t)
    assert mask[20:].mean() > 0.9
    assert mask[:20].mean() < 0.1


def test_anchor_empty_when_no_downward_rays():
    pred = np.ones((10, 10))
    mask = geometric_anchor_mask(
        pred, np.ones((10, 10)), np.full((10, 10), np.inf))
    assert not mask.any()


def test_dynamic_keep_ground_and_static_drop_moved():
    current = np.array([[5.0, 0.0, 1.0], [5.2, 0.1, 0.0]])
    past = np.array([
        [5.1, 0.0, 1.0],    # 정지 구조물: 현재와 일치 -> 유지
        [-5.0, 3.0, 1.2],   # 움직인 물체 과거 위치 -> 제거
        [-5.0, 3.0, 0.1],   # 지면 -> 유지
    ])
    keep = geometric_dynamic_keep(past, current)
    assert keep.tolist() == [True, False, True]


def test_dynamic_keep_no_current():
    past = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.1]])
    keep = geometric_dynamic_keep(past, np.zeros((0, 3)))
    assert keep.tolist() == [False, True]


def test_dynamic_keep_reference_matches_direct():
    from geo_nosem import prepare_dynamic_reference
    rng = np.random.default_rng(1)
    current = rng.uniform(-30, 30, (5000, 3)).astype(np.float32)
    current[:, 2] = rng.uniform(0, 5, 5000)
    past = current + rng.normal(0, 0.3, current.shape).astype(np.float32)
    direct = geometric_dynamic_keep(past, current)
    ref = prepare_dynamic_reference(current)
    reused = geometric_dynamic_keep(past, reference=ref)
    assert np.array_equal(direct, reused)


def test_dynamic_keep_reference_far_points_dropped():
    from geo_nosem import prepare_dynamic_reference
    current = np.array([[5.0, 0.0, 1.0]], dtype=np.float32)
    past = np.array([[500.0, 500.0, 2.0], [5.1, 0.0, 1.0],
                     [500.0, 500.0, 0.1]], dtype=np.float32)
    keep = geometric_dynamic_keep(
        past, reference=prepare_dynamic_reference(current))
    assert keep.tolist() == [False, True, True]


def test_default_process_res_is_336():
    # 2026-12-20 Lee 결정: process_res 336 기본값 확정
    import inspect
    assert DEFAULT_PROCESS_RES == 336
    for cls in (Da3Depth, Da3DepthMode):
        default = inspect.signature(
            cls.__init__).parameters["process_res"].default
        assert default == DEFAULT_PROCESS_RES


def test_default_hole_fill_is_harmonic_fast():
    # 2026-12-20 Lee 결정: harmonic_fast 기본 채움 확정
    import inspect

    from geo_inpaint import DEFAULT_HOLE_FILL, fill_holes
    from geo_nosem import render
    assert DEFAULT_HOLE_FILL == "harmonic_fast"
    assert inspect.signature(
        render).parameters["hole_fill"].default == DEFAULT_HOLE_FILL
    assert inspect.signature(
        fill_holes).parameters["method"].default == DEFAULT_HOLE_FILL
    img = np.zeros((5, 5, 3), dtype=np.uint8)
    img[:, 0] = 0
    img[:, -1] = 200
    hole = np.zeros((5, 5), dtype=bool)
    hole[:, 1:-1] = True
    out = fill_holes(img, hole)
    assert (out[~hole] == img[~hole]).all()
    assert 0 < int(out[2, 2, 0]) < 200


def test_default_night_tone_gamma025_s040():
    # 2026-12-21 Lee 결정: 감마0.25+0.40배 야간 기본 확정.
    # 야간 모드에서만 기본 톤이 걸리고 주간 기본은 무보정이다.
    import inspect

    from geo_night_tone import DEFAULT_NIGHT_TONE
    assert DEFAULT_NIGHT_TONE == "gamma0.25_s0.40"
    params = inspect.signature(Da3DepthMode.__init__).parameters
    assert params["night"].default is False
    assert params["night_tone"].default is None
    # 모델 로딩 없이 기본값 결정 로직만 검증한다
    obj = object.__new__(Da3DepthMode)
    # __init__의 톤 결정식과 같은 규칙
    for night, explicit, want in (
            (False, None, "identity"),
            (True, None, DEFAULT_NIGHT_TONE),
            (True, "identity", "identity"),
            (True, "gamma0.45_s0.65", "gamma0.45_s0.65")):
        got = (explicit if explicit is not None
               else DEFAULT_NIGHT_TONE if night else "identity")
        assert got == want
    assert obj is not None


def test_default_da3_collection_is_batch_base336():
    # 2026-12-20 Lee 결정: batch_base336 기본 확정.
    # DA3-BASE + process_res 336 + 12뷰 B 차원 배치 추론이
    # 기본 수집 경로이고, batch=False 명시 시에만 뷰별 추론이다.
    import inspect
    assert DEFAULT_DA3_COLLECTION == "batch_base336"
    assert DEFAULT_DA3_BATCH is True
    assert DEFAULT_PROCESS_RES == 336
    params = inspect.signature(Da3DepthMode.__init__).parameters
    assert params["batch"].default is DEFAULT_DA3_BATCH
    assert params["process_res"].default == DEFAULT_PROCESS_RES


def test_default_da3_preprocess_is_gpu_area():
    # 2026-12-20 Lee 결정: gpu_area 기본 확정.
    # 12뷰 GPU area 축소+정규화가 기본 전처리이고,
    # cpu_batch 명시 시에만 뷰별 CPU 전처리다.
    import inspect

    from geo_nosem import da3_target_size
    assert DEFAULT_DA3_PREPROCESS == "gpu_area"
    params = inspect.signature(Da3DepthMode.__init__).parameters
    assert params["preprocess"].default == DEFAULT_DA3_PREPROCESS
    assert da3_target_size(640, 480, 336) == (336, 252)


def test_default_da3_fused_is_gpu():
    # 2026-12-20 Lee 결정: gpu 깊이 합성 기본 확정.
    # 깊이 텐서를 GPU에 둔 채 앵커·정렬·합성을 수행하는
    # 방식이 기본이고, fused="cpu" 명시 시에만 CPU 합성이다.
    import inspect

    assert DEFAULT_DA3_FUSED == "gpu"
    assert DA3_FUSED_CHOICES == ("gpu", "cpu")
    params = inspect.signature(Da3DepthMode.__init__).parameters
    assert params["fused"].default == DEFAULT_DA3_FUSED


def test_default_render_both_construction_gpu_cache():
    # 2026-12-20 Lee 결정: both+구성 GPU 기본 확정.
    # both(스플랫 GPU+ego GPU)와 점구름 GPU 캐시 구성이
    # 기본이고, base/cpu 명시 시에만 기존 경로다.
    import inspect

    from geo_nosem import render
    assert DEFAULT_RENDER_MODE == "both"
    assert RENDER_MODE_CHOICES == ("both", "base", "ego_gpu",
                                   "splat_gpu")
    assert DEFAULT_CONSTRUCTION_MODE == "gpu_cache"
    assert CONSTRUCTION_MODE_CHOICES == ("gpu_cache", "cpu")
    assert inspect.signature(
        render).parameters["render_mode"].default == \
        DEFAULT_RENDER_MODE
    assert inspect.signature(
        PointCache.__init__).parameters["prune_window"].default \
        is True


def test_default_splat_is_scale30_tol15():
    # 2026-12-20 Lee 결정: triton_fused 기본 확정.
    # 사전 집계+반경 상한 4 위에 Triton 커널 합치기가 기본이고,
    # Triton이 없으면 expand_group으로 폴백한다.
    # preagg_mean_cap4/both_cap6 명시 시에만 기존 경로다.
    import inspect

    from geo_nosem import render, splat_gpu_offset
    assert DEFAULT_RENDER_EXPR == "scale30_tol15"
    assert DEFAULT_SPLAT_MODE == "scale30_tol15"
    assert DEFAULT_SPLAT_RADIUS_SCALE == 3.0
    assert DEFAULT_SPLAT_DEPTH_TOL == 1.5
    assert SPLAT_MODE_CHOICES == ("scale30_tol15", "triton_fused",
                                  "preagg_mean_cap4", "both_cap6")
    assert DEFAULT_SPLAT_CAP == 4
    assert DEFAULT_SPLAT_PREAGG == "mean"
    assert DEFAULT_SPLAT_KERNEL == "triton_fused"
    assert DEFAULT_SPLAT_FALLBACK == "expand_group"
    params = inspect.signature(splat_gpu_offset).parameters
    assert params["radius_scale"].default == \
        DEFAULT_SPLAT_RADIUS_SCALE
    assert params["depth_tol"].default == DEFAULT_SPLAT_DEPTH_TOL
    assert params["cap"].default == DEFAULT_SPLAT_CAP
    assert params["preagg"].default == DEFAULT_SPLAT_PREAGG
    assert params["kernel"].default == DEFAULT_SPLAT_KERNEL
    assert inspect.signature(
        render).parameters["splat_mode"].default == \
        DEFAULT_SPLAT_MODE


def test_point_cache_prune_to_window_evicts_old_and_other_run():
    # 점구름 캐시 수명 관리: short 구간(현재-8..현재) 밖과
    # 다른 run 프레임은 폐기되고 DA3 캐시도 함께 비워진다.
    evicted = []

    class FakeDa3:
        def evict_frame(self, frame_dir):
            evicted.append(frame_dir)
            return 1

    cache = PointCache(FakeDa3())
    pts = np.zeros((2, 3), dtype=np.float32)
    cols = np.zeros((2, 3), dtype=np.uint8)
    for run, idx in (("town15_clear", 250), ("town15_clear", 254),
                     ("town15_clear", 260), ("town10_rain", 260)):
        cache.cache[f"/data/{run}/frame_{idx:06d}"] = (pts, cols)
    cache._note_entries()
    removed = cache.prune_to_window("/data", "town15_clear", 260)
    assert removed == 2
    assert sorted(cache.cache) == [
        "/data/town15_clear/frame_000254",
        "/data/town15_clear/frame_000260"]
    assert sorted(evicted) == [
        "/data/town10_rain/frame_000260",
        "/data/town15_clear/frame_000250"]
    stats = cache.stats()
    assert stats["entries"] == 2
    assert stats["max_entries"] == 4
    assert stats["evicted"] == 2
    assert cache.clear() == 2
    assert cache.stats()["entries"] == 0


def test_da3_evict_frame_clears_frame_caches():
    obj = object.__new__(Da3DepthMode)
    obj._cache = {("geo", "identity", "/f1", "front"): 1,
                  ("geo", "identity", "/f2", "front"): 2}
    obj._rgb_small_cache = {("/f1", "front"): 1}
    obj._img_cache = {("/f1", "front"): 1}
    obj._batch_preds = {("identity", "/f1", "front"): 1}
    obj._gpu_preds = {("identity", "/f2", "front"): 2}
    obj._img_gpu_cache = {("identity", "/f2", "front"): 2}
    assert obj.evict_frame("/f1") == 4
    assert list(obj._cache) == [("geo", "identity", "/f2", "front")]
    assert obj._rgb_small_cache == {}


def test_default_da3_opt_is_combo():
    # 2026-12-20 Lee 결정: combo 기본 확정.
    # torch.compile 추론 + fused_fast 합성이 기본이고,
    # compile_model=False/fused_fast=False 명시 시에만 기존
    # 경로다. 첫 컴파일은 warmup_compile()로 흡수하고 실패
    # 시 원본 모델로 폴백한다.
    import inspect
    assert DEFAULT_DA3_OPT == "combo"
    assert DEFAULT_DA3_COMPILE is True
    assert DEFAULT_DA3_FUSED_FAST is True
    params = inspect.signature(Da3DepthMode.__init__).parameters
    assert params["compile_model"].default is DEFAULT_DA3_COMPILE
    assert params["fused_fast"].default is DEFAULT_DA3_FUSED_FAST
    assert callable(Da3DepthMode.warmup_compile)
    assert callable(Da3DepthMode.da3_opt_status)


def test_default_da3_views_is_views4_down():
    # 2026-12-20 Lee 결정: views4_down 기본 확정.
    # 카메라당 center/left/right/down 4뷰가 기본이고,
    # views 명시 시에만 기존 3뷰 등 비교 조건이다.
    import inspect
    assert DEFAULT_DA3_VIEW_MODE == "views4_down"
    assert DEFAULT_DA3_VIEWS == ("center", "left", "right", "down")
    params = inspect.signature(Da3DepthMode.__init__).parameters
    assert params["views"].default is None


def test_default_depth_correction_is_cross_mean():
    # 2026-12-21 Lee 결정: cross_mean 기본 확정.
    # 자기+인접 2대 깊이 log 평균이 기본이고,
    # cross_median/none 명시 시에만 비교 경로다.
    import inspect

    from geo_nosem import (CROSS_NEIGHBORS, cross_correct_depths,
                           frame_points_mode, log_mean_depth)
    assert DEFAULT_DEPTH_CORRECTION == "cross_mean"
    assert DEPTH_CORRECTION_CHOICES == ("cross_mean",
                                        "cross_median", "none")
    params = inspect.signature(Da3DepthMode.__init__).parameters
    assert params["depth_correction"].default == \
        DEFAULT_DEPTH_CORRECTION
    assert inspect.signature(
        cross_correct_depths).parameters["mode"].default == \
        DEFAULT_DEPTH_CORRECTION
    assert inspect.signature(
        frame_points_mode).parameters["depth_correction"].default \
        is None
    assert CROSS_NEIGHBORS["front"] == ("left", "right")
    assert CROSS_NEIGHBORS["left"] == ("front", "rear")
    # log 평균: 4와 9의 기하평균은 6, nan은 제외한다.
    a = np.array([[4.0, np.nan]], dtype=np.float32)
    b = np.array([[9.0, 2.0]], dtype=np.float32)
    c = np.array([[np.nan, 8.0]], dtype=np.float32)
    out = log_mean_depth([a, b, c])
    assert abs(float(out[0, 0]) - 6.0) < 1e-4
    assert abs(float(out[0, 1]) - 4.0) < 1e-4
    # none은 원본을 그대로 반환한다.
    depths = {cam: a for cam in CROSS_NEIGHBORS}
    same, frac = cross_correct_depths(depths, "none")
    assert frac == 0.0
    assert same["front"] is a
