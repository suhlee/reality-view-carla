#!/usr/bin/env python3
"""자차(ego) 분리 합성 (2026-12-22 Lee 지시, 파이프라인 전체 적용).

자차는 추론 대상이 아니다. 알려진 모델을 평활 이후 맨 위에
불투명 합성하고, 자차 영역 안쪽 점은 렌더 전에 제거하며,
평활(EMA·SLERP 표시)은 주변 장면에만 적용한다.

사용법:
- filter_ego_points(points, colors): 자차 상자 안쪽 점 제거
- render_surround_*: ego=False 렌더 + 구멍 채움 (자차 없음)
- composite_ego_opaque(img): 평활 끝난 화면 위에 자차 불투명 합성
  (깊이 버퍼를 무한대로 줘서 항상 맨 위, 내부 알파 1)
- ego_coverage(covs): 자차 영역을 커버리지에 포함해 재계산
"""
import numpy as np

from geo_reproject import EGO_HALF

EGO_MARGIN = 0.25


def filter_ego_points(points, colors):
    """자차 상자(여유 0.25m) 안쪽 점 제거. numpy/torch 모두."""
    if hasattr(points, "detach"):
        import torch
        keep = ~((points[:, 0].abs() < EGO_HALF[0] + EGO_MARGIN)
                 & (points[:, 1].abs() < EGO_HALF[1] + EGO_MARGIN)
                 & (points[:, 2] < EGO_HALF[2]))
        return points[keep], colors[keep]
    pts = np.asarray(points)
    keep = ~((np.abs(pts[:, 0]) < EGO_HALF[0] + EGO_MARGIN)
             & (np.abs(pts[:, 1]) < EGO_HALF[1] + EGO_MARGIN)
             & (pts[:, 2] < EGO_HALF[2]))
    return pts[keep], np.asarray(colors)[keep]


def fill_surround_holes(img, zbuf):
    from geo_inpaint import fill_holes
    hole = ~np.isfinite(zbuf)
    if hole.any():
        img = fill_holes(img, hole, "harmonic_fast")
    return img


_ego_mask_cache = {}


def ego_pixel_mask(width=768, height=432):
    """자차 실루엣 픽셀 마스크 (절차적 근사, 커버리지 계산용)."""
    key = (width, height)
    if key not in _ego_mask_cache:
        from geo_ego import ego_mask
        _ego_mask_cache[key] = ego_mask(width, height)
    return _ego_mask_cache[key]


def composite_ego_opaque(img, brightness=1.0):
    """평활 이후 맨 위에 자차를 불투명 합성한다."""
    from geo_nosem import draw_ego_gpu_or_default
    zbuf = np.full(img.shape[:2], np.inf, dtype=np.float32)
    out, _ = draw_ego_gpu_or_default(img, zbuf, brightness=brightness)
    return out


def composite_sequence_opaque(imgs, brightness=1.0):
    return [composite_ego_opaque(im, brightness) for im in imgs]


def coverage_with_ego(surround_cov):
    """주변 커버리지에 자차 영역(항상 그려짐)을 합친 값."""
    mask = ego_pixel_mask()
    frac = float(mask.mean())
    return surround_cov * (1.0 - frac) + frac
