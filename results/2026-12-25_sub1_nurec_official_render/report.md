# 서브1 Instant NuRec 공식 렌더러(gsplat) 재평가 (2026-12-25)

## 질문
기존 NuRec 렌더는 순수 PyTorch 자체 렌더러였다. 격자 무늬·흐림 중 얼마가 렌더러 근사 몫이고, 얼마가 NuRec 재구성 자체 몫인가?

## 방법
- 기존 PLY 그대로 재사용: 전방1대 pa-front PLY(1,883,525개), 5대 pa-multiview PLY(1,892,313개). 재추론 없음.
- 공식 경로: Instant NuRec `render_preview.py` 프로필 그대로 — gsplat `rasterization`, 전방은 FTheta(어안 왜곡 모델) + 3DGUT unscented transform(UT, 비선형 카메라 투영을 표본점으로 근사) + ParallelBatch eval3d(3D 공간에서 가우시안 응답 계산) + world rays(픽셀별 광선), 후방 GT 시점은 pinhole gsplat.
- 같은 시점·같은 18프레임·같은 지표(SSIM, 엣지 유지율, 커버리지 alpha>0.5)·같은 배경색(0.62,0.75,0.88)으로 자체 렌더러 결과와 쌍 비교.
- 라이선스: gsplat Apache-2.0(설치 패키지 헤더 확인). nvdiffrast(비상업 제한)는 쓰지 않음. NuRec 가중치는 NVIDIA Open Model License, 연구 격리 유지.

## 결과 (18프레임 평균)

| 시점 | 렌더러 | SSIM | 엣지 | 커버리지 |
|---|---|---:|---:|---:|
| 전방 입력 시점 | 자체 PyTorch | 0.5035 | 0.4286 | 0.9105 |
| 전방 입력 시점 | 공식 gsplat | 0.4993 | 0.3797 | 0.8520 |
| 후방 GT 5대 | 자체 PyTorch | 0.4415 | 0.116 | 0.841 |
| 후방 GT 5대 | 공식 gsplat | 0.4505 | 0.0966 | 0.8456 |

- 전방: SSIM -0.0042, 엣지 -0.049, 커버리지 -0.059. 공식 렌더가 오히려 약간 낮다.
- 후방: SSIM +0.0090, 엣지 -0.019, 커버리지 +0.005. SSIM만 소폭 오르고 엣지는 더 낮다(더 뭉개짐).
- 사진 확인: 격자 무늬가 공식 렌더에서도 그대로, 후방에서는 오히려 더 또렷하게 보인다. 격자는 렌더러 근사가 아니라 가우시안 배치 자체의 규칙적 패턴이다.

## 해석
- 렌더러 몫은 SSIM 기준 전방 -0.004, 후방 +0.009 수준으로 작고 방향도 일관되지 않다. 자체 렌더러가 결과를 부풀리지도, 크게 깎지도 않았다.
- 따라서 기존 결론 유지: NuRec zero-shot 약함(전방 천장 ~0.50, 후방 0.44~0.45)은 재구성 자체(CARLA 도메인 차이, 504×280 저해상도, 후방 외삽) 몫이다. 렌더러 교체로 뒤집히지 않는다.
- 엣지 유지율은 두 시점 모두 공식 렌더가 더 낮다. 자체 렌더러의 반경 클램프(24px)·공분산 +0.3 같은 근사가 오히려 선명도를 조금 보탰던 셈이다. SSIM만으로 보면 후방 +0.009를 개선으로 읽을 수 있으나, 그림·엣지 기준으로는 개선이 아니다(블러로 산 SSIM 기각 원칙 적용).
- 채택 게이트(ΔSSIM +0.01, 엣지 80%, 커버리지 0.85)와 메인라인 0.6061 대비로는 여전히 크게 미달. 판정 변화 없음: zero-shot 기각 유지, 다음은 서브2 파인튜닝 파일럿 게이트.

## 설치 기록 (재현용)
- 서브1에 시스템 CUDA 툴킷·nvcc 없음, gcc 15.3은 CUDA 12.8 nvcc 미지원. NVIDIA 공식 redist(CUDA 12.8 nvcc/cudart/cccl)와 Ubuntu gcc-14를 홈 디렉터리에 로컬 추출해 빌드(시스템 설치 없음, 삭제 없음).
- gsplat 커널 47개 중 대형 3개(RasterizeToPixelsFromWorld*)가 각 ~30분 수준으로 느려, 마지막 1개는 -O1로 컴파일하고 수동 링크했다. 렌더 수치에는 영향 없는 최적화 수준 차이만 있다.
- gsplat JIT 로더가 build.ninja를 재생성해 전체 재빌드를 시도하므로, 링크된 .so를 직접 로드해 `gsplat.csrc`로 주입하는 방식으로 우회했다(render_gsplat.py).
- pinhole 경로에서 backgrounds 인자 shape 검사가 내부 기본값과 충돌해, 배경은 alpha 합성으로 직접 넣었다(자체 렌더러와 같은 배경색).

## 파일
- render_gsplat.py, make_media.py, metrics.json
- compare_front_gsplat_frame14.jpg, compare_rear5_gsplat_frame14.jpg
- gt_vs_front_gsplat.mp4, gt_vs_rear5_gsplat.mp4 (GT|결과 2분할)
