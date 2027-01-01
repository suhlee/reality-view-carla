# 심층 리서치 보강·추가 대안 큐 맨 뒤 추가 (2027-01-01 10:46 KST Lee 지시)

전체 우선순위 1~14를 서버 특성에 맞춰 나눠 각 큐 맨 뒤에 하나씩 넣었고, grep으로 제목 존재를 검증했다. 기존 큐 항목과 실행 중인 서브1 T 병렬·서브2 O2 FLUX 병렬은 중단하지 않았다.

## 메인 (`/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md` 맨 뒤)
기존: B 병렬 → F2 adapter → F2 redo → B redo → C three-axis → E three-axis → F2 generation resolution → F2 부품 재실험
추가:
- [우선순위 4-F2] F2 보강
- [우선순위 9] Z안 Spatial FiLM/adaLN (생성 해상도 축소 필요 시 서브 재배정)
- [우선순위 14] B/C/E 보강

## 서브1 (`/mnt/data/suhlee/t-3d-space-20261230/queue_stage4_onward.md` 맨 뒤)
기존: T 병렬 실행 중 → stage d → target-map → atlas range → G2 → U 재실험 → W 재실험
추가:
- [우선순위 1] Y안 ControlNet식 additive dual branch
- [우선순위 2] T 보강 (아틀라스 hole-only)
- [우선순위 6] AA안 어안 BEV query deformable atlas
- [우선순위 10] AD안 관측 memory 우선, never-seen hole만 생성
- [우선순위 12] W 보강
- [우선순위 13] G/T-G 보강

## 서브2 (`/mnt/hdd/suhlee/o2-flux-queue-20261230/queue.md` 맨 뒤)
기존: O2 FLUX 병렬 실행 중 → O2 재투입 → V2 raw+geometry → Q15 → 깊이 재수집 → true1920 → Q14 재실험 → V 재실험 → O2 부품 재실험
추가:
- [우선순위 3] V2 보강 (Self-Forcing)
- [우선순위 4-O2] O2 보강
- [우선순위 5] X 보강 (WanDrive식 재정의)
- [우선순위 7] AB안 깊이 앵커링 feed-forward Gaussian+3DGUT
- [우선순위 8] AC안 Pixel MeanFlow Hourglass DiT
- [우선순위 11] AE안 Gaussian occupancy streaming

## 공통 조건 (각 큐 항목에 기록)
pose branch 별도 추가, 관측 고정, 구멍·경계만 생성, 조건별 통로 분리, 층 주입 ON/OFF 둘 다, branch별 remove/far-shuffle, fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거, 게이트 ΔSSIM ≥ +0.01·edge ≥ 80%·표시50 하락 없음, 해상도 표기, 서브 VRAM 30% 규칙.

## 판단 근거
- Y/T/AA/AD/W/G·T-G는 아틀라스·geometry 계열이라 서브1, V2/O2/X/AB/AC/AE는 O2·V·Gaussian 계열이라 서브2, F2/Z/B·C·E는 메인 SDXL 계열이라 메인에 배정했다.
- 우선순위 4 O2/F2 보강은 서버가 달라 4-O2(서브2)와 4-F2(메인)로 나눠 둘 다 넣었다. 그래서 항목 수는 15개 행, 우선순위 번호는 1~14 전부 포함이다.
