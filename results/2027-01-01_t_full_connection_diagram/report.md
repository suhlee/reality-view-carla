# T안 전체 연결 그림

- 지시: Lee 2027-01-01 10:12 KST "T안도" (전체 연결 그림).
- 그림: `t_full_connection_diagram.png` (1920×1680). 눈으로 확인 완료.
- 흐름: 어안 RGB 4대 + 깊이 센서/자세 → 아틀라스 투영(1536×1536, ±15m, 관측/구멍 칸) → raw branch(DINOv2+RGB CNN)와 geometry branch(아틀라스 정렬 RGB+마스크) 병렬 → Spatial Adapter(patch xy·camera ray·yaw sin/cos·시간·modality, 집중 구멍·경계) → 관측 칸 고정 경로와 UNet 빈칸 생성(층 주입 ON/OFF) → 완성 아틀라스 합침(관측=원래 값, 구멍=생성값 교체) → 뒤 8m·높이 5m 렌더링. 대표15 0.7285.
- 출처: `2027-01-01_t_design_diagram/report.md`, `2027-01-01_t_parallel_fusion/report.md`.
