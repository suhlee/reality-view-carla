# Reality View 실험 교훈 점검 체크리스트

Lee 지시 2027-01-01 13:50 KST: 실험 결과로 배운 경험과 노하우를 다른 실험들의 점검 포인트로 사용한다.
적용: 실행 중인 팔은 중단하지 않고, 다음 실험/다음 팔부터 적용한다.

## 1. 본학습 전 토큰 붕괴 진단과 게이트
- [ ] 본학습 전에 branch별 correct vs far-shuffle cosine, branch gradient 비율, attention entropy, 8장면 overfit 감소, far-shuffle gap을 측정한다.
- [ ] 기준(assistant 제안 진단 기준, Lee 게이트 아님): cosine ≤0.95, gradient 비율 0.2~5.0, entropy 정규화 ≤0.95, overfit 감소 ≥30%, far-shuffle gap ≥0.005 L1.
- [ ] cosine ≥0.99이거나 gradient가 기준 밖이면 본학습에 들어가지 말고 원인을 고쳐 재측정한다. 기준 미달인 채 진행하면 그 사실과 이유를 기록한다.
- 근거: 서브1 geometry 진단 통과 조합(cosine 0.550, gradient 비율 0.555, entropy 0.776, overfit 감소 64.4%, far-shuffle gap 0.0572). 반대로 O2 FLUX geometry cosine 1.0, V2 geometry 0.99917/pose 0.99985, T 병렬 geometry 0.98944/entropy 0.9946은 전부 입력 사용 증거 없음으로 끝났다. V 재실험은 cosine 0.99913에서 본학습을 금지하고 고친 뒤 0.68902로 진행했다.

## 2. centering 순서
- [ ] centering은 내용 토큰에만 LayerNorm → token mean centering → xy 추가 순서로 적용한다. modality/ray/pose/time 임베딩은 작게(예: 0.1 축소) 더한다.
- [ ] 임베딩이 이미 들어간 토큰을 함께 centering한 뒤 xy+modality+time을 다시 더하지 않는다. 장면 무관 임베딩이 centering 뒤 되살아나 cosine을 지배한다.
- [ ] cosine은 임베딩 전/후를 따로 기록한다.
- 근거: 진단 원본은 내용 토큰만 centering해 통과했고, V2/O2 구현은 임베딩 포함 토큰을 함께 centering한 뒤 임베딩을 재추가해 cosine이 0.999 수준으로 남았다. 단, 초기화 차이도 있어 centering 순서만으로 전부를 설명하지 않는다.
- 주의: dense FiLM 공간 평균 centering은 Q15에서 fusion 0.6866 대비 centered 0.6853으로 낮았다. 토큰 어댑터 centering과 dense FiLM centering을 같은 것으로 취급하지 않는다.

## 3. geometry 인코더 zero-init / base RGB 무시 점검
- [ ] geometry 입력에 base RGB가 포함됐는지, 그 채널이 zero-init이라 초기부터 무시되지 않는지 확인한다.
- [ ] 학습된 geometry 인코더를 재사용할 때 장면 구분(cosine)이 살아 있는지 먼저 측정한다. 붕괴했으면 geometry/depth 인코더만 재초기화(base RGB 채널 포함)하고 재측정한다.
- 근거: V 재실험에서 학습된 geometry 인코더 + base RGB 채널 zero-init이 cosine 0.99913, gradient raw의 1/17의 원인이었고, 재초기화 후 cosine 0.68902, gradient 비율 0.26으로 회복했다.

## 4. 입력 사용 증거 판정
- [ ] fusion이 remove보다 높고 far-shuffle보다도 높을 때만 입력 사용 증거로 인정한다. 하나라도 아니면 "입력 사용 증거 없음"으로 보고한다.
- [ ] branch별 remove/far-shuffle/perturbation과 전체 remove/shuffle을 함께 둔다.
- [ ] counterfactual 평가(correct / remove / hardshuffle / farshuffle)를 함께 보고한다. 틀린 입력을 줬을 때 떨어지는 것과 맞는 입력의 이득은 분리해서 해석한다.
- 근거: B 병렬 ON은 대표15 0.5520으로 점수가 올랐지만 shuffle_all 0.5522가 더 높아 증거 없음. V 재실험 all_remove 0.6712 > normal 0.6700. Q14 재실험은 counterfactual에서 hardshuffle 0.6760으로 크게 떨어져 읽기는 하지만 correct의 remove 대비 이득은 +0.0006뿐이었다. Q15는 fusion-remove +0.0020, fusion-shuffle +0.0021로 작은 증거가 있었다.

## 5. 관측/미관측 분리
- [ ] 관측 영역은 고정 복사해 생성기가 건드리지 않고, 미관측 hole+boundary만 생성한다.
- [ ] ego Model3는 따로 합성하고 생성·학습에서 제외한다.
- [ ] hole SSIM, boundary SSIM, edge, 차선 연속성을 전체 점수와 별도로 보고한다. 전체 SSIM은 구멍 효과를 희석한다.
- 근거: 단기 목표(2027-01-01) 관측 고정·미관측만 시맨틱/인스턴스/actor box로 생성. Q14/Q15에서 관측 geometry+feather가 점수를 지배해 조건 효과가 묻혔다.

## 6. 층 주입 ON/OFF, branch dropout, 주입 강도
- [ ] 생성 실험마다 층 주입 ON 팔과 OFF 팔을 같은 조건으로 모두 실험한다.
- [ ] branch/modality dropout을 적용하고 비율을 기록한다.
- [ ] 주입 RMS/hidden RMS 비율을 층별로 기록한다. 필요하면 cap을 두고 그 값을 기록한다.
- 근거: 층 주입 ON/OFF 차이는 O2 FLUX +0.0023, Q14 +0.0007, V 재실험 사실상 0으로 작았다. 차이를 주장하려면 같은 조건 비교가 필요하다.

## 7. 대조 손실 취급
- [ ] nocontrast 기준 팔을 분리해 둔다. 대조 손실 팔만으로 판정하지 않는다.
- [ ] 대조 가중을 올릴 때는 branch gradient를 함께 기록한다. InfoNCE가 전체 gradient를 지배하지 않는지 확인한다.
- 근거: Q14 재실험에서 fusion_nocontrast 0.6864가 fusion 0.6859보다 높았다. 대조 손실은 shuffle 민감도만 키우고 점수는 낮췄다. geometry 진단에서도 InfoNCE 전체 gradient 비율 29.7로 대조가 지배했다.

## 8. attention entropy 균일 점검
- [ ] attention entropy가 정규화 0.95를 넘으면 거의 균일하게 퍼진 것으로 보고, 국소 attention/온도 조정/FiLM 단순화 ablation 중 하나로 해소 팔을 둔다.
- 근거: Q14 재실험 entropy 0.96~0.99, V 재실험 0.967, T 병렬 0.9946으로 균일한 경우 조건 효과가 점수로 이어지지 않았다.

## 9. 시맨틱 구멍 안쪽 문제
- [ ] 관측 시맨틱은 생성해야 할 구멍 안쪽이 비어 있음을 전제로 설계한다.
- [ ] semantic_completed(지도/웨이포인트/차선 위상/깊이 평면으로 구멍 안쪽까지 전파)+불확실성 마스크를 원본 시맨틱과 비교한다.
- 근거: Q14/Q15 모두 시맨틱 이득이 작았고, 원인은 구멍 안쪽 정보 부재로 지목됐다.

## 10. 진단 3종 캐시 정렬 검증
- [ ] 시맨틱·인스턴스·actor box는 각각 전용 인코더/branch로 분리하고, 조건별 remove/far-shuffle/perturbation과 3종 동시 제거/섞기 대조를 둔다.
- [ ] 캐시가 없거나 프레임 정렬(ego pose/timestamp/spawn/날씨)이 검증되지 않으면 부분·대체 데이터로 실행하지 말고 막힘으로 기록한다.
- [ ] 다른 서버에서 수집해 복사할 때는 정렬 검증(ego 거리/yaw/누락)과 파일 수·크기·체크섬 검증을 통과한 뒤에만 READY 표식을 둔다.
- 근거: 서브2 Q14/V 재실험은 인스턴스·actor box 캐시가 없어 3종 판정을 하지 못했다. 서브1 기존 캐시는 서브2 런과 정렬이 확인되지 않아 정렬 수집 후 복사하기로 했다.
- 경계: 3종은 CARLA 진단 정보라 진단 arm 전용이며 본선 채택 근거가 아니다. 본선 RGB+깊이 판정은 분리 보고한다.

## 11. 해상도 축별 표기
- [ ] supervision/render/generation/semantic/instance/depth 해상도를 축별로 기록하고 native 1920 여부를 명시한다.
- [ ] 768 캐시를 렌더 1920으로 키운 것을 native 1920으로 쓰지 않는다. 1920이 불가능하면 OOM/시간/붕괴/센서 제한을 측정해 라벨 우회로 기록한다.
- [ ] 생성 해상도를 줄여야 하는 안은 메인에서 하지 않고 서브에 배정한다.
- 근거: Q14/Q15/V 재실험은 768×432 캐시, 인스턴스·시맨틱·깊이 센서는 960×540으로 native 1920이 아니었다.

## 12. 게이트와 나쁜 결과 보고
- [ ] 게이트: 대표15 ΔSSIM ≥ +0.01, edge retention ≥80%, 표시50 하락 없음, 사진 확인. 점수가 blur로 산 것이면 승리로 보지 않는다.
- [ ] 나쁜 결과는 왜 미달인지 근거와 함께, 무엇이 필요한지, 다음 후보를 기대 효과 순으로, 최종 의견(계속/보강/보류/종료)을 함께 보고한다.
- [ ] 대표15/표시50, 조건, 해상도, 대조군, 입력 사용 증거를 점수 옆에 기록한다.

## 13. 사진/동영상 육안 확인
- [ ] 결과 사진과 GT|결과 동영상을 육안으로 확인하고, 대조군과 육안 차이가 있는지 본다.
- [ ] 동영상은 H.264 1024×288 yuv420p 10fps faststart, 실제 움직임, 파일이 서로 다른지 검증한다.
- 근거: V 재실험 v_on/all_remove/all_shuffle이 육안으로 거의 동일해 수치 판정과 일치했다.

## 14. 중복 실행 방지와 프로세스 직접 확인
- [ ] 시작 전에 프로세스와 큐 기록으로 미실행 여부를 직접 확인한다. 큐에 넣었다/맡겼다는 사실만으로 실행 중이라고 말하지 않는다.
- [ ] 같은 항목이 두 번 시작되면 출력 디렉터리/로그 충돌을 막고, 먼저 시작된 본실험을 기준으로 기록한다.
- [ ] 서브 시작은 VRAM 30% 이상 사용 가능할 때, 다른 사용자 작업은 건드리지 않는다.
- 근거: V2 raw+geometry가 19초 간격으로 중복 시작돼 중복 프로세스를 종료하고 본실험만 유지한 사례가 있다.
