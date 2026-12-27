# B안 종료 판정 PPT/PDF (2026-12-27)

Lee 결정: 메인은 계속 진행하고, 서브2 B 보강 결과로 B안은 종료한다.
메인 잔여 B 깊이윤곽→B 의미윤곽은 중단하지 않고 끝까지 진행하며,
그 뒤 C 핀홀 큐도 유지한다. 메인 B 결과가 나오면 종료 판정에
보충 기록하되 B안은 다시 열지 않는다.

NuRec/VGGT 종합 보고와 같은 다크 스타일, 서버명 언급 없이 12장으로 제작.
메인 서버 Desktop/nurec·vggt와 같은 위치에 Desktop/b 폴더를 만들어
아래 파일들을 넣고 md5 일치를 확인했다.

- b-summary.pptx (12장, 사진·차트·영상 2개 삽입)
- b-summary.pdf (12페이지)
- compare_b_boost.jpg / compare_seeds.jpg / compare_conditions.jpg
- gt_vs_b_boost_{base,color,depth,semantic,expand}_disp50.mp4
  (GT|결과 2분할, H.264/yuv420p/faststart)

핵심 내용: 보강 4종 중 색 윤곽이 씨앗 0에서 0.4532로 최고였으나
씨앗 1·2 재학습에서 0.4285/0.4304, 평균 0.4374로 게이트선
0.4383 아래. 깊이 0.4478, 의미 0.4448, 데이터 확장 0.4409,
기준 재학습 0.4417. 조건 기여 +0.006~+0.015로 작고, 기하 본체
0.6240과의 격차 −0.17은 보강 폭으로 좁힐 수 없어 B안 추가
보강을 종료한다. 채택 팔 없음.

수치 출처: 2026-12-27_sub2_b_boost/report.md,
2026-12-27_sub2_b_sdxl_tune/report.md,
2026-12-27_b_pinhole/report.md (깊이 Space B안 종료 로그).
