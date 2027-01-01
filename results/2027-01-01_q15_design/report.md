# Q15 설계 그림 (2027-01-01)

그림: `q15_design_diagram.png`

Q15는 O2 Q5 잔차 UNet 위에서 카메라 시맨틱 진단 정보를 채널로 붙이지 않고 전용 인코더로 읽어 FiLM으로 UNet e1~e4 중간층을 조절하는 진단 실험이다. 이미지·기하 8채널과 시맨틱 8채널을 분리하고, 비교 팔은 channel/fusion/remove/shuffle/centered/fusion_off 6개 × 씨앗 0/1이다. fusion이 remove와 shuffle을 모두 이길 때만 입력 사용 증거로 인정한다. 시맨틱은 진단 arm 전용이며 본선 채택 근거가 아니다. 단계 a 실행 중, b/c/d는 캐시 없어 미실행이다.
