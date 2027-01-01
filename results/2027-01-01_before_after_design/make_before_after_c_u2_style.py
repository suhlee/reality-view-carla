from PIL import Image, ImageDraw, ImageFont
import os
OUT=os.path.dirname(os.path.abspath(__file__))
B="/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"
R="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
def F(p,s): return ImageFont.truetype(p,s)
W,H=1920,1180
def box(d,xy,fill,title,lines,tc="#1a2433"):
    x0,y0,x1,y1=xy
    d.rounded_rectangle(xy,18,fill=fill,outline="#334155",width=2)
    cx=(x0+x1)//2; y=y0+22
    d.text((cx,y),title,font=F(B,30),fill=tc,anchor="ma"); y+=52
    for l in lines:
        d.text((cx,y),l,font=F(R,23),fill="#334155",anchor="ma"); y+=34
def arrow(d,p,q,color="#334155",w=3):
    d.line([p,q],fill=color,width=w)
    import math
    a=math.atan2(q[1]-p[1],q[0]-p[0])
    for da in (2.7,-2.7):
        d.line([q,(q[0]+16*math.cos(a+da),q[1]+16*math.sin(a+da))],fill=color,width=w)
def canvas(title,sub):
    im=Image.new("RGB",(W,H),"#f7f9fc"); d=ImageDraw.Draw(im)
    d.text((W//2,38),title,font=F(B,46),fill="#16233a",anchor="ma")
    d.text((W//2,100),sub,font=F(R,25),fill="#52637a",anchor="ma")
    return im,d
def footer(d,lines,color="#b91c1c"):
    d.rounded_rectangle((40,1000,1880,1140),18,fill="#eef2f7",outline="#334155",width=2)
    y=1022
    for i,l in enumerate(lines):
        d.text((W//2,y),l,font=F(B if i==0 else R,24),fill=color if i==0 else "#334155",anchor="ma"); y+=38

# BEFORE - C style light boxes, U2 left branches -> center -> right flow
im,d=canvas("이전 설계 — shortcut 바탕 · 순차 추가 · 전체 재생성","C 설계 그림식 밝은 박스 플로우 + U2식 branch→분리→생성→합성 구조")
box(d,(50,170,430,350),"#dbeafe","입력 (본선)",["어안 RGB 4대 + 깊이 센서","이전 생성 화면","조건 정보 여러 종류"])
box(d,(50,390,430,570),"#fef9c3","위치 정보 (약함)",["patch xy·camera ray 없음","pose·시간 embedding 약함","토큰 구분 붕괴 cosine≈0.999"])
box(d,(50,610,430,790),"#fee2e2","진단 정보", ["semantic·map·waypoint","instance·actor box","채널 concat으로 섞어 투입"])
box(d,(520,250,940,470),"#ffedd5","기하/이전 화면 shortcut ★",["바탕 화면만으로 점수 유지","조건을 안 읽어도 SSIM 유지","remove/shuffle ≈ fusion"])
box(d,(520,540,940,760),"#e0e7ff","순차 추가 어댑터",["조건 하나씩 순차 추가","채널 concat · 위치 약한 토큰","attention 거의 균일"])
box(d,(1030,250,1450,470),"#fecdd3","생성기 (전체 재생성)",["관측 영역까지 다시 그림","구멍·경계 구분 없음","ego까지 생성 대상"])
box(d,(1030,540,1450,760),"#e2e8f0","합성 없음",["고정 복사 없음","ego 따로 합성 없음","최종 화면 = 생성 결과 그대로"])
box(d,(1540,390,1870,610),"#f1f5f9","결과",["입력 사용 증거 없음","fusion ≈ remove ≈ shuffle","게이트 미달 반복"])
arrow(d,(430,260),(520,340)); arrow(d,(430,480),(520,620)); arrow(d,(430,700),(520,680))
arrow(d,(940,360),(1030,360),"#ea580c",6); arrow(d,(940,650),(1030,650))
arrow(d,(1450,500),(1540,500))
footer(d,["판정: fusion이 remove와 far-shuffle을 모두 이길 때만 입력 사용 증거 — 이전 설계는 증거 없음.",
"핵심 실패: shortcut 우회로 때문에 조건 branch를 거치지 않아도 점수가 유지되는 구조."])
im.save(f"{OUT}/before_c_u2_style.png")

# AFTER
im,d=canvas("보강된 설계 — 병렬 전용 인코더 · 미관측 분리 · 정보 많이 입력","C 설계 그림식 밝은 박스 플로우 + U2식 branch→마스크 분리→조건 분리 주입→합성 구조")
box(d,(50,170,430,330),"#dbeafe","입력 (본선)",["어안 RGB 4대 + 깊이 센서","이전 생성 구간8"])
box(d,(50,360,430,540),"#dcfce7","raw 어안 branch ★",["전용 인코더 DINOv2+CNN","patch xy · camera ray","카메라 자세 · modality"])
box(d,(50,560,430,740),"#fee2e2","시맨틱 진단 branch",["어디에 무엇이 있나","차선·도로·차·보행자","★ 진단 arm 전용"])
box(d,(50,755,430,945),"#fef9c3","geometry · pose · 시간",["출력 정렬 투영+마스크","pose 전역 token 별도","Δt · ego-motion"])
box(d,(520,220,940,440),"#dbeafe","마스크로 분리 ★",["관측 영역: 고정 복사","미관측 구멍+경계 띠만","생성 대상으로 표시"])
box(d,(520,500,940,760),"#ede9fe","조건 분리 주입 ★",["raw → local / register","geometry → dense residual","시맨틱 → 전용 인코더 dense","pose/시간 → 전역 token"])
box(d,(1030,220,1450,440),"#ffedd5","생성기 (층 주입 ON/OFF)",["구멍 + 경계 띠만 생성","이전 구간8 warp+노이즈","= 생성기 시작점만 (마스크 안)"])
box(d,(1030,500,1450,700),"#dcfce7","합성",["고정 관측 + 생성 구멍","ego Model3 따로 합성"])
box(d,(1540,360,1870,580),"#e0e7ff","최종 화면",["뒤 8m · 높이 5m","대표15 / 표시50","구멍·경계 지표 분리"])
arrow(d,(430,250),(520,320)); arrow(d,(430,450),(520,580))
arrow(d,(430,650),(520,640),"#f87171"); arrow(d,(430,845),(520,700))
arrow(d,(940,330),(1030,330),"#d97706",5); arrow(d,(940,630),(1030,430),"#d97706",5)
arrow(d,(1240,440),(1240,500)); arrow(d,(1450,600),(1540,500),"#d97706",5)
footer(d,["대조: branch별 remove·far-shuffle · prev 대조 · 관측 고정 ON/OFF · 층 주입 ON/OFF",
"판정: fusion > remove 이고 fusion > far-shuffle일 때만 입력 사용 증거 · 게이트 ΔSSIM ≥ +0.01, 엣지 유지 80%, 표시50 하락 없음",
"주의: 시맨틱은 진단 arm 전용 — 본선 채택 근거 아님. 이전 구간은 adapter가 아니라 생성기 시작점, 관측 영역은 덮어쓰지 않음"],color="#16233a")
im.save(f"{OUT}/after_c_u2_style.png")
print("done")
