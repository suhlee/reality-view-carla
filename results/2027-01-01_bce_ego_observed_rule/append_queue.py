import json, subprocess, pathlib
text = """
## B·C·E 공통 규칙 재확인 (Lee 지시 2027-01-01 11:15 KST)
- B, C, E 관련 실험(B/C/E, B2/C2/E3, B 병렬·redo, C/E three-axis, E2 등)은 ego 차를 따로 렌더링해 합성하고, 생성기는 주변만 만든다. ego 영역은 생성·학습 대상에서 제외한다.
- 관측 영역(카메라+깊이로 실제로 본 영역)은 고정 합성한다. 생성기는 관측 영역을 다시 만들지 않고, 미관측 구멍+경계 띠만 채운다. 관측 고정 ON/OFF 대조와 구멍·경계 지표 분리 보고를 유지한다.
- 근거: 마지막 C 위치손실 재실험(대표15 0.5489)이 좋아진 사유로 ego 따로 합성과 관측 영역 고정 합성이 지목됨. 단, 입력 사용 증거는 fusion > remove 이고 fusion > far-shuffle일 때만 인정한다.
"""
path='/mnt/data/main-queue-20261230/queue_20261231_ce_contrastive.md'
marker='B·C·E 공통 규칙 재확인 (Lee 지시 2027-01-01 11:15 KST)'
cmd=f"""if grep -q "{marker}" "{path}" 2>/dev/null; then echo "ALREADY {path}"; else cat >> "{path}" <<'QUEUE_EOF_BCE_20270101'
{text}
QUEUE_EOF_BCE_20270101
echo "APPENDED {path}"; fi; grep -n "B·C·E 공통 규칙" "{path}" | tail -n 5; tail -n 8 "{path}" """
args={"deviceId":"3d5280c4-1d28-4832-b826-fbf8738a180b","command":cmd,"timeout_ms":60000}
p=pathlib.Path('/tmp/dc-queue-append-bce.json'); p.write_text(json.dumps(args,ensure_ascii=False))
out=subprocess.run(['python3',str(pathlib.Path.home()/'workspace/custom-connectors/custom.desktop-commander-remote/bin/client.py'),'call-tool','--name','start_process','--arguments-file',str(p)],capture_output=True,text=True,timeout=120)
print(out.stdout); print(out.stderr)
