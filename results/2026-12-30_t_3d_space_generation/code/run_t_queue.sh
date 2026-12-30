#!/bin/bash
# 서브1 T안 선행 큐. Lee 지시 2026-12-30 02:47 KST: G2 FLUX보다 T안 먼저.
# G2는 SIGSTOP 상태로 유지하며 이 스크립트는 G2를 자동 재개하지 않는다.
set -u
ROOT=/mnt/data/suhlee/t-3d-space-20261230
mkdir -p "$ROOT/logs" "$ROOT/code"
exec >> "$ROOT/logs/t_queue.log" 2>&1
echo "T queue start $(date '+%F %T %Z') pid=$$"
echo "priority: T before G2; G2 queue=4034044 python=4034052 held by SIGSTOP"
nice -n 10 /home/suhlee/carla-work/venv-sub/bin/python -u "$ROOT/code/t_stage0_audit.py"
rc=$?
echo "T stage0 exit=$rc $(date '+%F %T %Z')"
printf 'stage0_rc=%s\nfinished=%s\nnext=T stage1 oracle/classical baseline; G2 remains held until Lee/parent resumes it\n' "$rc" "$(date '+%F %T %Z')" > "$ROOT/QUEUE_STATUS.txt"
exit "$rc"
