#!/bin/bash
# (깊이센서) 메인 큐 오케스트레이터 2026-12-27 Lee 지시 순서:
# B 색 평가(완료) -> 유니온 평가(실행 중) -> 깊이 윤곽 -> 의미 윤곽 -> C 핀홀.
# C 핀홀 파이프라인은 SIGSTOP으로 멈춰 둔 상태이며, 의미 윤곽이 끝나면
# 여기서 SIGCONT로 재개한다. 사용: main-queue-20261227.sh <cpin_bash_pid> <cpin_child_pid>
set -u
cd ~/carla-work
CPIN_BASH=${1:-}
CPIN_CHILD=${2:-}
echo "=== MAIN QUEUE $(date '+%F %T %Z') pid=$$ cpin_bash=$CPIN_BASH cpin_child=$CPIN_CHILD ==="
echo "order: [done] B color eval -> union eval (running) -> B depth outline -> B semantic outline -> C pinhole (SIGCONT)"

# 1) 유니온 평가 종료 대기 (최대 3시간)
WAITED=0
while [ $WAITED -lt 10800 ]; do
  if ! pgrep -f 'b-pin-union-eval2.sh|b_pin_components.py eval --kind union' > /dev/null; then break; fi
  echo "wait union $(date '+%T')"
  sleep 60; WAITED=$((WAITED+60))
done
echo "=== UNION DONE/ABSENT $(date '+%F %T %Z') waited=${WAITED}s ==="
tail -n 5 ~/carla-work/b-pin-union-eval4.log 2>/dev/null

# 2) 깊이 윤곽
echo "=== STAGE B DEPTH OUTLINE $(date '+%F %T %Z') ==="
bash ~/carla-work/b-outline-pipeline.sh depth >> ~/carla-work/b-depth-outline-pipeline.log 2>&1
echo "depth outline exit=$? $(date '+%T')"
tail -n 5 ~/carla-work/b-depth-outline-pipeline.log

# 3) 의미 윤곽
echo "=== STAGE B SEMANTIC OUTLINE $(date '+%F %T %Z') ==="
bash ~/carla-work/b-outline-pipeline.sh semantic >> ~/carla-work/b-semantic-outline-pipeline.log 2>&1
echo "semantic outline exit=$? $(date '+%T')"
tail -n 5 ~/carla-work/b-semantic-outline-pipeline.log

# 4) C 핀홀 재개
echo "=== STAGE C PINHOLE RESUME $(date '+%F %T %Z') ==="
for pid in $CPIN_CHILD $CPIN_BASH; do
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill -CONT "$pid" && echo "SIGCONT $pid ok"
  else
    echo "pid $pid not alive, skip"
  fi
done
ps -eo pid,ppid,etime,stat,cmd | grep -E 'c_pin|pin_c|c_antimem' | grep -v grep
echo "=== MAIN QUEUE ORCHESTRATOR DONE $(date '+%F %T %Z') (C pinhole continues on its own) ==="
