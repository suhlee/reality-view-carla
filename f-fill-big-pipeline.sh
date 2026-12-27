#!/bin/bash
set -u
cd ~/carla-work
mkdir -p /mnt/hdd/suhlee/f-fill-big/logs
echo "=== F-BIG PIPELINE START $(date '+%F %T %Z') ==="
bash f-fill-big-collect.sh
echo "collect exit=$?"
~/carla-work/instant-nurec/.venv/bin/python f_sub2_fill_bigdata.py gen
echo "gen exit=$?"
~/carla-work/instant-nurec/.venv/bin/python f_sub2_fill_bigdata.py train --steps 6000
echo "train exit=$?"
echo "=== F-BIG PIPELINE DONE $(date '+%F %T %Z') ==="
