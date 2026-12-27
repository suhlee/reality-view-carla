#!/bin/bash
set -u
cd ~/carla-work
mkdir -p /mnt/hdd/suhlee/f-fill-hires/logs
echo "=== F-HIRES PIPELINE START $(date '+%F %T %Z') ==="
bash f-fill-hires-collect.sh
echo "collect exit=$?"
~/carla-work/instant-nurec/.venv/bin/python f_sub2_fill_hires.py gen
echo "gen exit=$?"
~/carla-work/instant-nurec/.venv/bin/python f_sub2_fill_hires.py train --steps 6000
echo "train exit=$?"
echo "=== F-HIRES PIPELINE DONE $(date '+%F %T %Z') ==="
