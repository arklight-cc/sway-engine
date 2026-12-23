#!/bin/bash
# BEAT (haiyangliu0/BEAT, Apache-2.0): wav + json (ARKit 52) + csv (emotion) + bvh, resumable; retries after network drops
export HF_HUB_DOWNLOAD_TIMEOUT=30 HF_HUB_ETAG_TIMEOUT=30
for i in $(seq 1 30); do
  timeout 1800 python -I -c "
from huggingface_hub import snapshot_download
snapshot_download('haiyangliu0/BEAT',repo_type='dataset',local_dir='data/dl_beat',allow_patterns=['*.wav','*.json','*.csv','*.bvh','README.md'],max_workers=8)
print('SNAPSHOT_DONE')" > data/dl_beat_try$i.log 2>&1
  grep -q SNAPSHOT_DONE data/dl_beat_try$i.log && { echo "done after try $i"; break; }
  echo "try $i failed/timed out"; sleep 10
done
for e in wav json csv bvh; do echo "$e $(find data/dl_beat -name "*.$e" | wc -l)"; done; du -sh data/dl_beat
