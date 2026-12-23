"""Validation pairs (dev split): the pairs with the most speech, from many sessions. usage: python -I scripts/select_pairs.py <n_pairs> <max_per_session> > data/selected.txt"""
import csv, sys, json, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
BASE = "https://dl.fbaipublicfiles.com/seamless_interaction/improvised/dev"
N, CAP = int(sys.argv[1]), int(sys.argv[2])
g = collections.defaultdict(list)
for r in csv.DictReader(open("data/meta/filelist.csv")):
    if r["label"] == "improvised" and r["split"] == "dev" and r["has_imitator_movement"] == "1" and r["file_id"].startswith(("V00", "V01")):
        g[r["file_id"].rsplit("_P", 1)[0]].append(r["file_id"])
pairs = {k: v for k, v in g.items() if len(v) == 2}
def vad(fid):
    try:
        t = urllib.request.urlopen(f"{BASE}/metadata/vad/{fid}.jsonl", timeout=30).read().decode()
        return sum(j["end"] - j["start"] for j in map(json.loads, t.splitlines() if t.strip() else []))
    except Exception: return -1
with ThreadPoolExecutor(12) as ex: sp = dict(zip([f for v in pairs.values() for f in v], ex.map(vad, [f for v in pairs.values() for f in v])))
good = [(k, v) for k, v in pairs.items() if min(sp[f] for f in v) >= 45]
good.sort(key=lambda kv: -min(sp[f] for f in kv[1])); cnt = collections.Counter(); sel = []
for k, v in good:
    s = k.split("_")[1]
    if cnt[s] < CAP: sel.append((k, v)); cnt[s] += 1
    if len(sel) == N: break
print(f"# pairs {len(pairs)} good {len(good)} selected {len(sel)} sessions {len(cnt)}", file=sys.stderr)
for k, v in sel: print(k, *v)
