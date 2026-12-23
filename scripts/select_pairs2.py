"""usage: python -I scripts/select_pairs2.py <split> <n_pairs> <max_per_session> <out.txt> [<exclude.txt> <keep>]  (improvised, V00/V01, has movement).
For split=train, participants that appear in dev/test are excluded so evaluation sets are participant-disjoint.
exclude + keep: drop the pairs already listed in exclude.txt and write the first <keep> of the rest."""
import csv, sys, json, random, urllib.request, collections
from concurrent.futures import ThreadPoolExecutor
split, N, CAP, outp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
rows = [r for r in csv.DictReader(open("data/meta/filelist.csv")) if r["label"] == "improvised" and r["has_imitator_movement"] == "1" and r["file_id"].startswith(("V00", "V01"))]
pid = lambda f: f.rsplit("_P", 1)[1].rstrip("AB")
banned = {pid(r["file_id"]) for r in rows if r["split"] in ("dev", "test")} if split == "train" else set()
g = collections.defaultdict(list)
for r in rows:
    if r["split"] == split: g[r["file_id"].rsplit("_P", 1)[0]].append(r["file_id"])
pairs = [(k, v) for k, v in g.items() if len(v) == 2 and not (set(map(pid, v)) & banned)]; random.Random(0).shuffle(pairs)
BASE = f"https://dl.fbaipublicfiles.com/seamless_interaction/improvised/{split}"
def vad(fid):
    try:
        t = urllib.request.urlopen(f"{BASE}/metadata/vad/{fid}.jsonl", timeout=30).read().decode()
        return sum(j["end"] - j["start"] for j in map(json.loads, t.splitlines() if t.strip() else []))
    except Exception: return -1
cnt = collections.Counter(); sel = []; i = 0
with ThreadPoolExecutor(12) as ex:
    while len(sel) < N and i < len(pairs):
        chunk = pairs[i:i + 48]; i += 48
        for (k, v), a in zip(chunk, ex.map(lambda kv: min(vad(f) for f in kv[1]), chunk)):
            s = k.split("_")[1]
            if a >= 45 and cnt[s] < CAP and len(sel) < N: sel.append((k, v)); cnt[s] += 1
if len(sys.argv) > 6: ex_ = {l.split()[0] for l in open(sys.argv[5]) if l.strip()}; sel = [q for q in sel if q[0] not in ex_][:int(sys.argv[6])]
with open(outp, "w") as f:
    for k, v in sel: f.write(" ".join([k, *v]) + "\n")
print(f"{split}: candidates {len(pairs)} checked {min(i, len(pairs))} selected {len(sel)} sessions {len(cnt)} participants {len({pid(f) for k, v in sel for f in v})}", file=sys.stderr)
