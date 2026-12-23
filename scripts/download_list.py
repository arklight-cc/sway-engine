"""usage: python download_list.py <selected.txt> <outdir> [split=dev] : downloads audio+movement+vad+transcript for every file id, skipping existing."""
import os, sys, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
SPLIT = sys.argv[3] if len(sys.argv) > 3 else "dev"
BASE = f"https://dl.fbaipublicfiles.com/seamless_interaction/improvised/{SPLIT}"
MOV = ["alignment_head_rotation","alignment_translation","head_encodings","gaze_encodings","expression","FAUValue","emotion_valence","emotion_arousal","is_valid"]
out = sys.argv[2]; ids = [f for l in open(sys.argv[1]) for f in l.split()[1:]]
def job(fid):
    d = os.path.join(out, fid)
    if os.path.exists(f"{d}/.done"): return fid, "skip"
    t = [(f"{BASE}/audio/{fid}.wav", f"{d}/{fid}.wav")] + [(f"{BASE}/movement/{f}/{fid}.npy", f"{d}/movement/{f}.npy") for f in MOV] + [(f"{BASE}/metadata/{m}/{fid}.jsonl", f"{d}/{m}.jsonl") for m in ("transcript", "vad")]
    for u, p in t:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        for a in range(3):
            try: urllib.request.urlretrieve(u, p + ".part"); os.replace(p + ".part", p); break
            except Exception as e:
                if a == 2: print("FAIL", u, e, flush=True); return fid, "fail"
    open(f"{d}/.done", "w").close(); return fid, "ok"
with ThreadPoolExecutor(6) as ex:
    for i, (fid, st) in enumerate(ex.map(job, ids)): print(i + 1, len(ids), fid, st, flush=True)
