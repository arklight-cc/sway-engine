"""A two-person conversation as a fixed list of message batches for the engine replays (sway_engine replay, rt_replay.py, ts/bench/rt_replay.ts):
her clips when they are queued, the other voice in 20 ms pieces, VAD of both, tags. One batch per 20 ms; a replay handles a batch and then calls
advance(now), so every engine sees the same calls in the same order.
<dir>: raw/JPA/JPA.wav (the avatar's voice), raw/JPB/JPB.wav (the other person), same length and time base;
       segs.json = [{"spk": "A"|"B", "start": s, "end": s, "text": "[happy] ..."}, ...]   (text may be empty; tags: tags.py)
usage: python -I scripts/rt_events.py <dir> <out.jsonl> [--secs S]"""
import sys, os, json, base64, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.signal import resample_poly
import soundfile as sf, tags as TAG
b64 = lambda x: base64.b64encode(np.asarray(x, "<f4").tobytes()).decode()
def segs_of(d):
    b = open(f"{d}/segs.json", "rb").read()
    try: return json.loads(b.decode("utf-8"))
    except UnicodeDecodeError: return json.loads(b.decode("cp932"))
def wav(d, w):
    a, sr = sf.read(f"{d}/raw/JP{w}/JP{w}.wav", dtype="float32"); a = a.mean(1) if a.ndim > 1 else a; return (resample_poly(a, 16000, sr) if sr != 16000 else a).astype(np.float32)
def conversation(d):
    """-> her and the other's messages with their arrival times [(s, message)], the other voice at 16 kHz"""
    segs = segs_of(d); xa, xb = wav(d, "A"), wav(d, "B"); ev = []; prev_own = None; last = None
    for g in sorted(segs, key=lambda g: g["start"]):
        if g["spk"] == "A":
            arr = g["start"] if (last != "A" or prev_own is None) else prev_own["start"]; prev_own = g
            if not g.get("tag_only"):
                a_, b_ = int(g["start"] * 16000), int(g["end"] * 16000)
                ev.append((arr, {"type": "audio", "stream": "self", "t": a_ / 16000, "pcm": b64(xa[a_:b_])})); ev.append((arr, {"type": "vad", "stream": "self", "t": g["start"], "on": True})); ev.append((arr, {"type": "vad", "stream": "self", "t": g["end"], "on": False}))
            for tag, s_ in TAG.parse(g.get("text", ""))[0]: ev.append((arr, {"type": "tag", "t": g["start"], "end": g["end"], "tag": tag, "w": s_}))
        else: ev.append((g["start"], {"type": "vad", "stream": "other", "t": g["start"], "on": True})); ev.append((g["end"] + 0.3, {"type": "vad", "stream": "other", "t": g["end"], "on": False}))
        if not g.get("tag_only"): last = g["spk"]
    ev.sort(key=lambda e: e[0])
    return ev, xb
if __name__ == "__main__":
    d, out = sys.argv[1], sys.argv[2]; ev, xb = conversation(d); T = float(sys.argv[sys.argv.index("--secs") + 1]) if "--secs" in sys.argv else len(xb) / 16000
    ei = 0; k = 0; step = 0.02; n = 0
    with open(out, "w") as f:
        while k * step < T:
            now = (k + 1) * step; B = []
            while ei < len(ev) and ev[ei][0] <= now: B.append(ev[ei][1]); ei += 1
            B.append({"type": "audio", "stream": "other", "t": k * step, "pcm": b64(xb[int(k * step * 16000):int(now * 16000)])}); k += 1
            f.write(json.dumps(B, separators=(",", ":")) + "\n"); n += 1
    print(f"{n} batches, {T:.1f} s", file=sys.stderr)
