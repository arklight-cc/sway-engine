"""Drive the resident engine like an application would, with a two-person conversation (<dir>: see rt_events.py). Her clips are sent when "queued"
(first clip of a turn at its start, later clips at the start of the previous clip), the other voice in 20 ms pieces, VAD for both (the other's
stop 0.3 s late), tags. --realtime paces the other voice at 1x (to measure lateness); otherwise as fast as possible.
usage: python -I scripts/rt_client_test.py <dir> <out.jsonl> [--realtime] [--secs S] [engine args, e.g. --engine-dir <weights>]
env RT_SERVER_CMD: the engine command (default "rust/sway_engine/target/release/sway_engine.exe serve")."""
import sys, os, json, base64, time, subprocess, threading, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rt_events import conversation, b64
d, out = sys.argv[1], sys.argv[2]; rest = sys.argv[3:]; RT = "--realtime" in rest; rest = [a for a in rest if a != "--realtime"]; secs = None
if "--secs" in rest: i = rest.index("--secs"); secs = float(rest[i + 1]); del rest[i:i + 2]
ev, xb = conversation(d); T = secs or len(xb) / 16000
SRV = os.environ.get("RT_SERVER_CMD", "rust/sway_engine/target/release/sway_engine.exe serve")
p = subprocess.Popen(SRV.split() + rest, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1)
frames = []; lat = []; sent_at = {}; ready = threading.Event()
def reader():
    for line in p.stdout:
        o = json.loads(line)
        if o["type"] == "frame": frames.append(o); lat.append((o["t"], time.time()))
        elif o["type"] == "ready": print("server ready", file=sys.stderr); ready.set()
        else: print(o, file=sys.stderr)
th = threading.Thread(target=reader, daemon=True); th.start()
ready.wait(300)      # models load first (~15 s); the call clock starts after "ready"
t0 = time.time(); ei = 0; k = 0; step = 0.02
while k * step < T:
    now = (k + 1) * step
    while ei < len(ev) and ev[ei][0] <= now: p.stdin.write(json.dumps(ev[ei][1]) + "\n"); ei += 1
    p.stdin.write(json.dumps({"type": "audio", "stream": "other", "t": k * step, "pcm": b64(xb[int(k * step * 16000):int(now * 16000)])}) + "\n"); sent_at[round(now, 3)] = time.time(); k += 1
    if RT:
        dt = t0 + now - time.time()
        if dt > 0: time.sleep(dt)
p.stdin.write('{"type":"stop"}\n'); p.stdin.flush(); p.wait(); th.join(2); el = time.time() - t0
with open(out, "w") as f:
    for o in frames: f.write(json.dumps({"t": o["t"], "pose": o["pose"]}, separators=(",", ":")) + "\n")
# frame lateness in real-time mode: wall time a frame arrived minus wall time its audio time was reached (negative = early)
late = np.array([w - (t0 + t) for t, w in lat]) if RT else None
if RT:
    tt = np.array([t for t, _ in lat]); bad = tt[late > 0.1]; print("late > 0.1 s at t =", np.round(np.unique(np.floor(bad * 2) / 2), 1).tolist(), file=sys.stderr)
    own = sorted({round(e[0], 2) for e in ev if e[1]["type"] == "audio"}); print("own clip arrivals:", own, file=sys.stderr)
print("frames %d for %.1fs of audio in %.1fs wall (%s)%s" % (len(frames), T, el, "real-time pacing" if RT else "as fast as possible", "" if late is None else "; frame arrival vs its own time: median %+.3fs, p95 %+.3fs, max %+.3fs, late frames %.2f%% (after the first 2 s: %.2f%%)" % (np.median(late), np.percentile(late, 95), late.max(), 100 * (late > 0).mean(), 100 * (late[tt >= 2] > 0).mean())))
