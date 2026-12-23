"""otoSpeech streams for the emotion classifier ("neutral" = everyday talk), speakers disjoint between train and val.
data/oto_split.json = {"test": [speaker ids], "val": [speaker ids]}; every other speaker is train. Test streams are not written. When the two
speakers of a call belong to different splits, only the held-out side is kept, so no held-out voice is in train.
-> data/ds_oto/<train|val>/oto_<id>.s<1|2>.npz : a_own [n,1024] Omnilingual L12, h_own [n,46] prosody, speaker
usage: python -I scripts/build_ds_oto.py <oto_root>"""
import glob, os, sys, json, collections, numpy as np
FO, FH, OUT = "data/feats_new/omni12", "data/feats_new/hand", "data/ds_oto"; sp = json.load(open("data/oto_split.json")); n_ = collections.Counter()
lab = lambda s: "test" if s in sp["test"] else "val" if s in sp["val"] else "train"
for d in sorted(glob.glob(f"{sys.argv[1]}/sess/*/")):
    sid = os.path.basename(d.rstrip("/\\")); who = [s["speaker_id"] for s in json.load(open(f"{d}{sid}.json", encoding="utf-8"))["speakers"]]
    for i in (0, 1):
        a, b = lab(who[i]), lab(who[1 - i]); name = f"oto_{sid}.s{i + 1}"
        if a == "test" or not (a == b or (a == "val" and b == "train")) or not os.path.exists(f"{FO}/{name}.npy"): continue
        ao, ho = np.load(f"{FO}/{name}.npy"), np.load(f"{FH}/{name}.npy"); n = min(len(ao), len(ho)); assert np.isfinite(ho[:n]).all()
        os.makedirs(f"{OUT}/{a}", exist_ok=True); np.savez(f"{OUT}/{a}/{name}.npz", a_own=ao[:n], h_own=ho[:n].astype(np.float32), speaker=who[i]); n_[a] += 1
print(dict(n_))
