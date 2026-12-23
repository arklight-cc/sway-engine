import collections, numpy as np
def eff(per_person):    # per_person: {person: {emo: [clip mean vectors], 'nf': [frames of ALL clips]}} -> median over persons of (emo - neutral) / person's overall frame sd
    out = collections.defaultdict(list)
    for p, d in per_person.items():
        if len(d.get("neutral", [])) < 2: continue
        nf = np.concatenate(d["nf"]); mu = np.mean(d["neutral"], 0); sd = nf.std(0) + 1e-3
        for e, v in d.items():
            if e in ("neutral", "nf"): continue
            r = (np.mean(v, 0) - mu) / sd
            if np.isfinite(r).all(): out[e].append(r)
    return {e: (np.median(v, 0), np.mean(np.array(v) > 0, 0), len(v)) for e, v in out.items()}
