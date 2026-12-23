"""Drop-in GPU replacement for librosa.sequence._viterbi (the bottleneck of librosa.pyin, ~90% of its time).
Same algorithm and dtype (float64), same tie-breaking (first index of the maximum). Call patch() before librosa.pyin."""
import numpy as np, torch


def _viterbi_torch(log_prob, log_trans, log_p_init):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lp = torch.from_numpy(np.ascontiguousarray(log_prob)).to(dev, torch.float64)  # [T, S]
    lt = torch.from_numpy(np.ascontiguousarray(log_trans)).to(dev, torch.float64)  # [S_prev, S_next]
    T, S = lp.shape; ptr = torch.empty((T, S), dtype=torch.int64, device=dev)
    v = lp[0] + torch.from_numpy(log_p_init).to(dev, torch.float64)
    for t in range(1, T):
        m, a = torch.max(v[:, None] + lt, dim=0)  # max over previous state k for each next state j
        ptr[t] = a; v = lp[t] + m
    ptr = ptr.cpu().numpy(); vlast = v.cpu().numpy()
    state = np.zeros(T, dtype=np.uint16); state[-1] = np.argmax(vlast)
    for t in range(T - 2, -1, -1): state[t] = ptr[t + 1, state[t + 1]]
    return state, vlast[state[-1]:state[-1] + 1]


def patch():
    import librosa.sequence as s
    s._viterbi = _viterbi_torch
