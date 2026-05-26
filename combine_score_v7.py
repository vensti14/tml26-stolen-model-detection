
#!/usr/bin/env python

# MODE:
#   "pure"   -> score = hard_resid only
#   "anchor" -> hard_resid dominant, with a tiny conf_err tie-breaker that can
#               only help models already near the cliff

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
NPZ = BASE / "logits_v4.npz"
SIG = BASE / "signals_v4.json"
OUT = BASE / "submission_7.csv"
MODE = "pure"     # "pure" or "anchor"


def softmax(z):
    z = z - z.max(-1, keepdims=True); e = np.exp(z); return e / e.sum(-1, keepdims=True)


def rank_pct(v):
    v = np.asarray(v, float); order = v.argsort()
    r = np.empty(len(v)); r[order] = np.arange(len(v))
    return r / (len(v) - 1)

def main():
    z = np.load(NPZ)
    SL = z["suspect_logits"].astype(np.float32)
    TL = z["target_logits"].astype(np.float32)
    y = z["clean_y"]; nc = int(z["n_clean"][0])
    ids = list(range(360))

    t_pred = TL.argmax(1); s_pred = SL.argmax(2)
    err = t_pred[:nc] != y

    # hard-subset population-centered logit fingerprint (errors + adversarials)
    hard_idx = np.concatenate([np.where(err)[0], np.arange(nc, SL.shape[1])])
    Sh = SL[:, hard_idx, :].reshape(360, -1)
    Th = TL[hard_idx, :].reshape(-1)
    pop = Sh.mean(0); R = Sh - pop; rt = Th - pop
    hard_resid = (R @ rt) / (np.linalg.norm(R, axis=1) * np.linalg.norm(rt) + 1e-12)

    # dense view of the cliff so we can confirm the stolen count
    s = np.sort(hard_resid)[::-1]
    print("[*] hard_resid around the cliff (rank: value):")
    for r in range(78, 108):
        print(f"    r{r:3d}={s[r]:+.3f}", end="\n" if r % 6 == 5 else "")
    print()
    # estimate cliff = largest gap between consecutive sorted values in r60..r140
    window = range(60, 140)
    gaps = [(s[r] - s[r + 1], r) for r in window]
    biggest = max(gaps)
    print(f"[*] biggest drop in r60..r140 is {biggest[0]:.3f} between r{biggest[1]} and r{biggest[1]+1}"
          f"  -> ~{biggest[1]+1} stolen models")
    
    if MODE == "pure":
        score = rank_pct(hard_resid)
    else:  # anchor: hard_resid dominates; conf_err only nudges within ties
        t_soft = softmax(TL[:nc]); t_conf = t_soft[np.arange(nc), t_pred[:nc]]
        match = (s_pred[:, :nc] == t_pred[:nc][None, :])
        w_err = t_conf * err
        conf_err = (match * w_err[None, :]).sum(1) / max(w_err.sum(), 1e-9)
        score = 0.90 * rank_pct(hard_resid) + 0.10 * rank_pct(conf_err)

    df = pd.DataFrame({"id": ids, "score": score})
    assert df["id"].nunique() == 360 and np.isfinite(df["score"]).all()
    df.to_csv(OUT, index=False)
    print(f"[*] MODE={MODE}  wrote {OUT}")
    print("[*] top 30 ids:", df.sort_values("score", ascending=False).head(30)["id"].tolist())


if __name__ == "__main__":
    main()
