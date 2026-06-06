"""v14: structured EB-Rasch effects + item-easiness text model, blend weights
re-tuned on a FAITHFUL item-cold-start cross-validation objective (not the old
in-sample harness, which inverted v7 vs v1). Adds a subject×condition term, a
global temperature, and an optional prior clip — all selected by held-out
cold-start mean-loglik. Pure stdlib (hashlib/math/json/re); v1/v7 runtime
profile (no numpy/torch/network).

  z = Lg + ws·(Lsubj-Lg) + wi·(ease-Lg) + wb·(Lbench-Lg)
        + wbc·(Lbench,cond-Lbench) + wsb·subj×bench + wsc·subj×cond
  z /= temp;  p = sigmoid(z);  [prior clip];  shrink-to-0.5;  eps-clip
Online K-label channel (smoothed-target, capped, per-benchmark) inherited from v7.
"""
import math
import featurelib as F

P = F.load_params()
Lg = float(P["logit_global"])
SUBJ = P["subject_logit"]
BENCH = P["benchmark_logit"]
BCOND = P.get("benchmark_cond_logit", {})
SBINT = P.get("subject_benchmark_inter", {})
SCINT = P.get("subject_cond_inter", {})
IE = P.get("item_ease", {"dim": 1, "w": [0.0]})
IDIM = int(IE["dim"])
IW = IE["w"]
BL = P.get("blend", {"ws": 1.0, "wi": 0.7, "wb": 0.6, "wbc": 1.0, "wsb": 0.7, "wsc": 0.0})
C = P.get("calib", {"temp": 1.0, "eps": 0.02, "shrink_half": 0.05,
                    "prior_lo": 0.0, "prior_hi": 1.0,
                    "smooth": 0.22, "g_cap": 0.8, "g_n": 16.0, "b_cap": 0.5, "b_n": 8.0})
TEMP = float(C.get("temp", 1.0)) or 1.0
EPS = float(C.get("eps", 0.02))
SH = float(C.get("shrink_half", 0.05))
PLO = float(C.get("prior_lo", 0.0))
PHI = float(C.get("prior_hi", 1.0))
WS, WI, WB = BL["ws"], BL["wi"], BL["wb"]
WBC, WSB, WSC = BL.get("wbc", 1.0), BL.get("wsb", 0.7), BL.get("wsc", 0.0)
_ROUND = {}


def _ease(benchmark, item):
    return sum(IW[i] * v for i, v in F.item_feats(benchmark, item, IDIM).items())


def _base_logit(inp):
    sid = F.match_subject(P, inp.get("subject_content", ""))
    bid = F.match_benchmark(P, inp.get("benchmark", ""))
    cond = F.norm_cond(inp.get("condition", ""))
    Ls = SUBJ.get(sid, Lg) if sid else Lg
    Lb = BENCH.get(bid, Lg) if bid else Lg
    ease = _ease(inp.get("benchmark", ""), inp.get("item_content", ""))
    z = Lg + WS * (Ls - Lg) + WI * (ease - Lg) + WB * (Lb - Lg)
    if bid:
        condkey = bid + "||" + cond
        lbc = BCOND.get(condkey)
        if lbc is not None:
            z += WBC * (lbc - Lb)
        if sid:
            sb = SBINT.get(sid + "||" + bid)
            if sb is not None:
                z += WSB * sb
            if WSC:
                sc = SCINT.get(sid + "||" + condkey)
                if sc is not None:
                    z += WSC * sc
    return z


def _calib(labeled):
    k = id(labeled)
    if k in _ROUND:
        return _ROUND[k]
    sm = C.get("smooth", 0.22)
    res, byb = [], {}
    for ex in labeled:
        try:
            y = 1.0 if int(ex.get("label", 0)) == 1 else 0.0
        except (TypeError, ValueError):
            continue
        p = F.sigmoid(_base_logit(ex) / TEMP)
        tgt = (y + sm) / (1.0 + 2.0 * sm)
        pc = min(.995, max(.005, p))
        r = math.log(tgt / (1.0 - tgt)) - math.log(pc / (1.0 - pc))
        res.append(r)
        byb.setdefault(F.norm_bench(ex.get("benchmark", "")), []).append(r)
    if not res:
        out = (0.0, {})
    else:
        m = sum(res) / len(res)
        g = max(-C.get("g_cap", 0.8), min(C.get("g_cap", 0.8),
                m * min(1.0, len(res) / C.get("g_n", 16.0))))
        bs = {}
        for b, v in byb.items():
            if len(v) >= 2:
                lo = sum(v) / len(v)
                bs[b] = max(-C.get("b_cap", 0.5), min(C.get("b_cap", 0.5),
                            lo * min(1.0, len(v) / C.get("b_n", 8.0))))
        out = (g, bs)
    _ROUND.clear()
    _ROUND[k] = out
    return out


def predict(input, labeled=None):
    try:
        z = _base_logit(input)
        if labeled:
            g, bs = _calib(labeled)
            z += (g + bs.get(F.norm_bench(input.get("benchmark", "")), 0.0)) * TEMP
        p = F.sigmoid(z / TEMP)
        if PLO > 0.0 or PHI < 1.0:
            p = min(PHI, max(PLO, p))
        p = (1.0 - SH) * p + SH * 0.5
        if not math.isfinite(p):
            p = 0.5
        return float(min(1.0 - EPS, max(EPS, p)))
    except Exception:
        return 0.5
