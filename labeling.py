"""Acquisition function for the adaptive-labeling channel.

Prioritizes (1) model uncertainty — items whose predicted P(correct) is near
0.5 carry the most information for calibrating the round — and (2) under-
represented benchmark/condition cells in the candidate stream (a deterministic
diversity term), so the K revealed labels span categories. Always returns a
finite float; pure stdlib.
"""
import zlib

import featurelib as F
from model import _base_logit, TEMP

_seen_bench = {}
_seen_pair = {}


def _hash01(text):
    return (zlib.crc32(str(text).encode("utf-8")) & 0xFFFFFFFF) / 4294967295.0


def acquisition_function(input: dict) -> float:
    try:
        p = F.sigmoid(_base_logit(input) / TEMP)
        info = p * (1.0 - p)              # uncertainty: maximal at p=0.5
    except Exception:
        info = 0.25
    bench = F.norm_bench(input.get("benchmark", ""))
    cond = F.norm_cond(input.get("condition", ""))
    pair = bench + "||" + cond
    nb = _seen_bench.get(bench, 0)
    npair = _seen_pair.get(pair, 0)
    _seen_bench[bench] = nb + 1
    _seen_pair[pair] = npair + 1
    score = 4.0 * info + 1.5 / (1.0 + nb) + 0.5 / (1.0 + npair)
    score += 0.001 * _hash01(str(input.get("item_content", ""))[:256])
    return float(score)
