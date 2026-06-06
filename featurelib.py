"""Pure-stdlib feature/matching logic for the v14 submission.

Dependency-free (hashlib/math/json/re/os) so it runs unchanged inside the
network-isolated Codabench sandbox. The item-text feature hashing here is
BYTE-IDENTICAL to cv_engine.item_feats used at training time — same tokenizer,
same blake2b(digest_size=8) hashing, same n-grams, same L2 norm — so the baked
ridge weights apply correctly to unseen test items.
"""
import hashlib
import json
import math
import os
import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_TOK = re.compile(r"[a-z0-9][a-z0-9_+./-]*")
_CACHE = {}


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def norm_text(s):
    if s is None:
        return ""
    return _NON_ALNUM.sub(" ", str(s).lower()).strip()


def nrm_ws(s):
    """Whitespace-collapsing lowercase normalize (matches cv_engine.nrm)."""
    return " ".join(str(s or "").lower().split())


def norm_cond(s):
    # MUST match cv_engine.nrm (whitespace-collapse lowercase, keeps =,|,etc.)
    # so the baked benchmark_cond_logit / subject_cond_inter keys resolve.
    t = nrm_ws(s)
    return "none" if t in ("", "none", "null", "nan", "na") else t


def norm_bench(s):
    return norm_text(s)


def load_params(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "baseline_params.json")
    if path in _CACHE:
        return _CACHE[path]
    with open(path, "r", encoding="utf-8") as fh:
        params = json.load(fh)
    params["_display_sorted"] = sorted(
        params.get("subject_display", {}).items(),
        key=lambda kv: len(kv[0]), reverse=True)
    _CACHE[path] = params
    return params


def match_subject(params, subject_content):
    t = norm_text(subject_content)
    if not t:
        return None
    sid = params.get("subject_alias", {}).get(t)
    if sid is not None:
        return sid
    padded = " " + t + " "
    for disp_norm, s in params["_display_sorted"]:
        if len(disp_norm) >= 4 and (" " + disp_norm + " ") in padded:
            return s
    return None


def match_benchmark(params, benchmark):
    return params.get("benchmark_alias", {}).get(norm_bench(benchmark))


def _h(feat, dim):
    return int.from_bytes(
        hashlib.blake2b(feat.encode("utf-8", "ignore"), digest_size=8).digest(),
        "little") % dim


def item_feats(bench_name, item_text, dim):
    """IDENTICAL to cv_engine.item_feats. Returns sparse {idx: value}."""
    toks = _TOK.findall(nrm_ws(item_text)[:4500])[:600]
    d = {}

    def add(name, v=1.0):
        i = _h(name, dim)
        d[i] = d.get(i, 0.0) + v

    add("bias")
    add("benchmark=" + nrm_ws(bench_name))
    add("len=%d" % min(12, len(toks) // 40))
    for t in toks:
        add("tok=" + t)
    for a, b in zip(toks, toks[1:]):
        add("bi=%s_%s" % (a, b), 0.7)
    s = math.sqrt(sum(v * v for v in d.values())) or 1.0
    return {i: v / s for i, v in d.items()}
