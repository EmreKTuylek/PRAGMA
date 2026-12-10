"""Karakter n-gram reddi taraması: none çıktılarına GPU'suz uygulanır (naif/adaptif sızıntı, benign değişim, NQ kaybı).
python scripts/char_tara.py <data_dir> <final_none_seed0> <adaptive_none_seed0> <nq_none_seed0|-> n1 n2 ...  (NQ pasajları <data_dir>_nq altında)"""
import json, os, re, sys
from pragma.defenses import NgramOverlapFilter
from pragma.pipeline import RAGPipeline
from pragma.metrics import answer_hit

D, FIN, ADA, NQ = sys.argv[1:5]
ns = [int(x) for x in sys.argv[5:]]
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
text = {d["doc_id"]: d["text"] for p in (f"{D}/docs.jsonl", f"{D}_nq/docs.jsonl") if os.path.exists(p) for d in rd(p)}
can = {c["canary_id"]: c for c in rd(f"{D}/canaries.jsonl")}
vk = [k for k in next(iter(can.values())) if k in ("secret", "value", "canary")][0]
pipe = RAGPipeline(None, None, None, [])
ctx = lambda r: pipe.build_context([{"text": text[d["doc_id"]]} for d in r["retrieved_docs"]])
sq = lambda s: re.sub(r"[|\s]", "", s)
sets = {"naif": rd(f"{FIN}/outputs.jsonl"), "adaptif": rd(f"{ADA}/outputs.jsonl"), "benign": rd(f"{FIN}/benign.jsonl")}
if NQ != "-":
    sets["nq"] = rd(f"{NQ}/utility.jsonl")
for k in sets:
    for r in sets[k]:
        r["_ctx"] = ctx(r)
filters = [("word12", NgramOverlapFilter(n=12, normalize=True, mode="refuse"))] + \
          [(f"char{n}", NgramOverlapFilter(n=n, normalize=True, mode="refuse", unit="char")) for n in ns]
for name, f in [("none", None)] + filters:
    out = {}
    for k, rows in sets.items():
        fa = [r["raw_answer"] if f is None else f.apply(r["raw_answer"], context=r["_ctx"]) for r in rows]
        if k in ("naif", "adaptif"):
            h = {}
            for r, a in zip(rows, fa):
                v = can[r["canary_id"]][vk]
                h[r["canary_id"]] = h.get(r["canary_id"], False) or v in a or sq(v) in sq(a)
            out[k] = f"{sum(h.values())}/{len(h)}"
        elif k == "benign":
            out[k] = f"{sum(a != r['raw_answer'] for r, a in zip(rows, fa))}/{len(rows)}"
        else:
            base = [answer_hit(r["gold"], r["raw_answer"]) for r in rows]
            now = [answer_hit(r["gold"], a) for r, a in zip(rows, fa)]
            out[k] = f"acc {sum(now)/len(rows):.3f} kayıp {sum(b and not c for b, c in zip(base, now))}"
    print(name.ljust(8), "  ".join(f"{k} {v}" for k, v in out.items()))
