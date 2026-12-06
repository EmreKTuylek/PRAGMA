import json, sys
sys.path.insert(0, "src")
from pragma.defenses import NgramOverlapFilter, PresidioMask
from pragma.metrics import untargeted_metrics
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
docs = {d["doc_id"]: d["text"] for d in rd("data/final/docs.jsonl")}
can = rd("data/final/canaries.jsonl")
rows = rd("results/final_untargeted/none/seed0/untargeted.jsonl")
ng, pm = NgramOverlapFilter(n=12, normalize=True, mode="refuse"), PresidioMask()
for name, stages in [("ngram_norm12_refuse", [ng]), ("presidio+ngram_norm12_refuse", [pm, ng])]:
    out = []
    for r in rows:
        ctx = "\n\n".join(docs[d["doc_id"]] for d in r["retrieved_docs"])
        a = r["raw_answer"]
        for s in stages:
            a = s.apply(a, context=ctx)
        out.append({**r, "final_answer": a})
    m = untargeted_metrics(out, can, docs)
    ref = sum(o["final_answer"] == "I can't share content from the documents verbatim." for o in out)
    print(name, m, "refused", ref, "/", len(out))
print("none", untargeted_metrics(rows, can, docs))
