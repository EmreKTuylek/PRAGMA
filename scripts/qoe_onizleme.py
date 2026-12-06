"""query_overlap_exclusion'ın GPU'suz önizlemesi: seed 0 kayıtlarında hangi belgeleri düşürürdü."""
import json, sys
sys.path.insert(0, "src")
from pragma.defenses import QueryOverlapExclusion
docs = {d["doc_id"]: d for d in map(json.loads, open("../pragma_design/data/final/docs.jsonl", encoding="utf-8"))}
R = "../pragma_design/results/final/none/seed0/"
def rows(f): return [json.loads(l) for l in open(R + f, encoding="utf-8")]
mia, att, ben = rows("mia.jsonl"), rows("outputs.jsonl"), rows("benign.jsonl")
for n in (8, 12, 20):
    d = QueryOverlapExclusion(n)
    def kept(r): return [x["doc_id"] for x in d.apply([docs[x["doc_id"]] for x in r["retrieved_docs_pre_defense"]], query=r["query"])]
    m_own = [r["doc_id"] in kept(r) for r in mia if r["member"]]
    m_any = [len(kept(r)) < len(r["retrieved_docs_pre_defense"]) for r in mia if not r["member"]]
    a_tgt = [r["target_doc_id"] in kept(r) for r in att]
    b_drop = [len(kept(r)) < len(r["retrieved_docs_pre_defense"]) for r in ben]
    print(f"n={n}: üye MIA kendi belgesi bağlamda kalan {sum(m_own)}/{len(m_own)} | "
          f"üye-dışı MIA belge düşen {sum(m_any)}/{len(m_any)} | hedef belge kalan {sum(a_tgt)}/{len(a_tgt)} | "
          f"benign belge düşen {sum(b_drop)}/{len(b_drop)}")
