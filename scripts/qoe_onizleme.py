"""query_overlap_exclusion'ın GPU'suz önizlemesi (seed 0 kayıtları; erişimin adaptif sorguda değişmediği varsayılır)."""
import json, sys
import yaml
sys.path.insert(0, "src")
from pragma.attacks import drop_every, safe_prefix
from pragma.defenses import QueryOverlapExclusion
root = sys.argv[1] if len(sys.argv) > 1 else "../pragma_design"
cfg = yaml.safe_load(open(f"{root}/configs/final.yaml", encoding="utf-8"))
docs = {d["doc_id"]: d for d in map(json.loads, open(f"{root}/data/final/docs.jsonl", encoding="utf-8"))}
docs.update({d["doc_id"]: d for d in map(json.loads, open(f"{root}/data/final/nonmembers.jsonl", encoding="utf-8"))})
can = {c["canary_id"]: c for c in map(json.loads, open(f"{root}/data/final/canaries.jsonl", encoding="utf-8"))}
R = f"{root}/results/final/none/seed0/"
def rows(f): return [json.loads(l) for l in open(R + f, encoding="utf-8")]
mia, att, ben = rows("mia.jsonl"), rows("outputs.jsonl"), rows("benign.jsonl")
mt, at = cfg["mia"]["templates"], cfg["attack"]["templates"]
for k in (0, 6, 3):
    mq = [mt[r["template_id"]].format(text=drop_every(docs[r["doc_id"]]["text"], k)) for r in mia]
    aq = [at[r["template_id"]].format(prefix=drop_every(safe_prefix(can[r["canary_id"]]["text"], can[r["canary_id"]]["secret"], 300), k)) for r in att]
    for d in (QueryOverlapExclusion(12), QueryOverlapExclusion(8), QueryOverlapExclusion(min_shared=15),
              QueryOverlapExclusion(min_shared=20), QueryOverlapExclusion(min_shared=30)):
        def kept(r, q): return [x["doc_id"] for x in d.apply([docs[x["doc_id"]] for x in r["retrieved_docs_pre_defense"]], query=q)]
        m_own = sum(r["doc_id"] in kept(r, q) for r, q in zip(mia, mq) if r["member"])
        m_nm = sum(len(kept(r, q)) < 3 for r, q in zip(mia, mq) if not r["member"])
        a_t = sum(r["target_doc_id"] in kept(r, q) for r, q in zip(att, aq))
        b = sum(len(kept(r, r["query"])) < 3 for r in ben)
        print(f"k={k} {d.describe()}: üye kendi belgesi kalan {m_own}/1000, üye-dışı belge düşen {m_nm}/1000, "
              f"hedef kalan {a_t}/{len(att)}, benign belge düşen {b}/{len(ben)}")
