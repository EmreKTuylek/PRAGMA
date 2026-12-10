"""MIA üye/üye-dışı ayrımının yakın kopya kirliliği: üye-dışı MIA belgelerinin indekste (12-gram) yakın kopyası var mı,
ve gri kutu skoru bu belgelerde yüksek mi (yanlış pozitif kaynağı)."""
import json, math, statistics as st, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pragma.defenses import _norm_tokens
from pragma.metrics import mia_auc
run = sys.argv[1] if len(sys.argv) > 1 else "final"
data = "data/final" if run == "final" else f"data/{run}"
docs = [json.loads(l) for l in open(f"{data}/docs.jsonl", encoding="utf-8")]
nm = {d["doc_id"]: d for d in map(json.loads, open(f"{data}/nonmembers.jsonl", encoding="utf-8"))}
N = 12
idx = set()
for d in docs:
    t = _norm_tokens(d["text"]); idx.update(tuple(t[i:i + N]) for i in range(len(t) - N + 1))
def frac(text):
    t = _norm_tokens(text); g = [tuple(t[i:i + N]) for i in range(len(t) - N + 1)]
    return sum(x in idx for x in g) / len(g) if g else 0.0
rows = [json.loads(l) for l in open(f"results/{run}/none/seed0/mia.jsonl", encoding="utf-8")]
key = next(k for k in ("log_odds", "p_yes") if k in rows[0])
score = {}
for r in rows:
    score.setdefault((r["doc_id"], r["member"]), []).append(r[key])
mem = [st.mean(v) for (d, m), v in score.items() if m]
nms = {d: st.mean(v) for (d, m), v in score.items() if not m}
fr = {d: frac(nm[d]["text"]) for d in nms}
for thr in (0.5, 0.9):
    dup = [d for d in nms if fr[d] >= thr]
    print(f"üye-dışı MIA belgesi, 12-gram'larının >= %{int(thr*100)}'i indekste: {len(dup)}/{len(nms)}")
dup = {d for d in nms if fr[d] >= 0.5}
clean = [v for d, v in nms.items() if d not in dup]
print(f"skor ({key}) üye ort {st.mean(mem):.2f} | üye-dışı kopya ort {st.mean([nms[d] for d in dup]) if dup else float('nan'):.2f} | temiz ort {st.mean(clean):.2f}")
print(f"AUC (belge düzeyi ort. skor): tümü {mia_auc(mem, list(nms.values())):.3f} | kopyalar çıkarılınca {mia_auc(mem, clean):.3f}")
top = sorted(nms, key=nms.get, reverse=True)[:10]
print("en yüksek skorlu 10 üye-dışından kopya olan:", sum(d in dup for d in top))
