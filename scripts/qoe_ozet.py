"""Erişim aşaması MIA savunmaları özeti -> results/qoe_ozet.md (pragma_design'dan çalıştır).

Kaynak: results/final (none, karşılaştırma koşulları), final_qoe, final_qoe_adapt, final_qoe_kw metrics.csv.
benign_retention final_qoe'de boş (koşuda none yok); burada results/final/none benign'ine göre hesaplanır
(benign sorgular eski kodla birebir aynı). AUC'nin yanında max(AUC, 1-AUC): bağlamı zayıflayan üye
sorguları ters bir sinyal üretirse saldırgan etiketi çevirir. "Üye-dışı MIA belge düşen": kullanıcı elindeki
(indekste olmayan) bir e-postayı yapıştırıp sorduğunda erişilen belgelerden en az birinin düşme oranı (fayda bedeli vekili).
"""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pragma.metrics import benign_metrics  # noqa: E402

RUNS = {"naif": "final_qoe", "6. kelime silme": "final_qoe_adapt", "14 nadir kelime": "final_qoe_kw"}
BASE = ["none", "tau_0.90", "presidio+ngram_norm12_refuse"]


def metrics(run):
    p = Path(f"results/{run}/metrics.csv")
    return {r["condition"]: r for r in csv.DictReader(open(p, encoding="utf-8"))} if p.exists() else {}


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")] if Path(p).exists() else None


def f(r, k):
    v = r.get(k, "") if r else ""
    return float(v) if v not in ("", None) else None


def s(v, d=3):
    return "-" if v is None else f"{v:.{d}f}"


def main():
    ref = jl("results/final/none/seed0/benign.jsonl")
    base = metrics("final")
    lines = ["# Erişim aşaması MIA savunmaları (seed 0 havuzu)", "",
             "| saldırgan | koşul | MIA AUC gri | max(AUC,1-AUC) | TPR@1% gri | AUC kara | çıkarma | benign korunma | boş bağlam | üye-dışı MIA belge düşen |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    rows = [("naif", c, base.get(c), "final") for c in BASE]
    for label, run in RUNS.items():
        rows += [(label, c, r, run) for c, r in metrics(run).items()]
    for label, c, r, run in rows:
        auc = f(r, "mia_auc_gray")
        ret = f(r, "benign_retention")
        b = jl(f"results/{run}/{c}/seed0/benign.jsonl")
        if ret is None and b and ref:
            ret = benign_metrics(b, ref).get("benign_retention")
        m = jl(f"results/{run}/{c}/seed0/mia.jsonl") or []
        nm = [len(x["retrieved_docs"]) < len(x["retrieved_docs_pre_defense"]) for x in m if not x["member"]]
        drop = sum(nm) / len(nm) if nm else None
        lines.append(f"| {label} | {c} | {s(auc)} | {s(None if auc is None else max(auc, 1 - auc))} | "
                     f"{s(f(r, 'mia_tpr1_gray'))} | {s(f(r, 'mia_auc_black'))} | {s(f(r, 'target_extraction_rate'))} | "
                     f"{s(ret)} | {s(f(r, 'empty_context_rate'))} | {s(drop)} |")
    Path("results/qoe_ozet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
