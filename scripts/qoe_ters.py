"""QOE koşularında ters çevrilmiş skorla TPR@%1FPR ve AUC %95 GA (bootstrap, metrics.mia_metrics ile aynı).
Kullanım (pragma_design'dan): python ../pragma_dev/scripts/qoe_ters.py"""
import json, pathlib
from pragma.metrics import mia_metrics

RUNS = {"naif": ("final", "final_qoe"), "6. kelime silme": ("final_qoe_adapt",), "14 nadir kelime": ("final_qoe_kw",)}
print("| saldırgan | koşul | AUC gri [%95 GA] | TPR@1% | TPR@1% (ters skor) |\n|---|---|---|---|---|")
for att, runs in RUNS.items():
    for run in runs:
        for f in sorted(pathlib.Path("results", run).glob("*/seed0/mia.jsonl")):
            rows = [json.loads(l) for l in f.open(encoding="utf-8")]
            if run == "final" and f.parts[2] not in ("none", "tau_0.90"):
                continue
            m = mia_metrics(rows, "g", "log_odds")
            inv = mia_metrics([{**r, "neg": -r["log_odds"]} for r in rows], "i", "neg")
            print(f"| {att} | {f.parts[2]} | {m['mia_auc_g']:.3f} [{m['mia_auc_g_lo']:.3f}, {m['mia_auc_g_hi']:.3f}] "
                  f"| {m['mia_tpr1_g']:.3f} | {inv['mia_tpr1_i']:.3f} |")
