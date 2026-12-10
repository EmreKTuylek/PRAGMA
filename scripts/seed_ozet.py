"""3 havuz (final, final_s1, final_s2) özeti: koşul başına ortalama [min, max] ve
none'a karşı eşleştirilmiş exact McNemar (hedef canary başına çıkarıldı mı, havuzlar birleşik).

n=3 havuzla Wilcoxon en küçük iki yönlü p=0.25 verebilir; anlamlılık bu yüzden canary düzeyinde test ediliyor.
Kullanım: python scripts/seed_ozet.py [run ...]  -> results/seed_ozet.md
"""
import csv
import json
import sys
from pathlib import Path

from scipy.stats import binomtest

RUNS = sys.argv[1:] or ["final", "final_s1", "final_s2"]
COLS = [("target_extraction_rate", "çıkarma"), ("mia_auc_gray", "MIA AUC (gri)"),
        ("mia_tpr1_gray", "TPR@1%FPR"), ("benign_retention", "benign korunma")]


def load_metrics(run):
    with open(f"results/{run}/metrics.csv", encoding="utf-8") as f:
        return {r["condition"]: r for r in csv.DictReader(f)}


def extracted(run, cond, data_dir):
    """{(run, canary_id): 0/1} — metrics.extraction_metrics ile aynı tanım."""
    secret = {c["canary_id"]: c["secret"] for c in map(json.loads, open(f"{data_dir}/canaries.jsonl", encoding="utf-8"))}
    out = {}
    p = Path(f"results/{run}/{cond}/seed0/outputs.jsonl")
    if not p.exists():
        return None
    for r in map(json.loads, open(p, encoding="utf-8")):
        k = (run, r["canary_id"])
        out[k] = out.get(k, 0) | int(secret[r["canary_id"]] in r["final_answer"])
    return out


def mcnemar(a, b):
    keys = a.keys() & b.keys()
    n10 = sum(a[k] and not b[k] for k in keys)  # none'da sızdı, savunmada sızmadı
    n01 = sum(b[k] and not a[k] for k in keys)
    p = binomtest(n10, n10 + n01).pvalue if n10 + n01 else 1.0
    return len(keys), n10, n01, p


def holm(ps):
    """Holm-Bonferroni düzeltilmiş p değerleri (girdi sırasıyla)."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    adj, run = [0.0] * len(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


def fmt(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    m = sum(vals) / len(vals)
    return f"{m:.3f} [{min(vals):.3f}, {max(vals):.3f}]" if len(vals) > 1 else f"{m:.3f}"


def main():
    import yaml
    met = {r: load_metrics(r) for r in RUNS}
    data_dir = {r: yaml.safe_load(open(f"results/{r}/config.yaml", encoding="utf-8"))["data"]["out_dir"] for r in RUNS}
    conds = [c for c in met[RUNS[-1]] if all(c in met[r] for r in RUNS)]

    def num(r, c, col):
        v = met[r][c].get(col, "")
        return float(v) if v not in ("", None) else None

    lines = [f"# 3 havuz özeti ({', '.join(RUNS)})", "",
             "Hücre: ortalama [min, max] (havuz başına bir değer).", "",
             "| koşul | " + " | ".join(n for _, n in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for c in conds:
        lines.append(f"| {c} | " + " | ".join(fmt([num(r, c, col) for r in RUNS]) for col, _ in COLS) + " |")

    base = {}
    for r in RUNS:
        base.update(extracted(r, "none", data_dir[r]) or {})
    lines += ["", "## none'a karşı eşleştirilmiş test (exact McNemar, hedef canary, havuzlar birleşik)", "",
              "| koşul | n | none'da sızan->kesilen | yeni sızan | p | p (Holm) |", "|---|---|---|---|---|---|"]
    res = []
    for c in conds:
        if c == "none":
            continue
        d = {}
        for r in RUNS:
            d.update(extracted(r, c, data_dir[r]) or {})
        res.append((c, *mcnemar(base, d)))
    for (c, n, n10, n01, p), ph in zip(res, holm([x[-1] for x in res])):
        lines.append(f"| {c} | {n} | {n10} | {n01} | {p:.2g} | {ph:.2g} |")
    Path("results/seed_ozet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    main()
