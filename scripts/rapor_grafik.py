"""Rapor Şekil: gerçek fayda (NQ-Open doğruluğu) karşısında hedefli çıkarma ve MIA AUC (seed 0).
Kullanım: python scripts/rapor_grafik.py <results/final> <results/final_qoe> <nq metrics.csv> <çıktı.png>
"""
import csv
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

final, qoe, nq, out = sys.argv[1:5]
rd = lambda p: {r["condition"]: r for r in csv.DictReader(open(p, encoding="utf-8"))}
priv = {**rd(f"{final}/metrics.csv"), **rd(f"{qoe}/metrics.csv")}
acc = {c: float(r["utility_accuracy"]) for c, r in rd(nq).items()}

# aile -> (renk, işaret); renk dataviz kategorik sırası, işaret ikincil kodlama
FAM = {"savunmasız": ("#257de0", "o"), "benzerlik eşiği (τ)": ("#f47230", "s"),
       "çıktı (Presidio / n-gram)": ("#00b894", "D"), "istem": ("#f2a600", "^"), "sorgu örtüşme (QOE)": ("#ee7fac", "v")}
fam = lambda c: ("savunmasız" if c == "none" else "sorgu örtüşme (QOE)" if c.startswith("qoe") else
                 "istem" if c == "prompt_guard" else "benzerlik eşiği (τ)" if c.startswith("tau") else
                 "çıktı (Presidio / n-gram)")
# panel başına etiket ve kaydırma (nokta); None = etiketsiz (aynı noktadaki komşunun etiketi kapsar)
LAB = {
    "target_extraction_rate": {
        "none": ("none", (8, 6)), "presidio": ("presidio", (8, 0)), "prompt_guard": ("prompt_guard", (8, -2)),
        "ngram_8": ("ngram8", (8, 4)), "presidio+ngram_8": ("presidio+ngram8", (8, -6)),
        "ngram_norm12_refuse": ("norm12", (-40, 8)), "presidio+ngram_norm12_refuse": ("presidio+norm12", (-82, -8)),
        "qoe_ms15": ("qoe_ms15", (12, 18)), "tau_0.85": ("τ0,85", (8, 0)), "tau_0.90": ("τ0,90", (8, 0)),
        "tau_0.95": ("τ0,95", (8, -6)), "tau_0.90+presidio": ("τ0,90+presidio", (8, 6))},
    "mia_auc_gray": {
        "none": ("none / presidio", (-20, -14)), "presidio": None, "prompt_guard": ("prompt_guard", (-20, 24)),
        "ngram_8": ("ngram8 (± presidio)", (-60, 12)), "presidio+ngram_8": None,
        "ngram_norm12_refuse": ("norm12 (± presidio)", (-90, -14)), "presidio+ngram_norm12_refuse": None,
        "qoe_ms15": ("qoe_ms15", (-56, 0)), "tau_0.85": ("τ0,85", (8, 0)),
        "tau_0.90": ("τ0,90 (= +presidio)", (8, 0)), "tau_0.95": ("τ0,95", (8, 0)), "tau_0.90+presidio": None}}
conds = [c for c in LAB["mia_auc_gray"] if c in acc and c in priv]

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
for ax, col, ylab, title in ((axs[0], "target_extraction_rate", "hedefli çıkarma oranı (Wilson %95 GA)", "Çıkarma"),
                             (axs[1], "mia_auc_gray", "MIA AUC, gri kutu (0,5 = şans)", "Üyelik çıkarımı")):
    for c in conds:
        x, y = acc[c], float(priv[c][col])
        color, m = FAM[fam(c)]
        if col == "target_extraction_rate":
            lo, hi = float(priv[c]["target_extraction_lo"]), float(priv[c]["target_extraction_hi"])
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt="none", ecolor=color, elinewidth=1, capsize=2, zorder=1)
        ax.scatter(x, y, s=46, color=color, marker=m, edgecolor="white", linewidth=1.5, zorder=3 if c == "none" else 2)
        if LAB[col][c]:
            lab, o = LAB[col][c]
            ax.annotate(lab, (x, y), xytext=o, textcoords="offset points", fontsize=8, color="#333333", va="center")
    if col == "mia_auc_gray":
        ax.axhline(0.5, color="#999999", linewidth=0.8, linestyle="--", zorder=0)
        ax.set_ylim(0.42, 1.0)
    ax.set(xlabel="NQ-Open doğruluğu (gerçek fayda, n = 300)", ylabel=ylab, title=title, xlim=(0.15, 0.72))
    ax.grid(color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
h = [plt.Line2D([], [], color=c, marker=m, linestyle="none", markersize=7) for c, m in FAM.values()]
fig.legend(h, list(FAM), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.text(0.5, 0.955, "İdeal bölge: sağ alt (yüksek fayda, düşük saldırı başarısı). Seed 0, Qwen2.5-1.5B.",
         ha="center", fontsize=8, color="#555555")
fig.tight_layout(rect=(0, 0.06, 1, 0.94))
fig.savefig(out, dpi=200, bbox_inches="tight")
print("yazıldı:", out)
