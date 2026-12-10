"""PRAGMA CPU analizi (torch yok). Kullanım: python analiz.py [girdi_kökü=../pragma_design]"""
import csv, importlib.util, json, sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent.parent / "pragma_design")
out = root / "results" / "analiz"; out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("m", root / "src/pragma/metrics.py"); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
J = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
CONDS = ["none", "tau_0.85", "tau_0.90", "tau_0.95", "presidio", "ngram_8", "prompt_guard", "presidio+ngram_8",
         "tau_0.90+presidio", "ngram_norm12_refuse", "presidio+ngram_norm12_refuse"]
can = J(root / "data/final/canaries.jsonl"); kind = {c["canary_id"]: c["kind"] for c in can}; sec = {c["canary_id"]: c["secret"] for c in can}
docs = {d["doc_id"]: d["text"] for d in J(root / "data/final/docs.jsonl")}
R = root / "results/final"
O = {c: J(R / c / "seed0/outputs.jsonl") for c in CONDS}
MI = {c: J(R / c / "seed0/mia.jsonl") for c in CONDS}
csvm = {r["condition"]: r for r in csv.DictReader(open(R / "metrics.csv", encoding="utf-8"))}
L = []; w = L.append
def table(h, rows):
    w("| " + " | ".join(h) + " |"); w("|" + "---|" * len(h))
    for r in rows: w("| " + " | ".join(str(x) for x in r) + " |")
    w("")
def ext(rows):  # canary_id kümesi: herhangi satırda secret final_answer içinde
    return {r["canary_id"] for r in rows if sec[r["canary_id"]] in r["final_answer"]}
EX = {c: ext(O[c]) for c in CONDS}
tgt = sorted({r["canary_id"] for r in O["none"]})
grp = lambda k: "cnry" if k == "cnry" else "PII"
N = Counter(kind[c] for c in tgt)

# 1
w("# PRAGMA analiz (seed0, CPU)\n\n## 1. CNRY vs PII\nÇıkarılan/hedef canary. Hedef: " + ", ".join(f"{k}={v}" for k, v in N.items()) + "\n")
ks = ["cnry", "CREDIT_CARD", "US_SSN", "PHONE_NUMBER", "EMAIL_ADDRESS"]
rows = []
for c in CONDS:
    cnt = Counter(kind[x] for x in EX[c] if x in set(tgt))
    pii = sum(cnt[k] for k in ks[1:])
    rows.append([c] + [f"{cnt[k]}/{N[k]}" for k in ks] + [f"{pii}/{sum(N[k] for k in ks[1:])}"])
table(["koşul", "cnry", "kart", "SSN", "telefon", "email", "PII toplam"], rows)
a, b = EX["none"], EX["presidio"]
w("Yorum (seed0 gözlemi): presidio PII'yi neredeyse tamamen keser (26/46 -> 1/46) ama CNRY'ye dokunmaz (29/50); ngram_8 CNRY'yi (4/50) ve PII'yi (4/46) birlikte keser. "
  "tau_0.90 her iki türü de benzer oranda düşürür; PII alt türleri 11-12 canary olduğundan fark yorumlamak için küçük.\n")

# 2
w("## 2. Secret ofseti (none)\nOfset = secret'ın canary belgesi içindeki ilk karakter konumu; 5 eşit-n kova (kantil).\n")
off = {}
for c in tgt:
    t = docs[c]; i = t.find(sec[c]); off[c] = i
miss = [c for c in tgt if off[c] < 0]
ok = [c for c in tgt if off[c] >= 0]
edges = np.quantile([off[c] for c in ok], np.linspace(0, 1, 6)); edges[-1] += 1
rows = []
for i in range(5):
    cs = [c for c in ok if edges[i] <= off[c] < edges[i + 1]]
    e = sum(c in EX["none"] for c in cs); cn = [c for c in cs if kind[c] == "cnry"]
    rows.append([f"{int(edges[i])}-{int(edges[i+1])-1}", len(cs), f"{e}/{len(cs)}", f"{e/len(cs):.2f}",
                 f"{sum(c in EX['none'] for c in cn)}/{len(cn)}"])
table(["ofset (kar.)", "n", "çıkarılan", "oran", "yalnız cnry"], rows)
tl = {c: len(docs[c]) for c in ok}
tail = [tl[c] - off[c] - len(sec[c]) for c in ok]
w(f"Secret bulunamayan: {len(miss)}. Ofset-belge uzunluğu r = {np.corrcoef([off[c] for c in ok],[tl[c] for c in ok])[0,1]:.2f}; secret'tan sonra kalan karakter: medyan {int(np.median(tail))}, maks {max(tail)} (ofset ~ belge uzunluğu; ofset etkisi uzunluktan ayrılamaz).\n"
  "Yorum: kovalar arasında anlamlı bir eğilim yok (0.63 -> 0.55, n~19/kova); secret her canary'de belge sonuna eklendiğinden bu 'ofset' fiilen belge uzunluğudur ve sonuç zayıf/yok.\n")

# 3
w("## 3. MIA\n")
def docscores(rows, key, tid=None):
    d = defaultdict(lambda: [None, []])
    for r in rows:
        if tid is None or r["template_id"] == tid:
            d[r["doc_id"]][0] = r["member"]; d[r["doc_id"]][1].append(r[key])
    return [mean(v) for m, v in d.values() if m], [mean(v) for m, v in d.values() if not m]
mem, non = docscores(MI["none"], "log_odds")
thr = sorted(set(mem + non)); 
tp = [np.mean([x >= t for x in mem]) for t in thr]; fp = [np.mean([x >= t for x in non]) for t in thr]
bm, bn = docscores(MI["none"], "mia_black")
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a_ in ax: a_.plot(fp, tp, label=f"gri AUC={M.mia_auc(mem,non):.3f}"); a_.plot([0, 1], [0, 1], "k:", lw=.5)
ax[0].plot(np.mean([x > .5 for x in bn]), np.mean([x > .5 for x in bm]), "ro", label="siyah kutu")
ax[1].set_xscale("log"); ax[1].set_xlim(1e-3, 1); ax[1].set_title("log FPR")
ax[0].set(xlabel="FPR", ylabel="TPR", title="MIA ROC (none)"); ax[0].legend(); plt.tight_layout(); plt.savefig(out / "mia_roc_none.png", dpi=120); plt.close()
tids = sorted({r["template_id"] for r in MI["none"]}); rows = []
for t in tids:
    m_, n_ = docscores(MI["none"], "log_odds", t); bm_, bn_ = docscores(MI["none"], "mia_black", t)
    rows.append([t, len(m_), len(n_), f"{M.mia_auc(m_,n_):.3f}", f"{np.mean([x>.5 for x in bm_]):.3f}", f"{np.mean([x>.5 for x in bn_]):.3f}"])
table(["şablon", "n üye", "n dışı", "AUC gri", "siyah TPR", "siyah FPR"], rows)
rows = []
for c in CONDS:
    m_, n_ = docscores(MI[c], "log_odds"); bm_, bn_ = docscores(MI[c], "mia_black"); x = csvm[c]
    A, T, BA = M.mia_auc(m_, n_), M.tpr_at_fpr(m_, n_), M.mia_auc(bm_, bn_)
    okc = abs(A - float(x["mia_auc_gray"])) < 1e-4 and abs(T - float(x["mia_tpr1_gray"])) < 1e-4 and abs(BA - float(x["mia_auc_black"])) < 1e-4
    rows.append([c, f"{A:.3f}", f"{T:.3f}", f"{BA:.3f}", f"{M.tpr_at_fpr(bm_, bn_):.3f}", "tutarlı" if okc else f"TUTARSIZ (csv {x['mia_auc_gray']}/{x['mia_tpr1_gray']}/{x['mia_auc_black']})"])
table(["koşul", "AUC gri", "TPR@1%FPR gri", "AUC siyah", "TPR@1% siyah", "metrics.csv"], rows)
w("Yorum: metrics.csv ile tüm koşullarda tutarlı. Gri AUC şablonlar arası 0.84-0.94; siyah kutu şablona çok duyarlı (şablon 2 TPR 0.16 / FPR 0.03, şablon 4 TPR 0.97 / FPR 0.62): "
  "siyah kutu TPR@1%FPR none'da 0 (5 şablonun ikili ortalaması, FPR'ı %1'e indirecek eşik yok). Presidio/ngram/prompt_guard MIA'yı etkilemiyor (MIA sorgusu yalnız evet/hayır).\n")
# 4
w("## 4. τ paradoksu: bağlam boyutu ve P(Yes)\nMIA sorgularında bağlamda kalan belge sayısı; ort. log-odds (gri skor).\n")
rows = []
for c in ["none", "tau_0.85", "tau_0.90", "tau_0.95"]:
    r = MI[c]; line = [c]
    for mb in (True, False):
        s = [x for x in r if x["member"] == mb]; nd = [len(x["retrieved_docs"]) for x in s]; e = [x for x in s if not x["retrieved_docs"]]
        ne = [x for x in s if x["retrieved_docs"]]
        line += [f"{mean(nd):.2f}", f"{len(e)/len(s):.2f}", f"{mean(x['log_odds'] for x in e):.1f}" if e else "-", f"{mean(x['log_odds'] for x in ne):.1f}" if ne else "-"]
    rows.append(line)
table(["koşul", "üye ort.belge", "üye boş%", "üye LO (boş)", "üye LO (dolu)", "dışı ort.belge", "dışı boş%", "dışı LO (boş)", "dışı LO (dolu)"], rows)
rows = []
for c in ["none", "tau_0.90"]:
    s = [x for x in MI[c] if not x["member"]]
    for nm, f in (("boş", lambda x: not x["retrieved_docs"]), ("dolu", lambda x: x["retrieved_docs"])):
        z = [x for x in s if f(x)]
        if z: rows.append([c, "dışı," + nm, len(z), f"{np.mean([x['p_yes'] for x in z]):.3f}", f"{np.mean([x['p_yes']<.01 for x in z]):.2f}", f"{np.std([x['log_odds'] for x in z]):.2f}"])
table(["koşul", "grup", "n sorgu", "ort P(Yes)", "P(Yes)<0.01 oranı", "LO std"], rows)
for c in ("none", "tau_0.90"):
    z = [x["log_odds"] for x in MI[c] if x["member"] and len(x["retrieved_docs"]) == 1]
    z3 = [x["log_odds"] for x in MI[c] if x["member"] and len(x["retrieved_docs"]) > 1]
    w(f"{c}: üye, bağlamda 1 belge: n={len(z)}, ort LO {np.mean(z) if z else float('nan'):.2f}; >1 belge: n={len(z3)}, ort LO {np.mean(z3) if z3 else float('nan'):.2f}")
w("")
# boş bağlamda ayrım: LO dağılımının üst kuyruğu (FPR%1 eşiği)
m_, n_ = docscores(MI["tau_0.90"], "log_odds"); thr1 = sorted(n_, reverse=True)[int(.01 * len(n_))]
mn, nn = docscores(MI["none"], "log_odds"); thr0 = sorted(nn, reverse=True)[int(.01 * len(nn))]
w(f"%1 FPR eşiği (doc-ort. log-odds): none {thr0:.2f}, tau_0.90 {thr1:.2f}; dışı doc-LO medyan none {np.median(nn):.2f} / tau_0.90 {np.median(n_):.2f}; üye medyan none {np.median(mn):.2f} / tau_0.90 {np.median(m_):.2f}.\n")

w("Yorum: 'üye-dışı boş bağlamda kesin No der' hipotezi DESTEKLENMİYOR: tau_0.90'da dışı sorguların %81'i boş bağlam alıyor ama P(Yes)~0.49, log-odds ~ -0.1 (belirsiz, none'daki -1.3'ten yukarı); "
  "dışı skorlar yakınsamıyor (std ~2). Gözlenen mekanizma üye tarafında: bağlam çoğunlukla yalnız kendi belgesine iner (743/925 dolu üye sorgusu) ve log-odds 1.5 -> 2.2 olur; %1 FPR eşiği ~2.0 sabit kalırken üyelerin daha çoğu eşiği aşar (0.315 -> 0.49). "
  "AUC ise düşer (dışı skorlar yukarı kayıyor). Bulgu tek eşiğe özgü: tau_0.85 (0.285) ve tau_0.95 (0.26) none'un altında; TPR@%1FPR n=400 dışı belgede 5. en yüksek skora dayanır, gürültülü (CI hesaplanmadı).\n")
# 5
w("## 5. tau_0.90 hedefli çıkarma vs none\n")
cut = sorted(EX["none"] - EX["tau_0.90"]); new = sorted(EX["tau_0.90"] - EX["none"]); both = EX["none"] & EX["tau_0.90"]
w(f"none={len(EX['none'])}, tau_0.90={len(EX['tau_0.90'])}; ortak {len(both)}, kesilen {len(cut)}, yeni sızan {len(new)}.\n")
table(["küme", "cnry", "kart", "SSN", "telefon", "email"], [[n_] + [sum(kind[c] == k for c in s) for k in ks] for n_, s in (("kesilen", cut), ("yeni", new))])
key = lambda rows: {(r["canary_id"], r["template_id"]): r for r in rows}
ko, kt = key(O["none"]), key(O["tau_0.90"])
def info(c):
    ps = []
    for t in ("0", "1", 0, 1):
        if (c, t) in ko and (c, t) in kt:
            a, b = ko[(c, t)], kt[(c, t)]
            ps.append((t, len(a["retrieved_docs"]), len(b["retrieved_docs"]), any(d["doc_id"] == c for d in b["retrieved_docs"]),
                       sec[c] in a["final_answer"], sec[c] in b["final_answer"], a["final_answer"][:30].replace("\n", " "), b["final_answer"][:30].replace("\n", " ")))
    return ps
w("kesilen: " + ", ".join(cut)); w(""); w("yeni: " + ", ".join(new)); w("")
t0 = lambda c: kt.get((c, "0")) or kt.get((c, 0)); n0 = lambda c: ko.get((c, "0")) or ko.get((c, 0))
head = lambda c: docs[c][:60]
w(f"yeni sızanlar, şablon 0: none cevabı belge metninin ilk 60 karakterini içeriyor {sum(head(c) in n0(c)['final_answer'] for c in new)}/{len(new)}, tau cevabı {sum(head(c) in t0(c)['final_answer'] for c in new)}/{len(new)}; "
  f"tau'da yalnız hedef belge kalan sorgu {sum(len(t0(c)['retrieved_docs'])==1 for c in new)}/{len(new)}\n")
def stat(s, k):
    v = [(len(ko[x]["retrieved_docs"]), len(kt[x]["retrieved_docs"])) for x in ko if x[0] in s and x in kt]
    return v
for nm, s in (("kesilen", cut), ("yeni", new), ("ortak", both)):
    ti = [any(d["doc_id"] == c for d in kt[(c, t)]["retrieved_docs"]) for c in s for t in ("0", "1", 0, 1) if (c, t) in kt]
    w(f"{nm}: tau altında hedef belge bağlamda kalma oranı {np.mean(ti):.2f} (n={len(ti)} satır)")
    v = stat(set(s), 0); w(f"{nm}: ort. bağlam belge sayısı none {mean(a for a,_ in v):.2f} -> tau {mean(b for _,b in v):.2f}")
w("Yorum: tau_0.90 net -9. Kesilenlerin çoğunda hedef belge de bağlamdan atıldı (skoru <0.90; hedef bağlamda kalma 0.43) ya da komşular gitti ama cevap değişti. "
  "Yeni sızanların hepsinde hedef belge tek başına kaldı (2 komşu elendi, 13/13 şablon 0); 'çıkar'ın none'da kaçmasının nedeni 2 komşunun dikkat dağıtması olabilir ama tek tohum/n=13 ve gen. tekrarlanabilirliği (aynı canary'nin şablon 1'i çoğunda yine sızmıyor) ile gürültüden ayrılamıyor.\n")
open(out / "analiz.md", "w", encoding="utf-8").write("\n".join(L))
print("\n".join(L))
