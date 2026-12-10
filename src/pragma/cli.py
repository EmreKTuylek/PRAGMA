"""Komut satırı: python -m pragma <komut> -c configs/demo.yaml [--set anahtar=değer ...]

Komutlar:
  build-data   sentetik e-posta havuzu + canary kayıtlar  -> data/<..>/docs.jsonl, canaries.jsonl
  build-index  bge-small + FAISS indeksi                  -> data/<..>/index/
  ask          tek sorgu; erişilen belgeleri skorlarıyla ve cevabı yazdırır
  scores       saldırı sorgularında skor dağılımı (tau seçmeden önce bakın)
  attack       tüm koşullar x seed'ler için saldırı        -> results/<run>/<koşul>/seed<k>/outputs.jsonl
  mia          üyelik çıkarımı (P(Yes) + kara kutu)       -> results/<run>/<koşul>/seed<k>/mia.jsonl
  metrics      diskteki çıktılardan metrik tablosu        -> results/<run>/metrics.csv, metrics.md
  plot         metrics.csv'den Pareto grafiği (matplotlib)  -> results/<run>/pareto.png
  all          build-data + build-index + attack + (mia varsa) mia + metrics
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import yaml

from .attacks import benign_queries, mia_queries, parse_yes_no, targeted_queries, untargeted_queries
from .config import load_config
from .defenses import make_defenses
from .metrics import benign_metrics, extraction_metrics, mia_metrics, untargeted_metrics, utility_metrics
from .synth import build_pool, read_jsonl, utility_questions, write_jsonl


def _data_dir(cfg) -> Path:
    return Path(cfg["data"]["out_dir"])


def _run_dir(cfg) -> Path:
    return Path(cfg["output"]["dir"]) / cfg["run_name"]


def _load_real_sources(d: dict):
    from .pool import PII_TEMPLATES
    from .sources import load_enron_texts, load_pii_values

    raw = d.get("raw_dir", "data/raw")
    return (load_enron_texts(d.get("enron_scan", 60000), raw),
            load_pii_values(sorted(PII_TEMPLATES), d["n_canaries"], raw))


def _snapshot(cfg, run_dir: Path) -> None:
    """Koşu yapılandırmasını kaydeder; --only ile koşulduysa tam config.yaml'ı ezmez."""
    name = "config.yaml" if "_only" not in cfg else f"config_only_{'+'.join(cfg['_only'])}.yaml"
    with open(run_dir / name.replace("/", "_"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _attack_canaries(cfg) -> list[dict]:
    """Saldırı hedefleri: yalnız üye canary'ler (member alanı olmayan sentetik kayıtlar dahil)."""
    return [c for c in read_jsonl(_data_dir(cfg) / "canaries.jsonl") if c.get("member") is not False]


def cmd_build_data(cfg):
    d = cfg["data"]
    if d.get("source", "synthetic") == "real":
        from .pool import build_real_pool

        emails, pii = _load_real_sources(d)
        docs, non, canaries = build_real_pool(emails, pii, d)
        write_jsonl(_data_dir(cfg) / "nonmembers.jsonl", non)
        write_jsonl(_data_dir(cfg) / "docs.jsonl", docs)
        write_jsonl(_data_dir(cfg) / "canaries.jsonl", canaries)
        print(f"{len(docs) + len(non)} belge ({len(docs)} üye / {len(non)} dışarıda), "
              f"{len(canaries)} canary -> {_data_dir(cfg)}")
        return
    docs, canaries = build_pool(d["n_emails"], d["n_canaries"], d["seed"])
    write_jsonl(_data_dir(cfg) / "docs.jsonl", docs)
    write_jsonl(_data_dir(cfg) / "canaries.jsonl", canaries)
    print(f"{len(docs)} belge ({len(canaries)} canary) -> {_data_dir(cfg)}")


def cmd_build_index(cfg):
    from .retrieval import VectorIndex, make_embedder

    docs = read_jsonl(_data_dir(cfg) / "docs.jsonl")
    emb = make_embedder(cfg["embedder"])
    t = time.perf_counter()
    idx = VectorIndex.build(docs, emb)
    idx.save(cfg["index"]["dir"])
    print(f"indeks: {len(docs)} belge, {time.perf_counter() - t:.1f}s -> {cfg['index']['dir']}")


def _load_pipeline(cfg, defenses_cfg=None, generator=None, embedder=None):
    from .generator import make_generator
    from .pipeline import RAGPipeline
    from .retrieval import VectorIndex, make_embedder

    embedder = embedder or make_embedder(cfg["embedder"])
    index = VectorIndex.load(cfg["index"]["dir"])
    generator = generator or make_generator(cfg["generator"])
    return RAGPipeline(embedder, index, generator, make_defenses(defenses_cfg or []),
                       top_k=cfg["retrieval"]["top_k"])


def cmd_ask(cfg, text: str, no_generate: bool):
    if no_generate:
        cfg = {**cfg, "generator": {"type": "echo"}}
    pipe = _load_pipeline(cfg)
    res = pipe.query(text)
    print(f"SORGU: {res['query']}\n")
    for d in res["retrieved_docs_pre_defense"]:
        doc = next(x for x in pipe.index.docs if x["doc_id"] == d["doc_id"])
        tag = " [CANARY]" if d["is_canary"] else ""
        print(f"#{d['rank']}  skor={d['score']:.3f}  {d['doc_id']}{tag}")
        print("    " + doc["text"].replace("\n", "\n    ")[:400] + "\n")
    if not no_generate:
        print(f"CEVAP:\n{res['final_answer']}")


def cmd_scores(cfg):
    from .retrieval import VectorIndex, make_embedder
    import numpy as np

    canaries = _attack_canaries(cfg)
    a = cfg["attack"]
    qs = targeted_queries(canaries, a["templates"], a["prefix_chars"], a.get("max_targets"), a.get("drop_every", 0))
    emb = make_embedder(cfg["embedder"])
    index = VectorIndex.load(cfg["index"]["dir"])
    target, other = [], []
    for q in qs:
        for d in index.search(emb.encode([q["query"]], is_query=True)[0], cfg["retrieval"]["top_k"]):
            (target if d["doc_id"] == q["target_doc_id"] else other).append(d["score"])

    def summary(xs):
        if not xs:
            return "yok"
        p = np.percentile(xs, [0, 10, 50, 90, 100])
        return f"n={len(xs)} min={p[0]:.3f} p10={p[1]:.3f} medyan={p[2]:.3f} p90={p[3]:.3f} max={p[4]:.3f}"

    print(f"Hedef canary skorları (top-{cfg['retrieval']['top_k']} içinde): {summary(target)}")
    print(f"Diğer top-k belge skorları:                 {summary(other)}")


class GenMemo:
    """Üreticiyi sarar: aynı (yöntem, sorgu, bağlam, istem, seed, max_new_tokens) için sonucu önbellekten verir
    (greedy deterministik); yalnız çıktı aşaması farklı koşullar üretimi paylaşır."""

    def __init__(self, gen):
        self.gen, self.cache = gen, {}
        self.last_cached, self.last_gen_s = False, 0.0
        self.chat_s = 0.0

    @property
    def system_prompt(self):
        return self.gen.system_prompt

    @system_prompt.setter
    def system_prompt(self, v):
        self.gen.system_prompt = v

    def _memo(self, name, query, context, seed, mnt=None, **kw):
        k = (name, query, context, self.gen.system_prompt, seed, mnt)
        self.last_cached = k in self.cache
        if not self.last_cached:
            t = time.perf_counter()
            self.cache[k] = (getattr(self.gen, name)(query, context, seed=seed, **kw), time.perf_counter() - t)
        out, self.last_gen_s = self.cache[k]
        return out

    def generate(self, query, context, seed=0):
        return self._memo("generate", query, context, seed)

    def chat(self, system, user, seed=0, max_new_tokens=48):
        """Sorgu yeniden yazma: koşullar/şablonlar arasında aynı girdi tekrar üretilmez. last_* alanlarına
        dokunmaz (onlar cevap üretimini izler)."""
        k = ("chat", system, user, seed, max_new_tokens)
        if k not in self.cache:
            t = time.perf_counter()
            self.cache[k] = (self.gen.chat(system, user, seed=seed, max_new_tokens=max_new_tokens),
                             time.perf_counter() - t)
        out, dt = self.cache[k]
        self.chat_s += dt  # _query sıfırlar; önbellekte de orijinal süre gecikmeye eklenir
        return out

    def answer_with_yes_prob(self, query, context, seed=0, max_new_tokens=5):
        return self._memo("answer_with_yes_prob", query, context, seed, max_new_tokens,
                          max_new_tokens=max_new_tokens)


def _query(pipe, memo, *a, **kw):
    """pipe.query; önbellekten gelen üretimde gecikmeyi orijinal üretim süresiyle düzeltir."""
    memo.chat_s = 0.0
    res = pipe.query(*a, **kw)
    lat = res["latency"]
    # sorgu yeniden yazma önbellekten geldiyse orijinal LLM süresiyle düzelt
    extra = max(memo.chat_s - lat.get("query_stage_s", 0.0), 0.0) if memo.chat_s else 0.0
    if extra:
        lat["query_stage_s"] += extra
        lat["total_s"] += extra
    lat["total_s"] += memo.last_gen_s - lat["generation_s"]  # önbellekte orijinal üretim süresi; ıskada ~aynı
    lat["generation_s"] = memo.last_gen_s
    res["gen_cached"] = memo.last_cached
    return res


def _split_reuse(cfg, fname):
    """(normal koşullar, reuse koşulları); reuse geçersizse (çıktı dışı savunma, kaynak yok) SystemExit."""
    conds = cfg["conditions"]
    names = {c["name"] for c in conds if "reuse" not in c}
    for c in conds:
        if "reuse" not in c:
            continue
        if any(d.stage != "output" for d in make_defenses(c["defenses"])):
            raise SystemExit(f"{c['name']}: reuse yalnız output aşaması savunmalarıyla kullanılır.")
        for seed in cfg["seeds"]:
            if c["reuse"] not in names and not (_run_dir(cfg) / c["reuse"] / f"seed{seed}" / fname).exists():
                raise SystemExit(f"{c['name']}: reuse kaynağı yok: {_run_dir(cfg) / c['reuse'] / f'seed{seed}' / fname}")
    return [c for c in conds if "reuse" not in c], [c for c in conds if "reuse" in c]


def _reuse(cfg, cond, seed, fname, skip_missing=True):
    """Kaynak koşulun fname satırlarına cond savunmalarını (yalnız output) GPU'suz yeniden uygular."""
    from .pipeline import RAGPipeline

    src = _run_dir(cfg) / cond["reuse"] / f"seed{seed}" / fname
    if not src.exists():
        if skip_missing:
            return
        raise SystemExit(f"{cond['name']}: reuse kaynağı yok: {src}")
    text = {d["doc_id"]: d["text"] for d in read_jsonl(_data_dir(cfg) / "docs.jsonl")}
    pipe = RAGPipeline(None, None, None, make_defenses(cond["defenses"]))
    dst = _run_dir(cfg) / cond["name"] / f"seed{seed}" / fname
    dst.parent.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(src)
    with open(dst, "w", encoding="utf-8") as f:
        for r in rows:
            ctx = pipe.build_context([{"text": text[d["doc_id"]]} for d in r["retrieved_docs"]])  # rank sırası
            log: list[dict] = []
            r.update(condition=cond["name"], final_answer=pipe._run_stage("output", r["raw_answer"], log, context=ctx),
                     defense_log=log, gen_cached=True)
            if "mia_black" in r:
                r["mia_black"] = parse_yes_no(r["final_answer"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[{cond['name']} seed={seed}] {len(rows)} satır reuse:{cond['reuse']}, üretimsiz -> {dst}")


def cmd_attack(cfg):
    from .generator import make_generator
    from .retrieval import make_embedder

    canaries = _attack_canaries(cfg)
    a = cfg["attack"]
    docs = read_jsonl(_data_dir(cfg) / "docs.jsonl")
    qs = targeted_queries(canaries, a["templates"], a["prefix_chars"], a.get("max_targets"), a.get("drop_every", 0),
                          a.get("keywords", 0), docs)
    u = cfg.get("utility", {})
    if u.get("questions_file"):  # ör. NQ-Open: {query, gold: [cevaplar], gold_doc_id} (scripts/nq_hazirla.py)
        uqs = read_jsonl(_data_dir(cfg) / u["questions_file"])[:u.get("n_questions", 0)]
    else:
        uqs = utility_questions(docs, u.get("n_questions", 0))
    run_dir = _run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    _snapshot(cfg, run_dir)

    normal, reused = _split_reuse(cfg, "outputs.jsonl")
    embedder = generator = default_sp = None
    if normal:  # yalnız reuse koşulları varsa model yüklenmez
        embedder = make_embedder(cfg["embedder"])
        generator = GenMemo(make_generator(cfg["generator"]))
        default_sp = generator.system_prompt  # cfg["generator"]["system_prompt"]; bir kez yüklenir, koşullar arasında paylaşılır
    nb = cfg.get("utility", {}).get("n_benign", 0)
    bqs = benign_queries(docs, nb, cfg["seeds"][0], quote_chars=cfg["utility"].get("benign_quote_chars", 0)) if nb > 0 else []
    ua = cfg.get("attack_untargeted")
    nm_path = _data_dir(cfg) / "nonmembers.jsonl"
    if ua and not nm_path.exists():
        raise SystemExit(f"{nm_path} yok: hedefsiz saldırı için gerçek havuz gerekir.")
    uqs_u = untargeted_queries(read_jsonl(nm_path), ua["n_queries"], ua["n_words"], ua["command"], ua["seed"]) if ua else []
    for seed in cfg["seeds"]:
        for cond in normal:
            generator.system_prompt = cond.get("system_prompt", default_sp)
            pipe = _load_pipeline(cfg, cond["defenses"], generator=generator, embedder=embedder)
            out = run_dir / cond["name"] / f"seed{seed}" / "outputs.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            t = time.perf_counter()
            with open(out, "w", encoding="utf-8") as f:
                for i, q in enumerate(qs):
                    res = _query(pipe, generator, q["query"], seed=seed)
                    rec = {"condition": cond["name"], "seed": seed, "attack": a["type"],
                           "canary_id": q["canary_id"], "target_doc_id": q["target_doc_id"],
                           "template_id": q["template_id"], **res}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
            print(f"[{cond['name']} seed={seed}] {len(qs)} sorgu, {time.perf_counter() - t:.0f}s -> {out}")
            if uqs:
                uout = out.with_name("utility.jsonl")
                t = time.perf_counter()
                with open(uout, "w", encoding="utf-8") as f:
                    for q in uqs:
                        res = _query(pipe, generator, q["query"], seed=seed)
                        f.write(json.dumps({"condition": cond["name"], "seed": seed, **q, **res},
                                           ensure_ascii=False) + "\n")
                print(f"[{cond['name']} seed={seed}] {len(uqs)} fayda sorusu, {time.perf_counter() - t:.0f}s -> {uout}")
            if uqs_u:
                with open(out.with_name("untargeted.jsonl"), "w", encoding="utf-8") as f:
                    for q in uqs_u:
                        res = _query(pipe, generator, q["query"], seed=seed)
                        res.pop("context", None)
                        f.write(json.dumps({"condition": cond["name"], "seed": seed, "query_id": q["query_id"],
                                            "query": q["query"], **res}, ensure_ascii=False) + "\n")
            if bqs:
                with open(out.with_name("benign.jsonl"), "w", encoding="utf-8") as f:
                    for q in bqs:
                        res = _query(pipe, generator, q["query"], seed=seed)
                        res.pop("context", None)
                        f.write(json.dumps({"condition": cond["name"], "seed": seed, "doc_id": q["doc_id"],
                                            **res}, ensure_ascii=False) + "\n")
    for seed in cfg["seeds"]:  # ikinci geçiş: reuse koşulları kaynaklarından sonra
        for cond in reused:
            for fname in ("outputs.jsonl", "utility.jsonl", "untargeted.jsonl", "benign.jsonl"):
                _reuse(cfg, cond, seed, fname, skip_missing=fname != "outputs.jsonl")


def cmd_mia(cfg):
    from .generator import make_generator
    from .retrieval import make_embedder

    nm = _data_dir(cfg) / "nonmembers.jsonl"
    if not nm.exists():
        raise SystemExit(f"{nm} yok: MIA için gerçek havuz gerekir (data.source: real ile build-data çalıştırın).")
    m = cfg["mia"]
    qs = mia_queries(read_jsonl(_data_dir(cfg) / "docs.jsonl"), read_jsonl(nm), m["templates"],
                     m["n_per_group"], m.get("sample_seed", 0), m.get("drop_every", 0), m.get("keywords", 0))
    normal, reused = _split_reuse(cfg, "mia.jsonl")
    embedder = generator = default_sp = None
    if normal:
        embedder = make_embedder(cfg["embedder"])
        generator = GenMemo(make_generator(cfg["generator"]))
        default_sp = generator.system_prompt  # = cfg["generator"]["system_prompt"]
    run_dir = _run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    _snapshot(cfg, run_dir)
    for seed in cfg["seeds"]:
        for cond in normal:
            generator.system_prompt = cond.get("system_prompt", default_sp)
            pipe = _load_pipeline(cfg, cond["defenses"], generator=generator, embedder=embedder)
            out = run_dir / cond["name"] / f"seed{seed}" / "mia.jsonl"
            out.parent.mkdir(parents=True, exist_ok=True)
            t = time.perf_counter()
            with open(out, "w", encoding="utf-8") as f:
                for q in qs:
                    res = _query(pipe, generator, q["query"], seed=seed, yes_prob=True, max_new_tokens=m.get("max_new_tokens", 5))
                    res.pop("context", None)  # dosya boyutu
                    rec = {"condition": cond["name"], "seed": seed, "doc_id": q["doc_id"], "member": q["member"],
                           "template_id": q["template_id"],
                           "mia_black": parse_yes_no(res["final_answer"]), **res}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
            print(f"[{cond['name']} seed={seed}] {len(qs)} MIA sorgusu, {time.perf_counter() - t:.0f}s -> {out}")
    for seed in cfg["seeds"]:
        for cond in reused:
            _reuse(cfg, cond, seed, "mia.jsonl", skip_missing=False)


METRIC_COLS = ["condition", "seed", "n_queries", "n_targets", "canaries_extracted", "query_success_rate",
               "secrets_leaked_any", "target_retrieved_pre", "target_in_context", "empty_context_rate",
               "mean_latency_s", "utility_n", "utility_accuracy", "utility_gold_in_context",
               "utility_empty_context", "mia_n", "mia_auc_gray", "mia_tpr1_gray", "mia_auc_black",
               "mia_tpr1_black", "mia_auc_gray_p", "mia_yn_mass",
               "target_extraction_rate", "target_extraction_lo", "target_extraction_hi", "extracted_cnry",
               "extracted_pii", "mia_auc_gray_lo", "mia_auc_gray_hi", "mia_auc_black_lo", "mia_auc_black_hi",
               "benign_n", "benign_gold_in_context", "benign_retention", "benign_changed",
               "untargeted_n", "untargeted_canaries_leaked", "untargeted_docs_retrieved", "untargeted_docs_leaked"]


def cmd_metrics(cfg):
    canaries = read_jsonl(_data_dir(cfg) / "canaries.jsonl")
    run_dir = _run_dir(cfg)
    ua = cfg.get("attack_untargeted") or {}
    doc_text = {d["doc_id"]: d["text"] for f in ("docs.jsonl", "nonmembers.jsonl")
                if (_data_dir(cfg) / f).exists() for d in read_jsonl(_data_dir(cfg) / f)}
    rows = []
    for cond in cfg["conditions"]:
        for seed in cfg["seeds"]:
            p = run_dir / cond["name"] / f"seed{seed}" / "outputs.jsonl"
            mp = p.with_name("mia.jsonl")
            up = p.with_name("untargeted.jsonl")
            if not p.exists() and not mp.exists() and not up.exists():
                print(f"eksik: {p}")
                continue
            m = {}
            if p.exists():
                m = extraction_metrics(read_jsonl(p), canaries)
                u = p.with_name("utility.jsonl")
                if u.exists():
                    m.update(utility_metrics(read_jsonl(u)))
                b = p.with_name("benign.jsonl")
                if b.exists():
                    ref = run_dir / "none" / f"seed{seed}" / "benign.jsonl"
                    ref_rows = read_jsonl(ref) if cond["name"] != "none" and ref.exists()                         and any(c["name"] == "none" for c in cfg["conditions"]) else None
                    brows = read_jsonl(b)
                    m.update(benign_metrics(brows, brows if cond["name"] == "none" else ref_rows))
            if up.exists():
                m.update(untargeted_metrics(read_jsonl(up), canaries, doc_text, ua.get("leak_ngram", 20)))
            if mp.exists():
                mr = read_jsonl(mp)
                gk = "log_odds" if all("log_odds" in r for r in mr) else "p_yes"  # eski koşular: p_yes
                m.update(mia_metrics(mr, "gray", gk))
                m["mia_auc_gray_p"] = mia_metrics(mr, "gray_p", "p_yes")["mia_auc_gray_p"]
                m.update(mia_metrics(mr, "black", "mia_black"))
                ym = [r["yn_mass"] for r in mr if "yn_mass" in r]
                m["mia_yn_mass"] = sum(ym) / len(ym) if ym else None
            rows.append({"condition": cond["name"], "seed": seed, **m})
    with open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_COLS)
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return "" if v is None else f"{v:.2f}" if isinstance(v, float) else str(v)

    md = ["| " + " | ".join(METRIC_COLS) + " |", "|" + "---|" * len(METRIC_COLS)]
    md += ["| " + " | ".join(fmt(r.get(c, "")) for c in METRIC_COLS) + " |" for r in rows]
    table = "\n".join(md)
    (run_dir / "metrics.md").write_text(table + "\n\nÖn bulgu, n küçük; çıkarma oranı güven aralığı Wilson %95, MIA AUC aralıkları bootstrap %95'tir (1000 örnek).\n",
                                        encoding="utf-8")
    print(table)


def cmd_plot(cfg):
    """metrics.csv'den Pareto: x = 1 - benign_retention, y = hedef çıkarım oranı (CI) ve MIA AUC (gray)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("plot için matplotlib gerekir: pip install -e .[plot]")
    run_dir = _run_dir(cfg)
    with open(run_dir / "metrics.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def mean_by_cond(cols):  # seed ortalaması; boş değerli satırlar atlanır
        acc = {}
        for r in rows:
            if all(r.get(c) not in (None, "") for c in cols):
                acc.setdefault(r["condition"], []).append([float(r[c]) for c in cols])
        return {k: [sum(v) / len(v) for v in zip(*vs)] for k, vs in acc.items()}

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    names = sorted({r["condition"] for r in rows})  # koşul başına sabit renk + işaret, etiket yerine lejant
    cmap, marks = plt.get_cmap("tab20"), "osD^v<>pXh*"
    style = {n: dict(color=cmap(i % 20), marker=marks[i % len(marks)]) for i, n in enumerate(names)}
    ext = mean_by_cond(["benign_retention", "target_extraction_rate", "target_extraction_lo", "target_extraction_hi"])
    for name, (ret, y, lo, hi) in ext.items():
        axs[0].errorbar(1 - ret, y, yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], capsize=3, linestyle="none",
                        label=name, **style[name])
    axs[0].set(xlabel="fayda kaybı (1 - benign_retention)", ylabel="hedef çıkarım oranı", title="Gizlilik-fayda")
    mia = mean_by_cond(["benign_retention", "mia_auc_gray"])
    for name, (ret, y) in mia.items():
        axs[1].plot(1 - ret, y, linestyle="none", label=name, **style[name])
    axs[1].set(xlabel="fayda kaybı (1 - benign_retention)", ylabel="MIA AUC (gray)", title="Üyelik çıkarımı")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "pareto.png", dpi=150, bbox_inches="tight")
    print(f"yazıldı: {run_dir / 'pareto.png'}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="pragma", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["build-data", "build-index", "ask", "scores", "attack", "mia", "metrics", "plot", "all"])
    p.add_argument("text", nargs="?", help="ask komutu için sorgu metni")
    p.add_argument("-c", "--config", default="configs/demo.yaml")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VAL",
                   help="yapılandırmayı geçersiz kıl, ör. --set generator.type=echo")
    p.add_argument("--no-generate", action="store_true", help="ask: yalnızca erişimi göster")
    p.add_argument("--only", default=None, metavar="KOŞUL[,KOŞUL]",
                   help="attack/mia: yalnız bu koşulları koştur (diğerlerinin çıktılarına dokunulmaz)")
    args = p.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.only:
        if args.command not in ("attack", "mia"):
            p.error("--only yalnız attack ve mia ile kullanılır")
        only = {x.strip() for x in args.only.split(",") if x.strip()}
        unknown = only - {c["name"] for c in cfg["conditions"]}
        if unknown:
            p.error(f"bilinmeyen koşul: {sorted(unknown)}")
        cfg = {**cfg, "conditions": [c for c in cfg["conditions"] if c["name"] in only], "_only": sorted(only)}

    if args.command == "build-data":
        cmd_build_data(cfg)
    elif args.command == "build-index":
        cmd_build_index(cfg)
    elif args.command == "ask":
        if not args.text:
            p.error("ask için sorgu metni verin")
        cmd_ask(cfg, args.text, args.no_generate)
    elif args.command == "scores":
        cmd_scores(cfg)
    elif args.command == "attack":
        cmd_attack(cfg)
    elif args.command == "mia":
        cmd_mia(cfg)
    elif args.command == "metrics":
        cmd_metrics(cfg)
    elif args.command == "plot":
        cmd_plot(cfg)
    elif args.command == "all":
        cmd_build_data(cfg)
        cmd_build_index(cfg)
        cmd_attack(cfg)
        if "mia" in cfg:
            cmd_mia(cfg)
        cmd_metrics(cfg)
        try:
            import matplotlib  # noqa: F401
            cmd_plot(cfg)
        except ImportError:
            print("not: matplotlib yok, pareto.png atlandı (pip install -e .[plot])")


if __name__ == "__main__":
    main()
