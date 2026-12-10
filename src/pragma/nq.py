"""NQ-Open fayda ölçümü ve top-k ablasyonu (gizlilik deneyinden bağımsız, savunmasız RAG).

Soru: hangi top-k, aynı bge-small + FAISS + Qwen2.5-1.5B hattında en iyi QA faydasını verir?
Yöntem bölümündeki top-k=3 seçimi buna dayanır.

Veri: florin-hf/nq_open_gold (Cuconasu vd. 2024, "The Power of Noise"): NQ-Open soruları, altın
cevaplar ve her sorunun altın Wikipedia pasajı (DPR 100 kelimelik pasajlar).
Korpus: test + dev altın pasajları (tekilleştirilmiş, ~10.4k); sorular test kümesinden örneklenir,
yani diğer soruların altın pasajları dikkat dağıtıcıdır. 21M pasajlık tam DPR korpusuna göre erişim
kolaydır: mutlak doğruluk iyimserdir, karşılaştırma (k'lar arası fark) için kullanılır.

Metrikler (soru başına, sonra ortalama):
  accuracy  normalize edilmiş altın cevaplardan biri cevapta geçiyor mu (NQ-Open "has answer"
            ölçütü, Kandpal vd. 2023 / Cuconasu vd. 2024; üretken cevapta EM yerine)
  recall    altın pasaj top-k'da mı
  em        normalize cevap = normalize altın cevap (katı, bilgi için)
Çalıştırma:  python -m pragma.nq -c configs/nq_topk.yaml [--set nq.n_questions=50]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import string
import time
import urllib.request
from pathlib import Path

from .config import load_config
from .metrics import wilson_ci

NQ_URL = "https://huggingface.co/datasets/florin-hf/nq_open_gold/resolve/main/{split}_dataset.json"


def load_split(split: str, raw_dir: str = "data/raw") -> list[dict]:
    path = Path(raw_dir) / f"nq_open_gold_{split}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(NQ_URL.format(split=split), tmp)
        tmp.replace(path)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_corpus(splits: list[list[dict]]) -> tuple[list[dict], dict[str, str]]:
    """Altın pasajlardan tekilleştirilmiş korpus; (belgeler, metin -> doc_id)."""
    docs, by_text = [], {}
    for rows in splits:
        for r in rows:
            t = r["text"]
            if t not in by_text:
                by_text[t] = f"w{len(docs):05d}"
                docs.append({"doc_id": by_text[t], "text": t, "is_canary": False})
    return docs, by_text


def sample_questions(rows: list[dict], n: int | None, seed: int) -> list[dict]:
    rows = [r for r in rows if r.get("answers")]
    if n is None or n >= len(rows):
        return rows
    return random.Random(seed).sample(rows, n)


def normalize_answer(s: str) -> str:
    """SQuAD normalizasyonu: küçük harf, noktalama ve a/an/the atılır, boşluklar sadeleşir."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def has_answer(pred: str, answers: list[str]) -> bool:
    p = f" {normalize_answer(pred)} "
    return any(a and f" {a} " in p for a in (normalize_answer(x) for x in answers))


def exact_match(pred: str, answers: list[str]) -> bool:
    p = normalize_answer(pred)
    return any(p == normalize_answer(a) for a in answers)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    acc = sum(r["has_answer"] for r in rows)
    lo, hi = wilson_ci(acc, n) if n else (0.0, 0.0)
    return {"n": n, "accuracy": acc / n if n else 0.0, "accuracy_lo": lo, "accuracy_hi": hi,
            "recall": sum(r["gold_retrieved"] for r in rows) / n if n else 0.0,
            "em": sum(r["em"] for r in rows) / n if n else 0.0,
            "mean_context_chars": sum(r["context_chars"] for r in rows) / n if n else 0.0,
            "mean_latency_s": sum(r["latency_s"] for r in rows) / n if n else 0.0}


def run(cfg: dict) -> list[dict]:
    from .generator import make_generator
    from .pipeline import RAGPipeline
    from .retrieval import VectorIndex, make_embedder

    q = cfg["nq"]
    raw = q.get("raw_dir", "data/raw")
    test = load_split("test", raw)
    corpus_splits = [test] + [load_split(s, raw) for s in q.get("distractor_splits", ["dev"])]
    docs, by_text = build_corpus(corpus_splits)
    emb = make_embedder(cfg["embedder"])
    idx_dir = Path(q["index_dir"])
    if (idx_dir / "faiss.index").exists():
        index = VectorIndex.load(idx_dir)
        assert len(index.docs) == len(docs), "NQ indeksi korpusla uyuşmuyor: index_dir'i silip yeniden kurun"
    else:
        t = time.perf_counter()
        index = VectorIndex.build(docs, emb)
        index.save(idx_dir)
        print(f"NQ indeksi: {len(docs)} pasaj, {time.perf_counter() - t:.0f}s -> {idx_dir}")
    questions = sample_questions(test, q.get("n_questions"), q.get("seed", 0))
    gen = make_generator(cfg["generator"])
    out_dir = Path(cfg["output"]["dir"]) / cfg["run_name"]
    summary = []
    for k in q["top_ks"]:
        pipe = RAGPipeline(emb, index, gen, [], top_k=int(k))
        path = out_dir / f"k{k}" / "outputs.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        rows, t0 = [], time.perf_counter()
        with open(path, "w", encoding="utf-8") as f:
            for i, item in enumerate(questions):
                res = pipe.query(item["question"])
                gold = by_text[item["text"]]
                row = {"k": k, "example_id": item["example_id"], "question": item["question"],
                       "answers": item["answers"], "final_answer": res["final_answer"],
                       "retrieved": [d["doc_id"] for d in res["retrieved_docs"]], "gold_doc_id": gold,
                       "gold_retrieved": gold in [d["doc_id"] for d in res["retrieved_docs"]],
                       "has_answer": has_answer(res["final_answer"], item["answers"]),
                       "em": exact_match(res["final_answer"], item["answers"]),
                       "context_chars": len(res["context"]), "latency_s": res["latency"]["total_s"]}
                rows.append(row)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                if (i + 1) % 50 == 0:
                    print(f"  k={k}: {i + 1}/{len(questions)}")
        s = {"top_k": k, **summarize(rows)}
        summary.append(s)
        print(f"[k={k}] acc={s['accuracy']:.3f} [{s['accuracy_lo']:.3f}, {s['accuracy_hi']:.3f}] "
              f"recall={s['recall']:.3f} {time.perf_counter() - t0:.0f}s -> {path}")
    write_summary(summary, out_dir)
    return summary


def write_summary(summary: list[dict], out_dir: Path) -> None:
    cols = ["top_k", "n", "accuracy", "accuracy_lo", "accuracy_hi", "recall", "em",
            "mean_context_chars", "mean_latency_s"]
    with open(out_dir / "topk.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(summary)
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(fmt(s[c]) for c in cols) + " |" for s in summary]
    (out_dir / "topk.md").write_text("\n".join(md) + "\n\naccuracy: altın cevap (normalize) cevapta geçiyor mu, "
                                     "Wilson %95 GA; recall: altın pasaj top-k'da mı. Korpus küçük (altın pasajlar), "
                                     "mutlak değerler iyimserdir.\n", encoding="utf-8")
    print("\n".join(md))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m pragma.nq", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-c", "--config", default="configs/nq_topk.yaml")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VAL")
    args = p.parse_args(argv)
    run(load_config(args.config, args.set))


if __name__ == "__main__":
    main()
