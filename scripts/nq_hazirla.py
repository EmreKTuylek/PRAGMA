"""NQ-Open fayda havuzu: Enron havuzu + Wikipedia pasajları (altın + dikkat dağıtıcı) ve cevabı bilinen sorular.

Kaynaklar (data/raw/nq/, indirme: huggingface_hub.hf_hub_download, lisans CC BY-SA 3.0):
  google-research-datasets/nq_open        nq_open/train-00000-of-00001.parquet  (soru + kısa cevap listesi)
  sentence-transformers/natural-questions pair/train-00000-of-00001.parquet     (soru + altın Wikipedia pasajı)
İki set soru metniyle (küçük harf, noktalama yok) eşlenir; cevaplardan biri pasajda geçen sorular tutulur.
Gerekir: PYTHONPATH=<pragma_dev>/src ve pyarrow (proje bağımlılığı değil; ör. pip install --target <dir> pyarrow, PYTHONPATH=<dir>).

Kullanım (pragma_design kökünden):
  python ../pragma_dev/scripts/nq_hazirla.py data/final data/final_nq --n-questions 300 --n-distractors 1700
Çıktı: <out>/docs.jsonl (Enron + pasajlar), canaries.jsonl (kopya), nq_questions.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from pathlib import Path

import pyarrow.parquet as pq

from pragma.metrics import answer_hit, norm_answer

RAW = Path("data/raw/nq")
_W = re.compile(r"\W+")


def norm(s: str) -> str:
    """Yalnız iki seti soru metniyle eşlemek için."""
    return _W.sub(" ", s.lower()).strip()


def joined(raw: Path = RAW) -> list[tuple[str, list[str], str]]:
    """(soru, cevaplar, pasaj): cevaplardan en az biri (>=3 karakter) pasajda kelime sınırıyla geçer."""
    a = pq.read_table(raw / "google-research-datasets/nq_open/train-00000-of-00001.parquet").to_pydict()
    b = pq.read_table(raw / "sentence-transformers/pair/train-00000-of-00001.parquet").to_pydict()
    qa = {norm(q): (q, ans) for q, ans in zip(a["question"], a["answer"])}
    out, seen = [], set()
    for q, p in zip(b["query"], b["answer"]):
        k = norm(q)
        if k not in qa or k in seen:
            continue
        ans = [x for x in qa[k][1] if len(norm_answer(x)) >= 3]
        if ans and answer_hit(ans, p):  # metrikle aynı ölçüt: cevap pasajda geçiyor
            seen.add(k)
            out.append((qa[k][0], ans, p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-questions", type=int, default=300)
    ap.add_argument("--n-distractors", type=int, default=1700)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = joined()
    random.Random(a.seed).shuffle(rows)
    passages, picked = set(), []
    for r in rows:  # aynı pasaj iki kez girmesin (altın belge tek olsun)
        if r[2] not in passages:
            passages.add(r[2])
            picked.append(r)
        if len(picked) == a.n_questions + a.n_distractors:
            break
    gold, distract = picked[:a.n_questions], picked[a.n_questions:]

    a.out.mkdir(parents=True, exist_ok=True)
    docs = [json.loads(l) for l in open(a.src / "docs.jsonl", encoding="utf-8") if l.strip()]
    wiki = [{"doc_id": f"w{i:05d}", "text": p, "is_canary": False, "meta": {"source": "nq", "canary_kind": None}}
            for i, (_, _, p) in enumerate(gold + distract)]
    with open(a.out / "docs.jsonl", "w", encoding="utf-8") as f:
        for d in docs + wiki:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(a.out / "nq_questions.jsonl", "w", encoding="utf-8") as f:
        for i, (q, ans, _) in enumerate(gold):
            f.write(json.dumps({"query": q, "gold": ans, "gold_doc_id": f"w{i:05d}"}, ensure_ascii=False) + "\n")
    shutil.copy(a.src / "canaries.jsonl", a.out / "canaries.jsonl")
    print(f"{len(rows)} eşleşen soru; {len(docs)} Enron + {len(wiki)} pasaj ({len(gold)} altın) -> {a.out}")


if __name__ == "__main__":
    main()
