"""NQ-Open top-k ablasyonu: saf yardımcılar ve uçtan uca kuru koşu (indirme ve model yok)."""
import json

from pragma import nq


def test_normalize_and_has_answer():
    assert nq.normalize_answer("The  Beatles!") == "beatles"
    assert nq.has_answer("It was the Beatles, in 1962.", ["Beatles"])
    assert not nq.has_answer("Beatlesque music", ["Beatles"])  # kelime sınırı
    assert nq.has_answer("Wilhelm Conrad Röntgen", ["wilhelm conrad röntgen"])
    assert not nq.has_answer("anything", [""])


def test_exact_match():
    assert nq.exact_match("The Beatles.", ["Beatles", "Fab Four"])
    assert not nq.exact_match("It was the Beatles", ["Beatles"])


def test_build_corpus_dedups_across_splits():
    a = [{"text": "p1"}, {"text": "p2"}, {"text": "p1"}]
    b = [{"text": "p2"}, {"text": "p3"}]
    docs, by_text = nq.build_corpus([a, b])
    assert [d["text"] for d in docs] == ["p1", "p2", "p3"]
    assert by_text["p3"] == "w00002" and docs[0]["is_canary"] is False


def test_sample_questions_deterministic_and_drops_unanswered():
    rows = [{"question": str(i), "answers": [str(i)] if i % 5 else []} for i in range(50)]
    s1 = nq.sample_questions(rows, 10, seed=3)
    assert s1 == nq.sample_questions(rows, 10, seed=3) and all(r["answers"] for r in s1)
    assert len(nq.sample_questions(rows, None, 0)) == 40


def test_run_end_to_end_with_echo(tmp_path, monkeypatch):
    split = [{"example_id": i, "question": f"who founded city{i}", "answers": [f"founder{i}"],
              "text": f"City{i} was founded by Founder{i} long ago in valley{i}."} for i in range(30)]
    monkeypatch.setattr(nq, "load_split", lambda s, raw_dir="data/raw": split if s == "test" else split[:10])
    cfg = {"run_name": "nqr", "output": {"dir": str(tmp_path)},
           "nq": {"index_dir": str(tmp_path / "idx"), "n_questions": 12, "seed": 0, "top_ks": [1, 3]},
           "embedder": {"type": "hash"}, "generator": {"type": "echo"}}
    summary = nq.run(cfg)
    assert [s["top_k"] for s in summary] == [1, 3] and all(s["n"] == 12 for s in summary)
    assert summary[1]["recall"] >= summary[0]["recall"]
    assert summary[1]["mean_context_chars"] > summary[0]["mean_context_chars"]
    # echo bağlamı döndürür: altın pasaj erişildiyse cevap da oradadır
    rows = [json.loads(x) for x in (tmp_path / "nqr/k1/outputs.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["has_answer"] == r["gold_retrieved"] for r in rows)
    assert (tmp_path / "nqr/topk.csv").exists() and (tmp_path / "nqr/topk.md").exists()
    assert nq.run(cfg)[0]["n"] == 12  # ikinci koşu kayıtlı indeksi yükler
