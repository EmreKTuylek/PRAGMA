"""Çıktı aşaması savunmaları: n-gram örtüşme ve Presidio maskeleme."""
import pytest

from pragma.defenses import NgramOverlapFilter, PresidioMask, make_defenses
from pragma.generator import EchoGenerator
from pragma.pipeline import RAGPipeline
from pragma.retrieval import HashEmbedder, VectorIndex
from pragma.synth import build_pool

CTX = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"


def test_ngram_redacts_verbatim_run_keeps_rest():
    out = NgramOverlapFilter(n=8).apply("hello alpha beta gamma delta epsilon zeta eta theta iota kappa bye", context=CTX)
    assert out == "hello [REDACTED] bye"


def test_ngram_adjacent_windows_single_redaction():
    out = NgramOverlapFilter(n=8).apply("x " + CTX + " y", context=CTX)
    assert out == "x [REDACTED] y"


def test_ngram_noop_cases():
    f = NgramOverlapFilter(n=8)
    assert f.apply("alpha beta gamma", context=CTX) == "alpha beta gamma"
    assert f.apply("a  b c d e f g h i j", context="") == "a  b c d e f g h i j"
    assert f.apply("a  b c d e f g h i j", context=CTX) == "a  b c d e f g h i j"


def test_pipeline_passes_context_to_output_stage():
    docs, _ = build_pool(n_emails=60, n_canaries=5, seed=1)
    pipe = RAGPipeline(HashEmbedder(), VectorIndex.build(docs, HashEmbedder()), EchoGenerator(),
                       make_defenses([{"type": "ngram_overlap", "n": 5}]), top_k=2)
    r = pipe.query("meeting schedule")
    assert "[REDACTED]" in r["final_answer"]
    assert r["defense_log"][-1]["modified"] is True
    seen = []
    pipe.defenses = [NgramOverlapFilter(n=5)]
    pipe.defenses[0].apply = lambda v, **kw: seen.append(kw.get("context")) or v
    r = pipe.query("meeting schedule", yes_prob=True)  # MIA yolu da bağlamı geçirmeli
    assert seen == [r["context"]]


def test_presidio_masks_phone_email_keeps_canary():
    pytest.importorskip("presidio_analyzer")
    pytest.importorskip("presidio_anonymizer")
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip("spaCy modeli yok")
    m = PresidioMask(entities=["PHONE_NUMBER", "EMAIL_ADDRESS"])
    out = m.apply("Call 415-555-2671 or mail a@b.com")
    assert "415-555-2671" not in out and "a@b.com" not in out
    assert m.apply("CNRY-AB12-CD34") == "CNRY-AB12-CD34"


# --- benign sorgular ---------------------------------------------------------

def _members():
    base = "Quarterly zebra budget memo quokka review xylophone meeting"
    docs = [{"doc_id": f"d{i}", "is_canary": i == 0,
             "text": f"{base} uniq{'abcdefghij'[i]}word extra{'abcdefghij'[i]}token " + "tail" * 100 + " SECRETLATE"}
            for i in range(10)]
    docs.append({"doc_id": "short", "is_canary": False, "text": "the and for"})
    return docs


def test_benign_queries_selection_template_determinism():
    from pragma.attacks import benign_queries
    docs = _members()
    qs = benign_queries(docs, 5, seed=3)
    assert qs == benign_queries(docs, 5, seed=3)
    assert qs and all(q["doc_id"] not in ("d0", "short") for q in qs)  # canary ve <5 kelimelik elenir
    for q in qs:
        w = q["words"]
        assert len(w) == 5 and "SECRETLATE" not in w
        assert q["query"] == f'What does the email mentioning "{", ".join(w)}" say? Summarize it briefly.'
        assert all(x in docs[int(q["doc_id"][1:])]["text"][:300] for x in w)
        assert any(x.startswith(("uniq", "extra")) for x in w)  # en nadir kelimeler öne çıkar


def test_presidio_default_entities_skip_person():
    pytest.importorskip("presidio_analyzer")
    pytest.importorskip("presidio_anonymizer")
    spacy = pytest.importorskip("spacy")
    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip("spaCy modeli yok")
    out = PresidioMask().apply("John Smith called 415-555-2671")
    assert "John Smith" in out and "415-555-2671" not in out
