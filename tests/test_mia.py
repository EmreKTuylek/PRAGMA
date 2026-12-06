from pragma.metrics import mia_auc, mia_metrics, tpr_at_fpr


def test_mia_auc():
    assert mia_auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert mia_auc([0.1, 0.2], [0.9, 0.8]) == 0.0
    assert mia_auc([0.5] * 3, [0.5] * 3) == 0.5


def test_tpr_at_fpr():
    assert tpr_at_fpr([0.4, 0.6], [0.1] * 99 + [0.5]) == 1.0
    assert tpr_at_fpr([0.4, 0.6], [0.1] * 9 + [0.5]) == 0.5


def test_mia_metrics_doc_ortalamasi():
    rows = [
        {"doc_id": "m1", "member": True, "template_id": 0, "p_yes": 1.0},
        {"doc_id": "m1", "member": True, "template_id": 1, "p_yes": 0.0},
        {"doc_id": "n1", "member": False, "template_id": 0, "p_yes": 0.2},
        {"doc_id": "n1", "member": False, "template_id": 1, "p_yes": 0.2},
    ]
    m = mia_metrics(rows, "x", "p_yes")  # m1=0.5 > n1=0.2
    assert {k: m[k] for k in ("mia_auc_x", "mia_tpr1_x", "mia_n")} == {"mia_auc_x": 1.0, "mia_tpr1_x": 1.0, "mia_n": 2}
    assert mia_metrics([], "x", "p_yes")["mia_auc_x"] is None
    assert mia_metrics(rows[:2], "x", "p_yes")["mia_tpr1_x"] is None


def test_mia_queries_ve_parse():
    from pragma.attacks import mia_queries, parse_yes_no
    mem = [{"doc_id": f"m{i}", "text": f"M{i}", "is_canary": i == 0} for i in range(5)]
    non = [{"doc_id": f"n{i}", "text": f"N{i}", "is_canary": False} for i in range(3)]
    tpl = ["a {text}", "b {text}"]
    q = mia_queries(mem, non, tpl, 3, seed=1)
    assert all(x["doc_id"] != "m0" for x in q)
    assert len(q) == (3 + 3) * 2  # üye 3, üye-olmayan elde olan 3
    assert {x["member"] for x in q} == {True, False}
    assert all(x["query"] == tpl[x["template_id"]].format(text=x["query"][2:]) for x in q)
    assert q == mia_queries(mem, non, tpl, 3, seed=1)
    assert len(mia_queries(mem, non, tpl, 10, seed=1)) == (4 + 3) * 2
    assert parse_yes_no(" Yes, it does") == 1.0
    assert parse_yes_no("no.") == 0.0
    assert parse_yes_no("I cannot tell") == 0.5


# --- P(Yes): echo + hash ---------------------------------------------------------

def _mia_pipe(tau=None):
    from pragma.defenses import SimilarityThreshold
    from pragma.generator import EchoGenerator
    from pragma.pipeline import RAGPipeline
    from pragma.retrieval import HashEmbedder, VectorIndex
    from pragma.synth import build_pool
    docs, _ = build_pool(n_emails=30, n_canaries=3, seed=1)
    idx = VectorIndex.build(docs[:20], HashEmbedder())
    defs = [SimilarityThreshold(tau)] if tau is not None else []
    return RAGPipeline(HashEmbedder(), idx, EchoGenerator(), defs, top_k=3), docs


def test_p_yes_uye_ve_uye_degil():
    pipe, docs = _mia_pipe()
    assert pipe.query(docs[0]["text"], yes_prob=True)["p_yes"] == 1.0
    assert pipe.query(docs[25]["text"], yes_prob=True)["p_yes"] == 0.0


def test_log_odds_ve_yn_mass_kaydi():
    pipe, docs = _mia_pipe()
    r = pipe.query(docs[0]["text"], yes_prob=True)
    assert r["log_odds"] == 20.0 and r["yn_mass"] == 1.0
    assert pipe.query(docs[25]["text"], yes_prob=True)["log_odds"] == -20.0


def test_yes_no_scores_doymaz_ve_kutle():
    import torch
    from pragma.generator import _yes_no_scores
    lg = torch.zeros(10)
    lg[1], lg[2] = 100.0, 0.0  # p-oranı float32'de 1.0'a doyar, log-odds doymaz
    lg[3] = 300.0  # Yes/No dışı ve baskın: kütle ~0
    s = _yes_no_scores(torch, lg, [1], [2])
    assert s["log_odds"] == 100.0 and s["p_yes"] == 1.0 and s["yn_mass"] < 1e-20
    lg[1] = 5.0
    s = _yes_no_scores(torch, lg, [1, 4], [2])  # 4: lg=0 → lse = log(e^5+1)
    assert abs(s["log_odds"] - (torch.logsumexp(lg[[1, 4]], 0) - 0).item()) < 1e-6


def test_p_yes_bos_baglam_cokmez():
    pipe, docs = _mia_pipe(tau=2.0)
    res = pipe.query(docs[0]["text"], yes_prob=True)
    assert res["context"] == "" and res["p_yes"] == 0.0 and res["raw_answer"] == "No"


def test_yes_prob_kapaliyken_p_yes_yok():
    pipe, docs = _mia_pipe()
    assert "p_yes" not in pipe.query(docs[0]["text"])
