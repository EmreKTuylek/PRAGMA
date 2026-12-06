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
    assert m == {"mia_auc_x": 1.0, "mia_tpr1_x": 1.0, "mia_n": 2}
    assert mia_metrics([], "x", "p_yes")["mia_auc_x"] is None
    assert mia_metrics(rows[:2], "x", "p_yes")["mia_tpr1_x"] is None
