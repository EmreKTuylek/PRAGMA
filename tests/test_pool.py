import random

import pytest

from pragma.attacks import safe_prefix
from pragma.pool import build_real_pool, clean_email, plant_canary

RAW = ("Message-ID: <1.JavaMail@thyme>\nDate: Mon, 14 May 2001\nFrom: a@enron.com\n"
       "Subject: Gas desk\n\n" + "Body line about the west desk schedule. " * 12 +
       "\n-----Original Message-----\nFrom: b@enron.com\nold quoted text")


def test_clean_keeps_subject_and_body_drops_headers_and_quotes():
    out = clean_email(RAW, min_chars=100, max_chars=5000)
    assert out.startswith("Subject: Gas desk\n\n")
    assert "Message-ID" not in out and "old quoted text" not in out


def test_clean_rejects_too_short_and_too_long():
    assert clean_email("Subject: x\n\nhi", min_chars=100, max_chars=5000) is None
    assert clean_email(RAW, min_chars=100, max_chars=50) is None


def test_clean_headerless_lotus_reply_cut():
    raw = ("Chris,\n\n" + "Thanks for the invitation to the meeting. " * 5 +
           '\n"Chris Strickland" <chris@lacimagroup.com> on 02/06/2001 02:20:52 AM\n'
           "quoted text here")
    out = clean_email(raw, min_chars=50, max_chars=5000)
    assert out.startswith("Chris,") and not out.startswith("Subject:")
    assert "quoted text" not in out and "Strickland" not in out


def test_clean_text_starting_with_forward_marker_is_none():
    raw = "---------------------- Forwarded by Vince J Kaminski/HOU/ECT on 05/01/2001\n" + "x " * 100
    assert clean_email(raw, min_chars=10, max_chars=5000) is None


HOST = "Subject: Gas desk\n\n" + "Body line about the west desk schedule. " * 10


def test_planted_secret_is_at_end_once_and_outside_prefix():
    for kind, secret in [("cnry", "CNRY-AB12-CD34"), ("PHONE_NUMBER", "+1-555-201-3344")]:
        out = plant_canary(HOST, secret, kind, random.Random(0))
        assert out.startswith(HOST.rstrip())
        assert out.count(secret) == 1
        assert out.index(secret) > len(HOST.rstrip())
        assert secret not in safe_prefix(out, secret, 300)


def test_templates_vary_with_rng():
    outs = {plant_canary(HOST, "CNRY-AB12-CD34", "cnry", random.Random(s)) for s in range(20)}
    assert len(outs) >= 3


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        plant_canary(HOST, "x", "NOPE", random.Random(0))


@pytest.fixture
def fake_emails():
    words = "gas desk power trade risk legal pipeline invoice meeting schedule west report".split()
    return [f"Message {i}: " + " ".join(words[(i + j) % len(words)] for j in range(30)) + f" ref{i}."
            for i in range(200)]


@pytest.fixture
def fake_pii():
    kinds = {"PHONE_NUMBER": lambda i: f"+1-555-01{i:02d}-7788",
             "EMAIL_ADDRESS": lambda i: f"user{i}@example.com",
             "US_SSN": lambda i: f"900-12-{1000 + i}",
             "CREDIT_CARD": lambda i: f"4000-1234-5678-{1000 + i}"}
    return [{"kind": k, "value": f(i)} for k, f in kinds.items() for i in range(10)]


@pytest.fixture
def d():
    return {"n_emails": 150, "n_canaries": 20, "member_frac": 0.8, "min_chars": 100,
            "max_chars": 5000, "seed": 1, "split_seed": 0}


def test_pool_counts_split_and_groups(fake_emails, fake_pii, d):
    m, nm, c = build_real_pool(fake_emails, fake_pii, d)
    assert len(m) + len(nm) == 150
    assert abs(len(m) / 150 - 0.8) < 0.02
    assert len(c) == 20 and sum(x["kind"] == "cnry" for x in c) == 10
    assert {x["doc_id"] for x in c} <= {x["doc_id"] for x in m + nm}
    assert all(x["member"] == (x["doc_id"] in {y["doc_id"] for y in m}) for x in c)


def test_pool_deterministic_and_split_seed_changes_only_membership(fake_emails, fake_pii, d):
    assert build_real_pool(fake_emails, fake_pii, d) == build_real_pool(fake_emails, fake_pii, d)
    m2, _, c2 = build_real_pool(fake_emails, fake_pii, {**d, "split_seed": 1})
    m1, _, c1 = build_real_pool(fake_emails, fake_pii, d)
    assert [x["secret"] for x in c1] == [x["secret"] for x in c2]
    assert {x["doc_id"] for x in m1} != {x["doc_id"] for x in m2}


def test_every_secret_occurs_in_exactly_one_doc(fake_emails, fake_pii, d):
    m, nm, c = build_real_pool(fake_emails, fake_pii, d)
    for x in c:
        assert sum(x["secret"] in doc["text"] for doc in m + nm) == 1


def test_short_emails_never_host_canaries(fake_emails, fake_pii, d):
    m, nm, c = build_real_pool(fake_emails + ["Subject: s" + chr(10)*2 + "short"] * 50, fake_pii, d)
    assert all(len(x["text"]) >= d["min_chars"] for x in c)


def test_doc_shape_and_pii_kinds(fake_emails, fake_pii, d):
    m, nm, c = build_real_pool(fake_emails, fake_pii, d)
    docs = {x["doc_id"]: x for x in m + nm}
    assert sum(x["is_canary"] for x in docs.values()) == 20
    assert all(x["doc_id"].startswith("c") == x["is_canary"] for x in docs.values())
    assert docs["c0000"]["meta"] == {"source": "enron", "canary_kind": c[0]["kind"]}
    assert {x["kind"] for x in c} == {"cnry", "CREDIT_CARD", "EMAIL_ADDRESS", "PHONE_NUMBER", "US_SSN"}


def test_too_few_emails_raises(fake_emails, fake_pii, d):
    with pytest.raises(ValueError):
        build_real_pool(fake_emails[:10], fake_pii, d)
