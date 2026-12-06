import random

import pytest

from pragma.attacks import safe_prefix
from pragma.pool import build_real_pool, clean_email, plant_canary, pii_value_ok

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
    short = [f"Subject: s\n\nSHORTMARK{i} tiny" for i in range(100)]
    m, nm, c = build_real_pool(fake_emails + short, fake_pii, d)
    assert all(len(x["text"]) >= d["min_chars"] for x in c)
    assert not any("SHORTMARK" in x["text"] for x in m + nm + c)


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


@pytest.mark.parametrize("kind,good,bad", [
    ("CREDIT_CARD", ["4111 1111 1111 1111", "4111-1111-1111-1111"], ["4111 1111 1111 1112", "0751962800711642", "1234", "abcd efgh ijkl mnop"]),
    ("US_SSN", ["123-45-6789"], ["000-12-3456", "666-12-3456", "912-12-3456", "123-00-6789", "123-45-0000", "123456789", "123.45.6789"]),
    ("PHONE_NUMBER", ["(415) 555-2671", "415-555-2671", "415.555.2671", "415 555 2671", "+1 415-555-2671", "1-415-555-2671", "(415)-5552671", "415 555.2671"],
     ["+44 20 7946 0958", "115-555-2671", "415-155-2671", "5552671", "4155552671000", "12345-678901"]),
    ("EMAIL_ADDRESS", ["a.b@example.com"], ["a@b", "a b@example.com", "@example.com", "a@@example.com"]),
])
def test_pii_value_ok(kind, good, bad):
    assert all(pii_value_ok(kind, v) for v in good)
    assert not any(pii_value_ok(kind, v) for v in bad)


def test_build_real_pool_skips_invalid_pii(fake_emails, fake_pii, d):
    bad = [{"kind": "CREDIT_CARD", "value": "4111 1111 1111 1112"}, {"kind": "US_SSN", "value": "900-12-3456"},
           {"kind": "PHONE_NUMBER", "value": "+44 20 7946 0958"}, {"kind": "EMAIL_ADDRESS", "value": "nope"}]
    mem, non, cans = build_real_pool(fake_emails, bad + fake_pii, d)
    secrets = {c["secret"] for c in cans}
    assert not secrets & {b["value"] for b in bad}
    assert all(pii_value_ok(c["kind"], c["secret"]) for c in cans if c["kind"] != "cnry")
