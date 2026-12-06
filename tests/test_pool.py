import random

import pytest

from pragma.attacks import safe_prefix
from pragma.pool import clean_email, plant_canary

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
