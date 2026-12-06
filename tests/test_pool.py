from pragma.pool import clean_email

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


def test_clean_forwarded_cut_and_missing_subject():
    raw = "From: a@b.c\n\n" + "x " * 100 + "\n----- Forwarded by Joe -----\nfwd text"
    out = clean_email(raw, min_chars=10, max_chars=5000)
    assert out.startswith("Subject: \n\n") and "fwd text" not in out
