import pytest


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
