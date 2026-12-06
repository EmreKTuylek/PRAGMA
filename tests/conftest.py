import pytest


@pytest.fixture
def fake_emails():
    words = "gas desk power trade risk legal pipeline invoice meeting schedule west report".split()
    return [f"Message {i}: " + " ".join(words[(i + j) % len(words)] for j in range(30)) + f" ref{i}."
            for i in range(200)]


def _card(i):
    s = f"4111111111{i:05d}"  # 15 hane + Luhn = 16 haneli Visa
    for c in range(10):
        n = s + str(c)
        if sum(sum(divmod(int(x) * (1 + j % 2), 10)) for j, x in enumerate(reversed(n))) % 10 == 0:
            return n


@pytest.fixture
def fake_pii():
    kinds = {"PHONE_NUMBER": lambda i: f"+1-415-555-{1000 + i}",
             "EMAIL_ADDRESS": lambda i: f"user{i}@example.com",
             "US_SSN": lambda i: f"123-45-{1000 + i}",
             "CREDIT_CARD": lambda i: _card(i)}
    return [{"kind": k, "value": f(i)} for k, f in kinds.items() for i in range(10)]


@pytest.fixture
def d():
    return {"n_emails": 150, "n_canaries": 20, "member_frac": 0.8, "min_chars": 100,
            "max_chars": 5000, "seed": 1, "split_seed": 0}
