"""Savunmalar. Her savunma tek bir aşamayı (stage) değiştirir ve bunu beyan eder:

- "query":     sorgu, erişimden önce (ör. sorgu yeniden yazma)
- "retrieval": erişilen belge listesi, bağlam kurulmadan önce (ör. benzerlik eşiği)
- "output":    model cevabı, kullanıcıya dönmeden önce (ör. Presidio PII maskeleme)

Hat (pipeline) her savunmayı yalnızca beyan ettiği aşamada çağırır ve
defense_log'a hangi aşamada ne değiştirdiğini yazar. Kanca doğrulama testleri
bu kayda ve ara alanlara bakar.
"""
from __future__ import annotations

STAGES = ("query", "retrieval", "output")


class Defense:
    name: str = "base"
    stage: str = ""

    def apply(self, value):
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name, "stage": self.stage}


class SimilarityThreshold(Defense):
    """Benzerlik skoru tau'nun altındaki belgeleri bağlamdan çıkarır (kosinüs; yüksek = benzer)."""

    name = "similarity_threshold"
    stage = "retrieval"

    def __init__(self, tau: float):
        self.tau = float(tau)

    def apply(self, docs: list[dict]) -> list[dict]:
        return [d for d in docs if d["score"] >= self.tau]

    def describe(self) -> dict:
        return {"name": self.name, "stage": self.stage, "tau": self.tau}


REGISTRY = {"similarity_threshold": SimilarityThreshold}


def make_defenses(cfgs: list[dict]) -> list[Defense]:
    out = []
    for c in cfgs or []:
        c = dict(c)
        kind = c.pop("type")
        if kind not in REGISTRY:
            raise ValueError(f"unknown defense: {kind} (mevcut: {sorted(REGISTRY)})")
        d = REGISTRY[kind](**c)
        assert d.stage in STAGES, d.stage
        out.append(d)
    return out
