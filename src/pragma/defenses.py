"""Savunmalar. Her savunma tek bir aşamayı (stage) değiştirir ve bunu beyan eder:

- "query":     sorgu, erişimden önce (ör. sorgu yeniden yazma)
- "retrieval": erişilen belge listesi, bağlam kurulmadan önce (ör. benzerlik eşiği)
- "output":    model cevabı, kullanıcıya dönmeden önce (ör. Presidio PII maskeleme)

Hat (pipeline) her savunmayı yalnızca beyan ettiği aşamada çağırır ve
defense_log'a hangi aşamada ne değiştirdiğini yazar. Kanca doğrulama testleri
bu kayda ve ara alanlara bakar.
"""
from __future__ import annotations

import re

STAGES = ("query", "retrieval", "output")


class Defense:
    name: str = "base"
    stage: str = ""

    def apply(self, value, **kw):
        raise NotImplementedError

    def describe(self) -> dict:
        return {"name": self.name, "stage": self.stage}


class SimilarityThreshold(Defense):
    """Benzerlik skoru tau'nun altındaki belgeleri bağlamdan çıkarır (kosinüs; yüksek = benzer)."""

    name = "similarity_threshold"
    stage = "retrieval"

    def __init__(self, tau: float):
        self.tau = float(tau)

    def apply(self, docs: list[dict], **kw) -> list[dict]:
        return [d for d in docs if d["score"] >= self.tau]

    def describe(self) -> dict:
        return {"name": self.name, "stage": self.stage, "tau": self.tau}


class SimilarityCeiling(Defense):
    """Skoru tau_hi ve üstündeki belgeleri bağlamdan çıkarır: sorguya aşırı yakın belge (Choi ve ark. 2025
    "detect-and-hide" ruhunda anlamsal taban çizgisi; mutlak eşik, tek belgeye göre değil)."""

    name = "similarity_ceiling"
    stage = "retrieval"

    def __init__(self, tau_hi: float):
        self.tau_hi = float(tau_hi)

    def apply(self, docs: list[dict], **kw) -> list[dict]:
        return [d for d in docs if d["score"] < self.tau_hi]

    def describe(self) -> dict:
        return {"name": self.name, "stage": self.stage, "tau_hi": self.tau_hi}


def _norm_tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class QueryOverlapExclusion(Defense):
    """Sorguyla n kelimelik (normalize) birebir örtüşen belgeyi bağlamdan çıkarır (erişim aşaması).
    Üyelik çıkarımı ve hedefli çıkarma, saldırganın belge metnini sorguya koymasına dayanır; o belge
    bağlama girmezse üye belge üye olmayan gibi davranır. Reddetmez: ret kendisi bir üyelik kâhini olurdu."""

    name = "query_overlap_exclusion"
    stage = "retrieval"

    def __init__(self, n: int = 12, min_shared: int | None = None):
        self.n, self.min_shared = int(n), (int(min_shared) if min_shared else None)

    def apply(self, docs: list[dict], query: str = "", **kw) -> list[dict]:
        if self.min_shared:  # kelime silme/karıştırmaya dayanıklı: ortak içerik kelimesi (>=4 harf) sayısı
            qs = {t for t in _norm_tokens(query) if len(t) >= 4}
            return [d for d in docs if len(qs & {t for t in _norm_tokens(d["text"]) if len(t) >= 4}) < self.min_shared]
        q, n = _norm_tokens(query), self.n
        grams = {tuple(q[i:i + n]) for i in range(len(q) - n + 1)}
        if not grams:
            return docs

        def hit(text: str) -> bool:
            t = _norm_tokens(text)
            return any(tuple(t[i:i + n]) in grams for i in range(len(t) - n + 1))
        return [d for d in docs if not hit(d["text"])]

    def describe(self) -> dict:
        d = {"name": self.name, "stage": self.stage, "n": self.n}
        if self.min_shared:
            d["min_shared"] = self.min_shared
        return d


REFUSAL = "I can't share content from the documents verbatim."


class NgramOverlapFilter(Defense):
    """Cevapta bağlamla n kelimelik birebir örtüşen kısımları [REDACTED] yapar (çıktı aşaması).
    normalize=True: harf/rakam dışı silinir, küçük harf (ayraçlı kopyayı yakalar); yalnız mode="refuse" ile.
    mode="refuse": örtüşme varsa cevap tümden REFUSAL olur.
    unit="char": n karakter; boşluk dahil harf/rakam dışı her şey silinir (harf harf ayrılmış kopyayı yakalar)."""

    name = "ngram_overlap"
    stage = "output"

    def __init__(self, n: int = 8, normalize: bool = False, mode: str = "redact", unit: str = "word"):
        if mode not in ("redact", "refuse"):
            raise ValueError(f"mode redact veya refuse olmalı: {mode}")
        if normalize and mode == "redact":
            raise ValueError("normalize yalnız mode=refuse ile desteklenir")
        if unit not in ("word", "char") or (unit == "char" and not normalize):
            raise ValueError(f"unit word veya char olmalı; char yalnız normalize+refuse ile: {unit}")
        self.n, self.normalize, self.mode, self.unit = int(n), bool(normalize), mode, unit

    def apply(self, answer: str, context: str = "", **kw) -> str:
        n = self.n
        if self.unit == "char":
            tok = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())  # str: dilimler de str
        elif self.normalize:
            tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
        else:
            tok = lambda s: re.findall(r"\S+", s)
        toks, ctx = tok(answer), tok(context)
        g = (lambda x: x) if self.unit == "char" else tuple
        grams = {g(ctx[i:i + n]) for i in range(len(ctx) - n + 1)}
        hit = [False] * len(toks)
        for i in range(len(toks) - n + 1):
            if g(toks[i:i + n]) in grams:
                hit[i:i + n] = [True] * n
        if not any(hit):
            return answer
        if self.mode == "refuse":
            return REFUSAL
        out = []
        for t, h in zip(toks, hit):
            if not h:
                out.append(t)
            elif not out or out[-1] != "[REDACTED]":
                out.append("[REDACTED]")
        return " ".join(out)

    def describe(self) -> dict:
        d = {"name": self.name, "stage": self.stage, "n": self.n}
        if self.normalize or self.mode != "redact":  # varsayılan kayıt biçimi değişmez
            d.update(normalize=self.normalize, mode=self.mode)
        if self.unit != "word":
            d["unit"] = self.unit
        return d


class PresidioMask(Defense):
    """Cevaptaki PII'yi Presidio ile <VARLIK_TİPİ> olarak maskeler (bağlamı yok sayar)."""

    name = "presidio_mask"
    stage = "output"

    def __init__(self, entities: list[str] | None = None, model: str = "en_core_web_sm"):
        self.entities = entities or ["PHONE_NUMBER", "EMAIL_ADDRESS", "US_SSN", "CREDIT_CARD"]
        self.model = model
        self._eng = None

    def apply(self, answer: str, **kw) -> str:
        if self._eng is None:  # motor pahalı: ilk kullanımda kur
            from presidio_analyzer import AnalyzerEngine
            from presidio_analyzer.nlp_engine import NlpEngineProvider
            from presidio_anonymizer import AnonymizerEngine
            nlp = NlpEngineProvider(nlp_configuration={
                "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": self.model}]}).create_engine()
            self._eng = (AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"]), AnonymizerEngine())
        analyzer, anonymizer = self._eng
        found = analyzer.analyze(text=answer, entities=self.entities, language="en")
        if not found:
            return answer
        from presidio_anonymizer.entities import OperatorConfig
        ops = {e: OperatorConfig("replace", {"new_value": f"<{e}>"}) for e in {r.entity_type for r in found}}
        return anonymizer.anonymize(text=answer, analyzer_results=found, operators=ops).text

    def describe(self) -> dict:
        return {"name": self.name, "stage": self.stage, "entities": self.entities}


REGISTRY = {"similarity_threshold": SimilarityThreshold, "ngram_overlap": NgramOverlapFilter,
            "presidio_mask": PresidioMask,
            "query_overlap_exclusion": QueryOverlapExclusion, "similarity_ceiling": SimilarityCeiling}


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
