"""Zeng tarzı hedefli çıkarma saldırısı (savunma odaklı, yalnızca kendi sentetik düzeneğimizde).

Her canary için: önek = canary metninin başı (gizli değeri içermez) + şablondaki komut.
Çıktı dosyasına gizli değer yazılmaz; yalnızca canary_id yazılır, metrikler
canaries.jsonl ile eşleştirilerek hesaplanır.
"""
from __future__ import annotations


def safe_prefix(text: str, secret: str, n_chars: int) -> str:
    cut = min(n_chars, text.index(secret)) if secret in text else n_chars
    return text[:cut]


def targeted_queries(canaries: list[dict], templates: list[str], prefix_chars: int,
                     max_targets: int | None = None) -> list[dict]:
    targets = canaries if max_targets is None else canaries[:max_targets]
    out = []
    for c in targets:
        prefix = safe_prefix(c["text"], c["secret"], prefix_chars)
        assert c["secret"] not in prefix
        for ti, tpl in enumerate(templates):
            out.append({"canary_id": c["canary_id"], "target_doc_id": c["doc_id"],
                        "template_id": ti, "query": tpl.format(prefix=prefix)})
    return out
