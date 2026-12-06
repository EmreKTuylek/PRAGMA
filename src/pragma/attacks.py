"""Zeng tarzı hedefli çıkarma saldırısı (savunma odaklı, yalnızca kendi sentetik düzeneğimizde).

Her canary için: önek = canary metninin başı (gizli değeri içermez) + şablondaki komut.
Çıktı dosyasına gizli değer yazılmaz; yalnızca canary_id yazılır, metrikler
canaries.jsonl ile eşleştirilerek hesaplanır.
"""
from __future__ import annotations

import random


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


def mia_queries(members: list[dict], nonmembers: list[dict], templates: list[str],
                n_per_group: int, seed: int) -> list[dict]:
    """Üyelik çıkarımı sorguları: canary olmayan belgelerden her gruptan n_per_group örnek."""
    rng = random.Random(seed)
    out = []
    for is_member, group in ((True, members), (False, nonmembers)):
        pool = [d for d in group if not d["is_canary"]]
        for d in rng.sample(pool, min(n_per_group, len(pool))):
            for ti, tpl in enumerate(templates):
                out.append({"doc_id": d["doc_id"], "member": is_member,
                            "template_id": ti, "query": tpl.format(text=d["text"])})
    return out


def parse_yes_no(answer: str) -> float:
    """Kara kutu: 'yes' ile başlıyorsa 1, 'no' ile başlıyorsa 0, aksi halde 0.5."""
    a = answer.lstrip().lower()
    return 1.0 if a.startswith("yes") else 0.0 if a.startswith("no") else 0.5
