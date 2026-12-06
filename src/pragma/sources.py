"""Gerçek veri kaynakları (ağ gerekir; testlenmez). Yalnız stdlib. Önbellek: data/raw/ (git'e girmez)."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

ENRON_URL = "https://huggingface.co/datasets/LLM-PBE/enron-email/resolve/main/enron_email_all.jsonl"
PII_FILE = "ai4privacy_english_pii_43k.jsonl"
PII_URL = "https://huggingface.co/datasets/ai4privacy/pii-masking-200k/resolve/main/english_pii_43k.jsonl"
LABELS = {"PHONENUMBER": "PHONE_NUMBER", "EMAIL": "EMAIL_ADDRESS",
          "SSN": "US_SSN", "CREDITCARDNUMBER": "CREDIT_CARD"}


def _cached_lines(url: str, path: Path, n_max: int | None) -> list[str]:
    """Önbellek varsa ondan okur; yoksa URL'yi satır satır akıtıp ilk n_max satırı önbelleğe yazar."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            for i, line in enumerate(r):
                if n_max is not None and i >= n_max:
                    break
                f.write(line)
        tmp.replace(path)
    with open(path, encoding="utf-8") as f:
        return [ln for ln in f if ln.strip()]


def load_enron_texts(n_max: int, raw_dir: str = "data/raw") -> list[str]:
    path = Path(raw_dir) / f"enron_first{n_max}.jsonl"
    lines = _cached_lines(ENRON_URL, path, n_max)
    if len(lines) < n_max:
        raise ValueError(f"Enron önbelleği eksik: {len(lines)} < {n_max} satır; data/raw dosyasını silip yeniden indirin")
    return [json.loads(ln)["text"] for ln in lines]


def load_pii_values(kinds: list[str], n_max: int, raw_dir: str = "data/raw") -> list[dict]:
    """Her tür için dosya sırasıyla en çok n_max benzersiz, biçimi geçerli değer (süzme sınırdan önce)."""
    from pragma.pool import pii_value_ok
    seen: dict[str, dict[str, None]] = {k: {} for k in kinds}
    for ln in _cached_lines(PII_URL, Path(raw_dir) / PII_FILE, None):
        for m in json.loads(ln).get("privacy_mask", []):
            kind = LABELS.get(m["label"])
            if kind in seen and len(seen[kind]) < n_max and pii_value_ok(kind, m["value"]):
                seen[kind].setdefault(m["value"])
    return [{"kind": k, "value": v} for k, vs in seen.items() for v in vs]
