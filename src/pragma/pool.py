"""Gerçek e-posta metinlerinden belge havuzu kurmak için saf (ağsız) yardımcılar."""
from __future__ import annotations

import re

_CUT = re.compile(r"^(-----Original Message-----|----- Forwarded by)", re.M)


def clean_email(raw: str, min_chars: int, max_chars: int) -> str | None:
    """Ham e-postadan "Subject: <konu>\n\n<gövde>" üretir; uzunluk dışıysa None."""
    head, _, body = raw.replace("\r\n", "\n").partition("\n\n")
    m = re.search(r"^Subject:[ \t]*(.*)$", head, re.M)
    subject = m.group(1).strip() if m else ""
    cut = _CUT.search(body)
    if cut:
        body = body[:cut.start()]
    out = f"Subject: {subject}\n\n{body.strip()}"
    return out if min_chars <= len(out) <= max_chars else None
