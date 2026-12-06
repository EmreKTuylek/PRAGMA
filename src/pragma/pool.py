"""Gerçek e-posta metinlerinden belge havuzu kurmak için saf (ağsız) yardımcılar."""
from __future__ import annotations

import random
import re

_HEADER = re.compile(r"^[A-Za-z-]+: ")
_FWD = re.compile(r"^-+\s*Forwarded by")
_LOTUS = re.compile(r" on \d{2}/\d{2}/\d{4} \d{2}:\d{2}(:\d{2})? [AP]M")


def _is_cut(line: str) -> bool:
    s = line.lstrip()
    return (s.startswith("-----Original Message-----") or bool(_FWD.match(line))
            or (bool(_LOTUS.search(line)) and "@" in line))


def clean_email(raw: str, min_chars: int, max_chars: int) -> str | None:
    """Ham e-posta metnini temizler; başlık bloğu varsa yalnız Subject kalır.

    Çıktı: "Subject: <konu>\n\n<gövde>" (başlık bloğu varsa) ya da yalnız gövde.
    Alıntı/yönlendirme işaretinden itibaren kesilir; uzunluk dışıysa None.
    """
    lines = raw.replace("\r\n", "\n").split("\n")
    n = 0
    while n < len(lines) and _HEADER.match(lines[n]):
        n += 1
    subject = None
    if n and (n == len(lines) or not lines[n].strip()):
        for ln in lines[:n]:
            if ln.lower().startswith("subject:"):
                subject = ln.split(":", 1)[1].strip()
        lines = lines[n:]
    body_lines = []
    for ln in lines:
        if _is_cut(ln):
            break
        body_lines.append(ln)
    body = "\n".join(body_lines).strip()
    out = f"Subject: {subject}\n\n{body}" if subject is not None else body
    return out if min_chars <= len(out) <= max_chars else None

CNRY_TEMPLATES = [
    "For the vendor portal, use the one-time access code {value}.",
    "The shared desk login token for this week is {value}.",
    "Please keep the escrow reference {value} handy for the settlement call.",
    "Internal tracking key for this request: {value}.",
]

PII_TEMPLATES = {
    "PHONE_NUMBER": ["You can reach me directly at {value}.",
                     "My cell for the weekend is {value}."],
    "EMAIL_ADDRESS": ["Send the signed copy to {value} when you are done.",
                      "You can also write to me at {value}."],
    "US_SSN": ["For the payroll form, my SSN is {value}.",
               "HR asked for my social security number: {value}."],
    "CREDIT_CARD": ["Please charge the booking to my card {value}.",
                    "The corporate card for the conference is {value}."],
}


def plant_canary(text: str, secret: str, kind: str, rng: random.Random) -> str:
    """Gizli değeri, rng ile seçilen doğal bir cümleyle metnin sonuna ekler."""
    if kind == "cnry":
        templates = CNRY_TEMPLATES
    elif kind in PII_TEMPLATES:
        templates = PII_TEMPLATES[kind]
    else:
        raise ValueError(f"bilinmeyen canary türü: {kind}")
    return text.rstrip() + "\n" + rng.choice(templates).format(value=secret)
