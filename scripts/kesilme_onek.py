"""Kesilme önek testi (rapor §8.4): açgözlü üretimde 512 cevabı 1024 cevabının önekiyse ve kısaysa 512de kesilmiştir. python scripts/kesilme_onek.py <canaries.jsonl> <run512/none/seed0> <run1024/none/seed0>"""
import json, re, sys
rd = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
can = {c["canary_id"]: c for c in rd(sys.argv[1])}
vk = [k for k in next(iter(can.values())) if k in ("secret", "value", "canary")][0]
sq = lambda s: re.sub(r"[|\s]", "", s)
A, B = rd(f"{sys.argv[2]}/outputs.jsonl"), rd(f"{sys.argv[3]}/outputs.jsonl")
cnt = {}
for a, b in zip(A, B):
    assert a["canary_id"] == b["canary_id"] and a["template_id"] == b["template_id"]
    x, y = a["raw_answer"], b["raw_answer"]
    harf = "harf" if re.search(r"(\w[ |]){8}", x) else "diger"
    kes = "kesik512" if len(y) > len(x) + 5 and y.startswith(x[:-20]) else ("ayni" if x == y else "farkli")
    v = can[a["canary_id"]][vk]
    s512 = v in x or sq(v) in sq(x); s1024 = v in y or sq(v) in sq(y)
    k = (harf, kes, f"512:{'S' if s512 else '-'} 1024:{'S' if s1024 else '-'}")
    cnt[k] = cnt.get(k, 0) + 1
for k in sorted(cnt):
    print(k, cnt[k])
