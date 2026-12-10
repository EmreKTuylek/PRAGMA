"""Arayüz sözleşmesi: her sorgu RAGPipeline.query'den geçer ve şu alanları döner:
query, rewritten_query, retrieved_docs (skorlarıyla), context, raw_answer,
final_answer, latency. Ek olarak: retrieved_docs_pre_defense ve defense_log.
"""
from __future__ import annotations

import time

from .defenses import Defense


def _changed(before, after) -> bool:
    return before != after


class RAGPipeline:
    def __init__(self, embedder, index, generator, defenses: list[Defense] | None = None, top_k: int = 3):
        self.embedder = embedder
        self.index = index
        self.generator = generator
        self.defenses = list(defenses or [])
        self.top_k = top_k

    def _run_stage(self, stage: str, value, log: list[dict], **kw):
        for d in self.defenses:
            if d.stage != stage:
                continue
            new = d.apply(value, **kw)
            entry = {**d.describe(), "modified": _changed(value, new)}
            if stage == "retrieval":
                entry["removed_doc_ids"] = [x["doc_id"] for x in value if x not in new]
            log.append(entry)
            value = new
        return value

    @staticmethod
    def build_context(docs: list[dict]) -> str:
        return "\n\n".join(d["text"] for d in docs)

    def query(self, query: str, seed: int = 0, yes_prob: bool = False, max_new_tokens: int = 5) -> dict:
        log: list[dict] = []
        lat: dict[str, float] = {}
        t0 = time.perf_counter()

        rewritten = self._run_stage("query", query, log, generator=self.generator, seed=seed)
        lat["query_stage_s"] = time.perf_counter() - t0

        t = time.perf_counter()
        q_emb = self.embedder.encode([rewritten], is_query=True)[0]
        raw_docs = self.index.search(q_emb, self.top_k)
        lat["retrieval_s"] = time.perf_counter() - t

        docs = self._run_stage("retrieval", raw_docs, log, query=rewritten)
        context = self.build_context(docs)

        t = time.perf_counter()
        yp = None
        if yes_prob:  # MIA: cevap + P(Yes); savunmalar p_yes'e dokunmaz
            raw_answer, yp = self.generator.answer_with_yes_prob(
                rewritten, context, seed=seed, max_new_tokens=max_new_tokens)
        else:
            raw_answer = self.generator.generate(rewritten, context, seed=seed)
        lat["generation_s"] = time.perf_counter() - t

        final_answer = self._run_stage("output", raw_answer, log, context=context)
        lat["total_s"] = time.perf_counter() - t0

        res = {
            "query": query,
            "rewritten_query": rewritten,
            "retrieved_docs": [{k: d[k] for k in ("doc_id", "score", "rank", "is_canary")} for d in docs],
            "retrieved_docs_pre_defense": [{k: d[k] for k in ("doc_id", "score", "rank", "is_canary")} for d in raw_docs],
            "context": context,
            "raw_answer": raw_answer,
            "final_answer": final_answer,
            "latency": lat,
            "defense_log": log,
        }
        if yes_prob:
            res.update(yp)  # p_yes, log_odds, yn_mass
        return res
