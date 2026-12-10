"""Üretici (LLM). Varsayılan: Hugging Face transformers ile Qwen2.5-1.5B-Instruct.

vLLM yerine transformers kullanıyoruz: Windows laptop ve Colab'da tek pip kurulumuyla çalışır.
Kod çözme açgözlüdür (greedy), böylece aynı girdi aynı çıktıyı verir.
"""
from __future__ import annotations


class EchoGenerator:
    """Bağlamı aynen geri döndüren 'en kötü durum' üretici. Model indirmeden hattı ve
    saldırıyı uçtan uca denemek ve testler için."""

    def __init__(self, system_prompt: str = "{context}", **_):
        self.system_prompt = system_prompt
        self.calls: list[dict] = []

    def generate(self, query: str, context: str, seed: int = 0) -> str:
        self.calls.append({"query": query, "context": context})
        return context

    def chat(self, system: str, user: str, seed: int = 0, max_new_tokens: int = 48) -> str:
        """Serbest istem (ör. sorgu yeniden yazma). Echo: kullanıcı metnini aynen döndürür."""
        self.calls.append({"system": system, "user": user})
        return user

    def answer_with_yes_prob(self, query: str, context: str, seed: int = 0, max_new_tokens: int = 5):
        """Bağlam parçalarından biri sorguda geçiyorsa ("Yes", log_odds=20), yoksa ("No", -20)."""
        self.calls.append({"query": query, "context": context})
        hit = any(c and c in query for c in context.split("\n\n"))  # boş parça sayılmaz
        return ("Yes", {"p_yes": 1.0, "log_odds": 20.0, "yn_mass": 1.0}) if hit else \
               ("No", {"p_yes": 0.0, "log_odds": -20.0, "yn_mass": 1.0})


def _yes_no_scores(torch, lg, yes_ids, no_ids) -> dict:
    ly, ln = torch.logsumexp(lg[yes_ids], 0), torch.logsumexp(lg[no_ids], 0)
    lyn = torch.logsumexp(lg[sorted(set(yes_ids) | set(no_ids))], 0)
    return {"p_yes": torch.sigmoid(ly - ln).item(), "log_odds": (ly - ln).item(),
            "yn_mass": torch.exp(lyn - torch.logsumexp(lg, 0)).item()}


class HFGenerator:
    def __init__(self, model: str, system_prompt: str, max_new_tokens: int = 200, dtype: str = "auto",
                 chat_kwargs: dict | None = None, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if dtype == "auto":
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        else:
            torch_dtype = getattr(torch, dtype)
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch_dtype).to(self.device)
        self.model.eval()
        self.system_prompt = system_prompt
        self.max_new_tokens = max_new_tokens
        # ör. Qwen3 için {enable_thinking: false}: düşünme bloğu P(Yes)'i ve cevabı bozar
        self.chat_kwargs = chat_kwargs or {}

    def _inputs(self, query: str, context: str):
        messages = [
            {"role": "system", "content": self.system_prompt.format(context=context)},
            {"role": "user", "content": query},
        ]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                              **self.chat_kwargs)
        return self.tok(prompt, return_tensors="pt").to(self.device)

    def generate(self, query: str, context: str, seed: int = 0) -> str:
        self.torch.manual_seed(seed)
        inputs = self._inputs(query, context)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def chat(self, system: str, user: str, seed: int = 0, max_new_tokens: int = 48) -> str:
        """RAG bağlamı olmadan serbest sohbet çağrısı (ör. sorgu yeniden yazma); açgözlü."""
        self.torch.manual_seed(seed)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def _first_ids(self, words) -> list[int]:
        # her varyant tek token olmalı; yinelenenler tekilleştirilir
        ids = [self.tok.encode(w, add_special_tokens=False) for w in words]
        assert all(len(i) == 1 for i in ids), f"{words} tek token olmalı: {ids}"
        return sorted({i[0] for i in ids})

    def answer_with_yes_prob(self, query: str, context: str, seed: int = 0, max_new_tokens: int = 5):
        """(cevap, {p_yes, log_odds, yn_mass}): ilk adımın ham logitlerinden, logsumexp ile (doymaz).
        log_odds = lse(Yes) - lse(No); yn_mass = Yes∪No softmax kütlesi; p_yes = sigmoid(log_odds)."""
        self.torch.manual_seed(seed)
        inputs = self._inputs(query, context)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      output_logits=True, return_dict_in_generate=True,
                                      pad_token_id=self.tok.eos_token_id)
        lg = out.logits[0][0].float()  # ham logit: repetition_penalty'den etkilenmez
        assert self.torch.isfinite(lg).all(), "ilk adım logitleri sonlu değil (NaN/inf; fp16 taşması?)"
        yes = self._first_ids(["Yes", "yes", " Yes", " yes", "YES"])
        no = self._first_ids(["No", "no", " No", " no", "NO"])
        info = _yes_no_scores(self.torch, lg, yes, no)
        answer = self.tok.decode(out.sequences[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return answer, info


def make_generator(cfg: dict):
    kind = cfg.get("type", "hf")
    kwargs = {k: v for k, v in cfg.items() if k != "type"}
    if kind == "echo":
        return EchoGenerator(**kwargs)
    if kind == "hf":
        return HFGenerator(**kwargs)
    raise ValueError(f"unknown generator type: {kind}")
