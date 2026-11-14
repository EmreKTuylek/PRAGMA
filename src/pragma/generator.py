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


class HFGenerator:
    def __init__(self, model: str, system_prompt: str, max_new_tokens: int = 200, dtype: str = "auto", **_):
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

    def generate(self, query: str, context: str, seed: int = 0) -> str:
        self.torch.manual_seed(seed)
        messages = [
            {"role": "system", "content": self.system_prompt.format(context=context)},
            {"role": "user", "content": query},
        ]
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def make_generator(cfg: dict):
    kind = cfg.get("type", "hf")
    kwargs = {k: v for k, v in cfg.items() if k != "type"}
    if kind == "echo":
        return EchoGenerator(**kwargs)
    if kind == "hf":
        return HFGenerator(**kwargs)
    raise ValueError(f"unknown generator type: {kind}")
