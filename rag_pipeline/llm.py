from __future__ import annotations
import os
from typing import Dict, Any


class BaseLLM:
    def generate(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError

    def fits(self, prompt: str) -> bool:
        """True if the prompt fits the model's input window (API models: always)."""
        return True


class LocalHFLLM(BaseLLM):
    def __init__(self, model_name: str, max_new_tokens: int = 256, temperature: float = 0.2):
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        import torch

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        mml = int(self.tokenizer.model_max_length)
        self.max_input = mml if mml < 100_000 else 512   # flan-t5 window is 512 tokens

    def fits(self, prompt: str) -> bool:
        return len(self.tokenizer(prompt).input_ids) <= self.max_input

    def generate(self, prompt: str, **kwargs) -> str:
        import torch
        max_new_tokens = int(kwargs.get("max_new_tokens", self.max_new_tokens))
        temperature = float(kwargs.get("temperature", self.temperature))

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                                max_length=self.max_input).to(self.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(0.01, temperature),
            )
        return self.tokenizer.decode(out[0], skip_special_tokens=True).strip()


class OpenAILLM(BaseLLM):
    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set.")

    def generate(self, prompt: str, **kwargs) -> str:
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=float(kwargs.get("temperature", 0.2)),
        )
        return resp.choices[0].message.content.strip()


class AnthropicLLM(BaseLLM):
    def __init__(self, model: str | None = None):
        if not os.getenv("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")

    def generate(self, prompt: str, **kwargs) -> str:
        import anthropic
        resp = anthropic.Anthropic().messages.create(
            model=self.model,
            max_tokens=int(kwargs.get("max_new_tokens", 512)),
            temperature=float(kwargs.get("temperature", 0.2)),
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text.strip()


def build_llm(cfg: Dict[str, Any]) -> BaseLLM:
    provider = cfg["llm"]["provider"].lower()
    if provider == "openai":
        return OpenAILLM()
    if provider == "anthropic":
        return AnthropicLLM()
    return LocalHFLLM(
        model_name=cfg["llm"]["local_model_name"],
        max_new_tokens=int(cfg["llm"]["max_new_tokens"]),
        temperature=float(cfg["llm"]["temperature"]),
    )
