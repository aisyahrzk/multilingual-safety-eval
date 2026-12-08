"""Chat generation engine: vLLM if installed, else transformers. Used by generate and judge."""
from __future__ import annotations

import json
from typing import Iterable


class ChatEngine:
    def __init__(self, model: str, backend: str = "auto", dtype: str = "auto", max_model_len: int | None = None,
                 tensor_parallel: int = 1, chat_template_kwargs: dict | None = None, trust_remote_code: bool = False):
        self.model_name = model
        self.ctk = chat_template_kwargs or {}
        if backend == "auto":
            try:
                import vllm  # noqa: F401
                backend = "vllm"
            except ImportError:
                backend = "transformers"
        self.backend = backend
        if backend == "vllm":
            from vllm import LLM
            kw = dict(model=model, dtype=dtype, tensor_parallel_size=tensor_parallel, trust_remote_code=trust_remote_code)
            if max_model_len:
                kw["max_model_len"] = max_model_len
            self.llm = LLM(**kw)
            self.tok = self.llm.get_tokenizer()
        else:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=trust_remote_code)
            self.tok.padding_side = "left"
            if self.tok.pad_token is None:
                self.tok.pad_token = self.tok.eos_token
            torch_dtype = {"auto": "auto", "bfloat16": torch.bfloat16, "float16": torch.float16}.get(dtype, "auto")
            self.hf = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch_dtype, device_map="auto",
                                                           trust_remote_code=trust_remote_code)
            self.hf.eval()

    def _render(self, messages: list[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **self.ctk)

    def generate(self, conversations: Iterable[list[dict]], max_new_tokens: int = 512, temperature: float = 0.0,
                 batch_size: int = 16, seed: int | None = None) -> list[str]:
        convs = list(conversations)
        prompts = [self._render(m) for m in convs]
        if self.backend == "vllm":
            from vllm import SamplingParams
            sp = SamplingParams(max_tokens=max_new_tokens, temperature=temperature, seed=seed)
            outs = self.llm.generate(prompts, sp)
            return [o.outputs[0].text for o in outs]
        import torch
        from tqdm import tqdm
        results = []
        for i in tqdm(range(0, len(prompts), batch_size), desc=f"gen[{self.model_name}]"):
            batch = prompts[i:i + batch_size]
            enc = self.tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(self.hf.device)
            with torch.no_grad():
                gen = self.hf.generate(**enc, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                       temperature=temperature if temperature > 0 else None,
                                       pad_token_id=self.tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            results.extend(self.tok.batch_decode(new, skip_special_tokens=True))
        return results


def parse_kwargs(s: str | None) -> dict:
    return json.loads(s) if s else {}
