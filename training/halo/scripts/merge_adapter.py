"""Merge a LoRA adapter into its base and save a plain HF checkpoint: python merge_adapter.py <base> <adapter_dir> <out>.
Runs inside the Halo image (peft ships with TRL). A merged model evaluates and serves without PEFT and is what
finetune.checkpoint points at."""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base, adapter, out = sys.argv[1:4]
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
AutoTokenizer.from_pretrained(base).save_pretrained(out)
print("merged ->", out)
