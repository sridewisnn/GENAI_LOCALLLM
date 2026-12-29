"""Menggabungkan adapter ke bobot dasar (float16, bukan 4-bit) lalu menyimpan sebagai model Hugging Face biasa.

    python scripts/merge.py --adapter outputs/slangify-lora/adapter --out outputs/merged
"""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default="outputs/slangify-lora/adapter")
ap.add_argument("--out", default="outputs/merged")
ap.add_argument("--base", help="bawaan: dibaca dari adapter_config.json")
a = ap.parse_args()
base = a.base or json.loads((Path(a.adapter) / "adapter_config.json").read_text())["base_model_name_or_path"]
m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16)
m = PeftModel.from_pretrained(m, a.adapter).merge_and_unload(safe_merge=True)
m.save_pretrained(a.out)
AutoTokenizer.from_pretrained(base).save_pretrained(a.out)
print("Model gabungan tersimpan di", a.out)
