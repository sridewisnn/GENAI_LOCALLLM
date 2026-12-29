"""Model Qwen2 mini berbobot ACAK untuk menguji pipeline tanpa mengunduh 3 GB. Terjemahannya pasti tidak bermakna.

    python tests/make_tiny_model.py --tokenizer Qwen/Qwen2.5-1.5B-Instruct --out /tmp/tiny
    python tests/make_tiny_model.py --gguf-vocab llama.cpp/models/ggml-vocab-qwen2.gguf --out /tmp/tiny
"""
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer")
ap.add_argument("--gguf-vocab")
ap.add_argument("--out", required=True)
a = ap.parse_args()
if a.gguf_vocab:
    p = Path(a.gguf_vocab)
    tok = AutoTokenizer.from_pretrained(str(p.parent), gguf_file=p.name)
    tok.chat_template = CHATML
else:
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
torch.manual_seed(0)
cfg = Qwen2Config(vocab_size=151936, hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=2048, tie_word_embeddings=True, rope_theta=1000000.0,
                  bos_token_id=151643, eos_token_id=151645)
tok.eos_token, tok.pad_token = "<|im_end|>", "<|endoftext|>"
Qwen2ForCausalLM(cfg).save_pretrained(a.out)
tok.save_pretrained(a.out)
print("Token uji:", tok("<|im_start|>gue lagi gabut<|im_end|>\n", add_special_tokens=False)["input_ids"])
