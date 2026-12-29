"""Fine-tuning QLoRA/LoRA.

    python scripts/train.py                          # QLoRA 4-bit di GPU (Colab T4)
    python scripts/train.py --no-4bit                # LoRA biasa
    python scripts/train.py --resume                 # lanjut dari checkpoint terakhir
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback, Trainer,
                          TrainingArguments, set_seed)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from slangify.config import load  # noqa: E402
from slangify.prompts import messages  # noqa: E402


def encode(tok, slang, baku, makna, max_length):
    """Loss hanya dihitung pada terjemahan; token instruksi diberi label -100."""
    prompt = tok.apply_chat_template(messages(slang, makna), tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(baku + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    ids = p + t
    if len(ids) > max_length:
        return None
    return dict(input_ids=ids, labels=[-100] * len(p) + t)


def make_split(tok, path, max_length, hints):
    feats, dropped = [], 0
    for r in load_dataset("csv", data_files=str(path), split="train", keep_default_na=False):
        # Baris ambigu dilatih dua kali: tanpa konteks dan dengan konteks makna yang dipilih pengguna
        for m in [None] + ([r["makna"]] if hints and r["makna"] else []):
            f = encode(tok, r["slang"], r["baku"], m, max_length)
            if f:
                feats.append(f)
            else:
                dropped += 1
    if dropped:
        print(f"Peringatan: {dropped} contoh di {path.name} melebihi max_length dan dilewati.")
    return feats


class Collator:
    def __init__(self, pad):
        self.pad = pad

    def __call__(self, fs):
        n = max(len(f["input_ids"]) for f in fs)
        return dict(
            input_ids=torch.tensor([f["input_ids"] + [self.pad] * (n - len(f["input_ids"])) for f in fs]),
            attention_mask=torch.tensor([[1] * len(f["input_ids"]) + [0] * (n - len(f["input_ids"])) for f in fs]),
            labels=torch.tensor([f["labels"] + [-100] * (n - len(f["labels"])) for f in fs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="train.yaml")
    ap.add_argument("--model")
    ap.add_argument("--output")
    ap.add_argument("--no-4bit", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit", type=int, help="batasi jumlah data (uji asap)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tandai run ini sebagai uji pipeline, bukan hasil penelitian")
    a = ap.parse_args()
    cfg = load(a.config)
    name, out = a.model or cfg["model_name"], Path(a.output or ROOT / cfg["output_dir"])
    set_seed(cfg["seed"])
    gpu = torch.cuda.is_available()
    q4 = cfg["quantization"]["load_in_4bit"] and gpu and not a.no_4bit
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16) if gpu else torch.float32
    if not gpu:
        print("Tidak ada GPU: LoRA float32 di CPU. Gunakan Google Colab T4 untuk training sebenarnya.")

    tok = AutoTokenizer.from_pretrained(name)
    kw = {}
    if q4:
        q = cfg["quantization"]
        kw = dict(quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type=q["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=q["bnb_4bit_use_double_quant"], bnb_4bit_compute_dtype=dtype), device_map={"": 0})
    elif gpu:
        kw = dict(device_map={"": 0})
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, **kw)
    model.config.use_cache = False
    if q4:
        model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]))
    for p in model.parameters():  # bobot yang dilatih harus float32 agar mixed precision stabil
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    d = ROOT / cfg["data_dir"]
    train = make_split(tok, d / "train.csv", cfg["max_length"], True)
    val = make_split(tok, d / "validation.csv", cfg["max_length"], False)
    if a.limit:
        train, val = train[:a.limit], val[:a.limit]
    print(f"Contoh train: {len(train)} | validation: {len(val)}")

    args = TrainingArguments(output_dir=str(out / "checkpoints"), max_steps=a.max_steps, seed=cfg["seed"], report_to="none",
                             remove_unused_columns=False, fp16=gpu and dtype == torch.float16, bf16=gpu and dtype == torch.bfloat16,
                             **cfg["training"])
    tr = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                 data_collator=Collator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id),
                 callbacks=[EarlyStoppingCallback(cfg["early_stopping_patience"])])
    t0 = time.time()
    first = tr.evaluate()
    res = tr.train(resume_from_checkpoint=a.resume or None)
    last = tr.evaluate()

    (out / "adapter").mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    (out / "log_history.json").write_text(json.dumps([dict(step=0, eval_loss=first["eval_loss"]), *tr.state.log_history], indent=1))
    info = dict(uji_asap=a.smoke, model=name, qlora_4bit=q4, dtype=str(dtype), config=cfg, max_steps=a.max_steps, limit=a.limit,
                contoh_train=len(train), contoh_val=len(val), val_loss_awal=first["eval_loss"], val_loss_akhir=last["eval_loss"],
                train_loss=res.training_loss, langkah=tr.state.global_step, checkpoint_terbaik=tr.state.best_model_checkpoint,
                detik=round(time.time() - t0, 1), gpu=torch.cuda.get_device_name(0) if gpu else None, python=platform.python_version(),
                paket={k: version(k) for k in ("torch", "transformers", "peft", "datasets", "accelerate")},
                sha256_data={s: hashlib.sha256((d / f"{s}.csv").read_bytes()).hexdigest() for s in ("train", "validation", "test")})
    (out / "run_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Selesai. Val loss {first['eval_loss']:.4f} -> {last['eval_loss']:.4f}. Adapter: {out / 'adapter'}")


if __name__ == "__main__":
    main()
