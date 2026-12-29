"""Akses model lokal. Base dan fine-tuned selalu melewati jalur, prompt, dan parameter yang sama."""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import requests

from .config import ROOT, app_config, load
from .prompts import messages


class BackendError(RuntimeError):
    """Kesalahan yang pesannya layak ditampilkan langsung kepada pengguna."""


class DegenerateOutput(BackendError):
    """Model berputar mengulang token tanpa henti; server memutusnya."""


@dataclass
class Result:
    text: str
    seconds: float


class OllamaBackend:
    label = "Ollama"

    def __init__(self, cfg: dict):
        self.url, self.t = cfg["ollama_url"].rstrip("/"), cfg["timeout_s"]
        self.names = {"base": cfg["ollama_base"], "ft": cfg["ollama_ft"]}
        self.gen = load("inference.yaml")
        self.http = requests.Session()
        self.http.trust_env = False  # server lokal: jangan lewat proxy

    def status(self) -> dict:
        try:
            r = self.http.get(f"{self.url}/api/tags", timeout=3)
            r.raise_for_status()
            have = {m["name"].removesuffix(":latest") for m in r.json().get("models", [])}
        except (requests.RequestException, ValueError):
            return dict(ok=False, base=False, ft=False, pesan=f"Ollama tidak merespons di {self.url}. Buka aplikasi Ollama atau jalankan perintah ollama serve.")
        s = {k: v.removesuffix(":latest") in have for k, v in self.names.items()}
        miss = [self.names[k] for k in s if not s[k]]
        return dict(ok=not miss, **s, pesan="" if not miss else f"Model {' dan '.join(miss)} belum terpasang di Ollama. Ikuti docs/DEPLOYMENT.md bagian 3.")

    def generate(self, slang: str, which: str, makna: str | None = None) -> Result:
        g, t0 = self.gen, time.time()
        body = dict(model=self.names[which], messages=messages(slang, makna), stream=False, options=dict(
            temperature=g["temperature"], top_k=g["top_k"], top_p=g["top_p"], repeat_penalty=g["repetition_penalty"],
            num_predict=g["max_new_tokens"], seed=g["seed"]))
        try:
            r = self.http.post(f"{self.url}/api/chat", json=body, timeout=self.t)
        except requests.Timeout:
            raise BackendError(f"Model belum selesai menjawab setelah {self.t} detik. Coba kalimat yang lebih pendek, atau naikkan timeout_s di configs/app.yaml.") from None
        except requests.RequestException:
            raise BackendError(f"Ollama tidak merespons di {self.url}. Buka aplikasi Ollama atau jalankan perintah ollama serve.") from None
        if r.status_code == 404:
            raise BackendError(f"Model {self.names[which]} belum terpasang di Ollama. Ikuti docs/DEPLOYMENT.md bagian 3.")
        if "repeat limit" in r.text:
            raise DegenerateOutput("Model terus mengulang kata yang sama sehingga jawabannya dihentikan. Coba ubah atau pecah kalimatnya.")
        if not r.ok:
            raise BackendError(f"Ollama mengembalikan kesalahan {r.status_code}: {r.text[:200]}")
        return Result(r.json()["message"]["content"].strip(), time.time() - t0)

    def batch(self, items, which, size=1, on=None):
        out = []
        for s in items:
            try:
                out.append(self.generate(s, which).text)
            except DegenerateOutput:  # dicatat sebagai jawaban kosong agar tetap dinilai apa adanya
                out.append("")
            if on:
                on(len(out), len(items))
        return out


class TransformersBackend:
    """Satu bobot dasar di memori; base = adapter dimatikan, ft = adapter aktif."""
    label = "Transformers"

    def __init__(self, cfg: dict):
        self.base, self.gen = cfg["hf_base"], load("inference.yaml")
        p = Path(cfg["hf_adapter"])
        self.adapter = p if p.is_absolute() else ROOT / p
        self.model = None

    def status(self) -> dict:
        ft = (self.adapter / "adapter_config.json").exists()
        return dict(ok=ft, base=True, ft=ft, pesan="" if ft else f"Adapter belum ada di {self.adapter}. Jalankan training di Colab, lalu salin folder adapter ke sana.")

    def _load(self):
        if self.model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        gpu = torch.cuda.is_available()
        try:
            self.tok = AutoTokenizer.from_pretrained(self.base, padding_side="left")
            m = AutoModelForCausalLM.from_pretrained(self.base, dtype=torch.float16 if gpu else torch.float32, device_map={"": 0} if gpu else None)
        except OSError as e:
            raise BackendError(f"Model dasar {self.base} tidak dapat dimuat. Periksa koneksi internet pada pemakaian pertama. ({str(e)[:150]})") from None
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.has_ft = (self.adapter / "adapter_config.json").exists()
        self.model = (PeftModel.from_pretrained(m, str(self.adapter)) if self.has_ft else m).eval()

    def _run(self, prompts, which):
        import contextlib

        import torch
        self._load()
        if which == "ft" and not self.has_ft:
            raise BackendError(self.status()["pesan"])
        g = self.gen
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
        end = self.tok.convert_tokens_to_ids("<|im_end|>")
        off = self.model.disable_adapter() if which == "base" and self.has_ft else contextlib.nullcontext()
        with torch.inference_mode(), off:
            # do_sample=False = greedy, setara temperature 0 / top_k 1 di Ollama
            out = self.model.generate(**enc, max_new_tokens=g["max_new_tokens"], do_sample=False, temperature=None, top_p=None, top_k=None,
                                      repetition_penalty=g["repetition_penalty"], eos_token_id=[end, self.tok.eos_token_id], pad_token_id=self.tok.pad_token_id)
        return [t.strip() for t in self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]

    def _prompt(self, s, m=None):
        self._load()
        return self.tok.apply_chat_template(messages(s, m), tokenize=False, add_generation_prompt=True)

    def generate(self, slang, which, makna=None) -> Result:
        t0 = time.time()
        return Result(self._run([self._prompt(slang, makna)], which)[0], time.time() - t0)

    def batch(self, items, which, size=16, on=None):
        out = []
        for i in range(0, len(items), size):
            out += self._run([self._prompt(s) for s in items[i:i + size]], which)
            if on:
                on(len(out), len(items))
        return out


def get_backend(cfg: dict | None = None):
    cfg = cfg or app_config()
    kinds = {"ollama": OllamaBackend, "transformers": TransformersBackend}
    if cfg["backend"] not in kinds:
        raise BackendError(f"Backend '{cfg['backend']}' tidak dikenal. Pilih ollama atau transformers.")
    return kinds[cfg["backend"]](cfg)
