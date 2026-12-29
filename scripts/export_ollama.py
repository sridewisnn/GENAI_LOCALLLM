"""Hugging Face -> GGUF 8-bit -> Ollama, untuk base DAN fine-tuned dengan jalur yang identik.

    git clone --depth 1 https://github.com/ggml-org/llama.cpp
    pip install gguf sentencepiece        # jangan pasang requirements llama.cpp: ia mengganti versi torch
    python scripts/export_ollama.py --llama-cpp llama.cpp --create

Kuantisasi dilakukan saat konversi: Ollama baru (teruji pada 0.40.26) menolak `ollama create --quantize` untuk berkas GGUF.
Base sengaja tidak diambil dari `ollama pull qwen2.5:1.5b-instruct` supaya kuantisasi kedua model pasti sama.
"""
import argparse
import subprocess
import sys
from pathlib import Path

MODELFILE = '''FROM ./{gguf}
TEMPLATE """{{{{- range .Messages }}}}<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{ end }}}}<|im_start|>assistant
"""
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|im_start|>"
PARAMETER temperature 0
PARAMETER num_ctx 2048
'''


def run(*cmd, **kw):
    print("$", *cmd)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


ap = argparse.ArgumentParser()
ap.add_argument("--llama-cpp", default="llama.cpp")
ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--merged", default="outputs/merged")
ap.add_argument("--out", default="outputs/gguf")
ap.add_argument("--quant", default="q8_0", choices=["q8_0", "f16"], help="q8_0 sekitar 1,6 GB per model; f16 sekitar 3,1 GB")
ap.add_argument("--create", action="store_true", help="langsung daftarkan ke Ollama")
a = ap.parse_args()
conv = Path(a.llama_cpp) / "convert_hf_to_gguf.py"
if not conv.exists():
    sys.exit(f"{conv} tidak ditemukan. Clone llama.cpp dahulu (lihat docs/DEPLOYMENT.md).")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
base = Path(a.base)
if not base.exists():
    from huggingface_hub import snapshot_download
    base = Path(snapshot_download(a.base, allow_patterns=["*.json", "*.safetensors", "*.txt"]))
for name, src in (("slangify-base", base), ("slangify", Path(a.merged))):
    g = f"{name}-{a.quant}.gguf"
    run(sys.executable, conv, src, "--outfile", out / g, "--outtype", a.quant)
    (out / f"Modelfile.{name}").write_text(MODELFILE.format(gguf=g))
    cmd = ["ollama", "create", name, "-f", f"Modelfile.{name}"]
    if a.create:
        run(*cmd, cwd=out)
    else:
        print(f"Berikutnya: cd {out} && {' '.join(cmd)}")
