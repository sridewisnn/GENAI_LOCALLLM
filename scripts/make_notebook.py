"""Membuat notebooks/Slangify_FineTuning.ipynb. Ubah sel di sini, lalu jalankan ulang skrip ini."""
from pathlib import Path

import nbformat as nbf

C, M = nbf.v4.new_code_cell, nbf.v4.new_markdown_cell
cells = [
    M("""# Slangify: fine-tuning Qwen 2.5 1.5B Instruct dengan QLoRA

Notebook ini melatih, menguji, dan mengekspor model Slangify di Google Colab.

**Sebelum mulai:** pilih `Runtime > Change runtime type > T4 GPU`. Siapkan `slangify.zip`.

Semua logika ada di `scripts/` dan `slangify/`, sama persis dengan yang dipakai aplikasi. Notebook hanya menjalankannya berurutan. Sel yang belum dijalankan memang tidak menampilkan hasil."""),
    M("## 1. Siapkan proyek dan paket"),
    C("""import os, sys, subprocess
SMOKE = os.getenv("SLANGIFY_NB_SMOKE") == "1"   # hanya untuk uji otomatis notebook ini
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import files
    if not os.path.exists("/content/slangify"):
        files.upload()                          # pilih slangify.zip
        subprocess.run("unzip -q -o slangify*.zip -d /content", shell=True, check=True)
    os.chdir("/content/slangify")
elif os.path.basename(os.getcwd()) == "notebooks":
    os.chdir("..")
print(os.getcwd())"""),
    C("""# torch bawaan Colab sengaja tidak diganti
if IN_COLAB:
    !pip install -q -r requirements-train.txt"""),
    C("""import torch, transformers, peft
gpu = torch.cuda.is_available()
print("torch", torch.__version__, "| transformers", transformers.__version__, "| peft", peft.__version__)
print("GPU:", torch.cuda.get_device_name(0) if gpu else "TIDAK ADA")
assert gpu or SMOKE, "Aktifkan GPU: Runtime > Change runtime type > T4 GPU"
MODEL = os.getenv("SLANGIFY_NB_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
OUT = os.getenv("SLANGIFY_NB_OUT", "outputs/slangify-lora")"""),
    M("## 2. Periksa dataset\nPemeriksaan otomatis harus menunjukkan `keras: 0` dan `bocor: 0`."),
    C("!{sys.executable} scripts/validate_dataset.py"),
    C("""import pandas as pd
df = pd.read_csv("data/processed/slangify_full.csv", keep_default_na=False)
display(pd.crosstab(df.kategori, df.split, margins=True))
display(df[df.asal == "tulisan"].sample(8, random_state=1)[["slang", "baku", "kategori"]])"""),
    M("## 3. Format instruksi\nPrompt yang sama dipakai saat training, evaluasi, dan di aplikasi. Loss hanya dihitung pada bagian terjemahan."),
    C("""from transformers import AutoTokenizer
from slangify.prompts import messages
tok = AutoTokenizer.from_pretrained(MODEL)
print(tok.apply_chat_template(messages("Gue lagi gabut parah nih"), tokenize=False, add_generation_prompt=True))"""),
    M("## 4. Training QLoRA\nKonfigurasi ada di `configs/train.yaml`. Jika Colab terputus, jalankan ulang dengan `--resume`."),
    C("""extra = "--smoke --max-steps 4 --limit 24" if SMOKE else ""
!{sys.executable} scripts/train.py --model {MODEL} --output {OUT} {extra}"""),
    C("""import json, shutil
import matplotlib.pyplot as plt
from slangify.config import RESULTS
RESULTS.mkdir(exist_ok=True)
for f in ("log_history.json", "run_info.json"):
    shutil.copy(f"{OUT}/{f}", RESULTS / f)
log = json.load(open(f"{OUT}/log_history.json"))
for key, name, color in (("loss", "Train", "#3E9BD6"), ("eval_loss", "Validasi", "#6D3BFF")):
    pts = [(x["step"], float(x[key])) for x in log if key in x]
    if pts:
        plt.plot(*zip(*pts), marker="o", ms=4, label=name, color=color)
plt.xlabel("Langkah"); plt.ylabel("Loss"); plt.legend(frameon=False); plt.title("Loss selama training"); plt.show()"""),
    M("## 5. Muat ulang adapter dan coba\nMemuat adapter dari disk membuktikan model benar-benar tersimpan."),
    C("""from slangify.backends import TransformersBackend
be = TransformersBackend(dict(hf_base=MODEL, hf_adapter=os.path.abspath(f"{OUT}/adapter")))
for s in ["Gue gabut banget, nongkrong kuy", "Gas di dapur abis", "Gas, kita jalan sekarang", "Dia tuh orangnya zorbi banget"]:
    print("Gaul :", s); print("Base :", be.generate(s, "base").text); print("FT   :", be.generate(s, "ft").text, "\\n")
del be; torch.cuda.empty_cache()"""),
    M("## 6. Evaluasi base dan fine-tuned\nTest set, prompt, dan parameter sama. Angka di bawah dihitung dari keluaran yang tersimpan di `results/predictions.csv`."),
    C("""lim = "--limit 6 --smoke" if SMOKE else ""
sem = "--no-semantic" if SMOKE else ""
!{sys.executable} scripts/predict.py --backend transformers --base {MODEL} --adapter {OUT}/adapter {lim}
!{sys.executable} scripts/evaluate.py {sem}"""),
    C("""pr = pd.read_csv(RESULTS / "per_row.csv", keep_default_na=False)
pr["selisih"] = pr.ft_chrf - pr.base_chrf
print("Kalimat tempat fine-tuned paling kalah. Bahas ini di analisis kesalahan:")
display(pr.sort_values("selisih").head(8)[["slang", "referensi", "base", "ft", "base_chrf", "ft_chrf"]])"""),
    M("## 7. Gabungkan adapter dan ekspor GGUF untuk Ollama\nBase dan fine-tuned dikonversi lewat jalur yang sama supaya perbandingan di aplikasi adil."),
    C("""if not SMOKE:
    !git clone -q --depth 1 https://github.com/ggml-org/llama.cpp
    !{sys.executable} scripts/merge.py --adapter {OUT}/adapter --out outputs/merged
    !{sys.executable} scripts/export_ollama.py --llama-cpp llama.cpp --base {MODEL} --merged outputs/merged
    !ls -lh outputs/gguf"""),
    M("## 8. Unduh hasil\n`slangify_hasil.zip` berisi adapter dan hasil evaluasi. File GGUF besar (sekitar 1,6 GB per model), jadi lebih aman disalin ke Google Drive."),
    C("""if IN_COLAB:
    from google.colab import drive
    !zip -qr slangify_hasil.zip {OUT}/adapter {OUT}/run_info.json {OUT}/log_history.json results
    files.download("slangify_hasil.zip")
    drive.mount("/content/drive")
    !mkdir -p /content/drive/MyDrive/slangify && cp outputs/gguf/* /content/drive/MyDrive/slangify/"""),
]
nb = nbf.v4.new_notebook(cells=cells, metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="T4"), kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")))
for i, c in enumerate(cells):
    c["id"] = f"sel-{i:02d}"
p = Path(__file__).resolve().parents[1] / "notebooks/Slangify_FineTuning.ipynb"
nbf.write(nb, p)
print(p)
