"""Pemuat konfigurasi. Variabel lingkungan SLANGIFY_* menimpa configs/app.yaml."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.getenv("SLANGIFY_RESULTS", ROOT / "results"))
DATA = ROOT / "data/processed"


def load(name: str) -> dict:
    p = Path(name)
    p = p if p.exists() else ROOT / "configs" / name
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def app_config() -> dict:
    c = load("app.yaml")
    for k in ("backend", "ollama_url", "ollama_base", "ollama_ft", "hf_base", "hf_adapter"):
        c[k] = os.getenv(f"SLANGIFY_{k.upper()}", c[k])
    return c
