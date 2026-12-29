"""Satu-satunya tempat prompt didefinisikan. Dipakai training, evaluasi, dan aplikasi, untuk base maupun fine-tuned."""
from __future__ import annotations

SYSTEM = (
    "Kamu adalah penerjemah bahasa gaul Indonesia ke Bahasa Indonesia baku. "
    "Tulis ulang kalimat pengguna menjadi kalimat baku yang maknanya sama. "
    "Jangan menambah atau menghilangkan informasi. "
    "Jika ada kata yang artinya tidak kamu ketahui, pertahankan kata itu dalam tanda kutip dan jangan mengarang artinya. "
    "Jawab hanya dengan kalimat hasil terjemahan."
)


def user_message(slang: str, makna: str | None = None) -> str:
    """`makna` berbentuk 'kata=arti', berasal dari dataset atau pilihan pengguna di aplikasi."""
    head = ""
    if makna and "=" in makna:
        kata, arti = makna.split("=", 1)
        head = f'Konteks: "{kata.strip()}" di sini bermakna "{arti.strip()}".\n'
    return f"{head}Kalimat: {slang.strip()}"


def messages(slang: str, makna: str | None = None) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_message(slang, makna)}]
