"""Riwayat terjemahan di SQLite lokal. Tidak ada data yang keluar dari komputer pengguna."""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .config import ROOT

DB = Path(os.getenv("SLANGIFY_DB", ROOT / "data/app/riwayat.db"))
COLS = ("id", "waktu", "slang", "baku", "model", "konteks", "detik")


def _con():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=10)
    c.execute("CREATE TABLE IF NOT EXISTS riwayat(id INTEGER PRIMARY KEY, waktu TEXT, slang TEXT, baku TEXT, model TEXT, konteks TEXT, detik REAL)")
    return c


def add(slang, baku, model, konteks=None, detik=0.0):
    with closing(_con()) as c, c:
        c.execute("INSERT INTO riwayat(waktu,slang,baku,model,konteks,detik) VALUES(?,?,?,?,?,?)",
                  (datetime.now().isoformat(timespec="seconds"), slang, baku, model, konteks or "", detik))


def search(q="", model=None, limit=500):
    sql, p = "SELECT * FROM riwayat WHERE (instr(lower(slang),?)>0 OR instr(lower(baku),?)>0)", [q.lower(), q.lower()]
    if model:
        sql, p = sql + " AND model=?", p + [model]
    with closing(_con()) as c:
        return [dict(zip(COLS, r)) for r in c.execute(sql + " ORDER BY id DESC LIMIT ?", [*p, limit])]


def delete(i=None):
    with closing(_con()) as c, c:
        c.execute("DELETE FROM riwayat" + ("" if i is None else " WHERE id=?"), () if i is None else (i,))
