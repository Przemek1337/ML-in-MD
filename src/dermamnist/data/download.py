"""Pobieranie surowych danych DermaMNIST-C z Zenodo (Abhishek, Jain, Hamarneh, Sci Data 2025)."""
from __future__ import annotations

import urllib.request
from pathlib import Path

from tqdm import tqdm

ZENODO_URL = "https://zenodo.org/api/records/12739457/files/{}/content"
RAW_NPZ = "dermamnist_corrected_224.npz"


def download(name: str, dest_dir: str | Path) -> Path:
    """Zwraca ścieżkę do pliku; pobiera go, jeśli go nie ma. Przerwane pobieranie nie zostawia uszkodzonego pliku."""
    dest = Path(dest_dir) / name
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(ZENODO_URL.format(name)) as response, open(tmp, "wb") as f:
        total = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=f"pobieranie {name}") as bar:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)
    return dest
