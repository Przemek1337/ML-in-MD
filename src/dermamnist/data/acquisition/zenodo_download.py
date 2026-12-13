import urllib.request
from pathlib import Path

from tqdm import tqdm

from dermamnist.config.loading.settings_loader import dataset_settings


def download_source_npz(root: str | Path) -> Path:
    source = dataset_settings().source
    dest = Path(root) / source.dir / source.filename
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(source.download_url) as response, open(tmp, "wb") as f:
        total = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=f"pobieranie {source.filename}") as bar:
            while chunk := response.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(dest)
    return dest
