"""Fetch the two public datasets from Kaggle. No account is needed; existing files are kept.

Usage: python -m shadow.download
"""
import urllib.request
import zipfile

from .paths import RAW

BASE = "https://www.kaggle.com/api/v1/datasets/download/"
AML = BASE + "ealtman2019/ibm-transactions-for-anti-money-laundering-aml/"


def fetch(url, dest):
    if dest.exists():
        print("have", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    print("downloading", dest.name)
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


if __name__ == "__main__":
    fetch(AML + "HI-Small_Patterns.txt", RAW / "amlworld" / "HI-Small_Patterns.txt")
    fetch(AML + "HI-Small_Trans.csv", RAW / "amlworld" / "HI-Small_Trans.csv")
    if not (RAW / "elliptic" / "elliptic_txs_features.csv").exists():
        z = RAW / "elliptic" / "elliptic.zip"
        fetch(BASE + "ellipticco/elliptic-data-set", z)
        with zipfile.ZipFile(z) as f:
            for m in f.infolist():
                name = m.filename.rsplit("/", 1)[-1]
                if name.endswith(".csv"):
                    (RAW / "elliptic" / name).write_bytes(f.read(m))
        z.unlink()
