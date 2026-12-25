"""Flickr30k 1K test set (Karpathy split): 1,000 photos, 5 human-written captions each.

Downloaded once from the Hugging Face Hub (CSV + a 141 MB zip of JPEGs) into data/.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPO = "nlphuji/flickr_1k_test_image_text_retrieval"


def download() -> Path:
    from huggingface_hub import hf_hub_download
    img_dir = DATA / "images_flickr_1k_test"
    csv = DATA / "test_1k_flickr.csv"
    if not csv.exists():
        hf_hub_download(REPO, "test_1k_flickr.csv", repo_type="dataset", local_dir=DATA)
    if not img_dir.exists():
        z = hf_hub_download(REPO, "images_flickr_1k_test.zip", repo_type="dataset", local_dir=DATA)
        with zipfile.ZipFile(z) as f:
            f.extractall(DATA)
    return DATA


def load(limit: int | None = None) -> tuple[list[Path], list[list[str]]]:
    """→ image paths (1,000) and their captions (5 each), in the same order."""
    d = download()
    df = pd.read_csv(d / "test_1k_flickr.csv")
    if limit:
        df = df.head(limit)
    paths = [d / "images_flickr_1k_test" / f for f in df["filename"]]
    caps = [json.loads(r) for r in df["raw"]]
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")
    return paths, caps


def flatten(caps: list[list[str]]) -> tuple[list[str], list[int]]:
    """5 captions per image -> one flat list plus the index of the image each caption describes."""
    texts, owner = [], []
    for i, cs in enumerate(caps):
        texts += cs
        owner += [i] * len(cs)
    return texts, owner
