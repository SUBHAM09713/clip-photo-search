"""Text and image embeddings from CLIP-style models, through Hugging Face transformers.

All three models put a photo and a sentence into the same vector space, trained so that a photo
and a sentence describing it end up close together. Search is then just a dot product.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

MODELS = {
    "OpenAI CLIP ViT-B/32": "openai/clip-vit-base-patch32",             # 400 M web image-text pairs
    "LAION CLIP ViT-B/32": "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",      # same architecture, 2 B LAION pairs
    "SigLIP B/16": "google/siglip-base-patch16-224",                    # sigmoid loss instead of softmax, WebLI
}


def _features(out) -> torch.Tensor:
    # transformers 4 returns the embedding tensor; transformers 5 returns an output object whose
    # pooler_output holds the projected embedding
    return out if isinstance(out, torch.Tensor) else out.pooler_output


class Embedder:
    def __init__(self, repo: str, device: str | None = None, fp16: bool = True):
        from transformers import AutoModel, AutoProcessor
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if (fp16 and self.device == "cuda") else torch.float32
        self.model = AutoModel.from_pretrained(repo, dtype=self.dtype).to(self.device).eval()
        self.proc = AutoProcessor.from_pretrained(repo)
        self.siglip = "siglip" in repo.lower()

    @torch.no_grad()
    def images(self, paths: list[Path], batch: int = 64) -> np.ndarray:
        from PIL import Image
        out = []
        for s in range(0, len(paths), batch):
            ims = [Image.open(p).convert("RGB") for p in paths[s:s + batch]]
            x = self.proc(images=ims, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
            out.append(_features(self.model.get_image_features(pixel_values=x)).float().cpu())
        return normalise(torch.cat(out).numpy())

    @torch.no_grad()
    def texts(self, texts: list[str], batch: int = 256) -> np.ndarray:
        out = []
        for s in range(0, len(texts), batch):
            # SigLIP was trained with every text padded to 64 tokens and gives worse embeddings otherwise
            kw = dict(padding="max_length", max_length=64) if self.siglip else dict(padding=True)
            t = self.proc(text=texts[s:s + batch], return_tensors="pt", truncation=True, **kw)
            t = {k: v.to(self.device) for k, v in t.items() if k in ("input_ids", "attention_mask")}
            out.append(_features(self.model.get_text_features(**t)).float().cpu())
        return normalise(torch.cat(out).numpy())


def normalise(x: np.ndarray) -> np.ndarray:
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
