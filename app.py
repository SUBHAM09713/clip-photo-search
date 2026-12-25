"""Search a folder of your own photos by describing them, or by showing a similar photo.

  python app.py --folder ~/Pictures          # indexes the folder once, then opens a local web page
  python app.py                              # uses the Flickr30k test images

The index (one vector per photo) is saved next to the photos' list in index/, so the second start is instant.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from clipsearch.embed import MODELS, Embedder

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in EXTS)


def build_index(folder: Path, model: Embedder, repo: str, index_dir: Path):
    paths = list_images(folder)
    key = hashlib.sha1((repo + str(folder.resolve()) + "".join(f"{p}{p.stat().st_mtime}" for p in paths)).encode()).hexdigest()[:12]
    f = index_dir / f"{key}.npz"
    if f.exists():
        z = np.load(f)
        return [Path(p) for p in json.loads(str(z["paths"]))], z["X"]
    X = model.images(paths)
    index_dir.mkdir(exist_ok=True)
    np.savez(f, X=X, paths=json.dumps([str(p) for p in paths]))
    return paths, X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path(__file__).parent / "data" / "images_flickr_1k_test")
    ap.add_argument("--model", default="SigLIP B/16", choices=list(MODELS))
    ap.add_argument("--k", type=int, default=12)
    args = ap.parse_args()

    import gradio as gr
    repo = MODELS[args.model]
    model = Embedder(repo)
    paths, X = build_index(args.folder, model, repo, Path(__file__).parent / "index")
    print(f"{len(paths)} photos indexed with {args.model}")

    def show(q):
        s = X @ q
        top = np.argsort(-s)[:args.k]
        return [(str(paths[i]), f"{s[i]:.3f}") for i in top]

    def by_text(text):
        return show(model.texts([text])[0]) if text.strip() else []

    def by_image(img):
        if img is None:
            return []
        from tempfile import NamedTemporaryFile
        with NamedTemporaryFile(suffix=".png") as t:
            img.save(t.name)
            return show(model.images([Path(t.name)])[0])

    with gr.Blocks(title="Photo search") as demo:
        gr.Markdown(f"### Search {len(paths)} photos by description\nModel: {args.model}. Scores are cosine similarity.")
        with gr.Row():
            q = gr.Textbox(label="Describe the photo", placeholder="two dogs playing in the snow", scale=4)
            im = gr.Image(label="…or drop a similar photo", type="pil", scale=1, height=120)
        gallery = gr.Gallery(columns=4, height="auto")
        q.submit(by_text, q, gallery)
        im.change(by_image, im, gallery)
    demo.launch()


if __name__ == "__main__":
    main()
