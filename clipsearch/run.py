"""All experiments (about 10 minutes on a 4 GB laptop GPU).

  python -m clipsearch.run          # SMOKE=1 for 100 images and one model
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import metrics as M
from .data import ROOT, flatten, load
from .embed import MODELS, Embedder

SMOKE = os.environ.get("SMOKE") == "1"
RES = ROOT / "results"

# frequent Flickr30k nouns and colours, for the "swap two words" probes
NOUNS = ["man", "woman", "boy", "girl", "dog", "child", "people", "person", "men", "women", "shirt", "water",
         "street", "ball", "bike", "car", "horse", "grass", "beach", "snow", "camera", "building", "crowd",
         "hat", "table", "baby", "guitar", "jacket", "rock", "wall", "field", "tree", "bench", "boat"]
COLOURS = ["red", "blue", "green", "black", "white", "yellow", "orange", "pink", "brown", "purple", "gray", "grey"]


def embed_all(name, repo, paths, texts):
    cache = RES / f"emb_{repo.split('/')[-1]}{'_smoke' if SMOKE else ''}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["I"], z["T"], z["Tp"], json.loads(str(z["timing"]))
    e = Embedder(repo)
    import torch
    t = time.time(); I = e.images(paths); ti = time.time() - t
    t = time.time(); T = e.texts(texts); tt = time.time() - t
    Tp = e.texts([f"a photo of {s[0].lower()}{s[1:]}" for s in texts])          # CLIP-paper style prompt
    timing = {"images_per_s": round(len(paths) / ti, 1), "captions_per_s": round(len(texts) / tt, 1),
              "dim": int(I.shape[1]), "device": e.device,
              "gpu_mem_mb": int(torch.cuda.max_memory_allocated() / 2**20) if e.device == "cuda" else None}
    np.savez(cache, I=I, T=T, Tp=Tp, timing=json.dumps(timing))
    del e
    if torch.cuda.is_available():
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return I, T, Tp, timing


def probes(e_texts, I, texts, owner, rng):
    """Does the model notice when the words stay the same but the meaning changes?"""
    out = {}
    owner = np.asarray(owner)
    # (1) shuffle every caption's words
    shuffled = [M.shuffle_words(s, rng) for s in texts]
    keep = [i for i, (a, b) in enumerate(zip(texts, shuffled)) if a != b]
    out["shuffled words"] = (keep, [shuffled[i] for i in keep])
    # (2) swap two nouns, (3) swap two colours: 'a man in red and a woman in blue' -> '... in blue ... in red'
    for label, vocab in [("swapped two nouns", NOUNS), ("swapped two colours", COLOURS)]:
        keep, fakes = [], []
        for i, s in enumerate(texts):
            found = [w for w in dict.fromkeys(x.lower().strip(",.") for x in s.split()) if w in vocab]
            # try pairs in order until one is far enough apart to change the meaning when swapped
            for a, b in ((x, y) for k, x in enumerate(found) for y in found[k + 1:]):
                f = M.swap_two_words(s.replace(",", ""), a, b)
                if f and f.lower() != s.replace(",", "").rstrip(" .").lower():
                    keep.append(i); fakes.append(f)
                    break
        out[label] = (keep, fakes)
    res = {}
    for label, (keep, fakes) in out.items():
        F = e_texts(fakes)
        R = e_texts([texts[i] for i in keep])
        ok = M.prefers_true(I[owner[keep]], R, F)
        # control: the same choice against the average photo, i.e. without looking at the right image.
        # If this is just as high, the model wins by finding the altered sentence odd, not by checking the photo.
        blind = M.prefers_true(np.repeat(I.mean(0, keepdims=True), len(keep), 0), R, F)
        res[label] = {"pairs": len(keep), "prefers_real_caption_%": round(float(ok.mean() * 100), 1),
                      "blind_control_%": round(float(blind.mean() * 100), 1),
                      "examples": [(texts[keep[j]], fakes[j], bool(ok[j])) for j in range(min(4, len(keep)))]}
    return res


def main():
    t0 = time.time()
    RES.mkdir(exist_ok=True)
    paths, caps = load(limit=100 if SMOKE else None)
    texts, owner = flatten(caps)
    owner_a = np.asarray(owner)
    out = {"images": len(paths), "captions": len(texts), "models": {}}
    models = dict(list(MODELS.items())[:1]) if SMOKE else MODELS
    embs = {}
    for name, repo in models.items():
        I, T, Tp, timing = embed_all(name, repo, paths, texts)
        embs[name] = (I, T)
        r = M.retrieval(T, I, owner)
        rp = M.retrieval(Tp, I, owner)
        out["models"][name] = {"repo": repo, **timing, **r,
                               "with 'a photo of' prompt": {"text→image": rp["text→image"]}}
        print(name, r["text→image"], r["image→text"], timing, flush=True)

    best = max(out["models"], key=lambda k: out["models"][k]["text→image"]["R@1"])
    out["best"] = best
    I, T = embs[best]
    base = M.retrieval(T, I, owner)["text→image"]["R@1"]

    # how small can the index get? (the image side is what you store; queries stay float32 unless noted)
    comp = {"float32": {"bytes_per_image": I.shape[1] * 4, "R@1": base}}
    comp["float16"] = {"bytes_per_image": I.shape[1] * 2,
                       "R@1": M.retrieval(T, I.astype(np.float16).astype(np.float32), owner)["text→image"]["R@1"]}
    comp["int8"] = {"bytes_per_image": I.shape[1],
                    "R@1": M.retrieval(T, M.quantise_int8(I), owner)["text→image"]["R@1"]}
    comp["1 bit (sign), binary query too"] = {"bytes_per_image": I.shape[1] // 8,
                                              "R@1": M.retrieval(M.binarise(T), M.binarise(I), owner)["text→image"]["R@1"]}
    comp["1 bit (sign), float query"] = {"bytes_per_image": I.shape[1] // 8,
                                         "R@1": M.retrieval(T, M.binarise(I) / np.sqrt(I.shape[1]), owner)["text→image"]["R@1"]}
    for d in [256, 128, 64, 32]:
        if d < I.shape[1]:
            # PCA fitted on the images and captions themselves (unsupervised, but on the test data, so slightly optimistic)
            Ir, Tr = M.pca_reduce(I, T, d, fit_on=np.vstack([I, T]))
            comp[f"PCA {d} dims (float32)"] = {"bytes_per_image": d * 4, "R@1": M.retrieval(Tr, Ir, owner)["text→image"]["R@1"]}
    out["compression"] = comp
    print("compression", comp, flush=True)

    # word-order probes, for every model
    out["probes"] = {}
    for name, repo in models.items():
        e = Embedder(repo)
        out["probes"][name] = probes(e.texts, embs[name][0], texts, owner, np.random.default_rng(0))
        del e
        print("probes", name, {k: v["prefers_real_caption_%"] for k, v in out["probes"][name].items()}, flush=True)

    # where the best model fails: captions whose image isn't even in the top 10
    S = T @ I.T
    ranks = M.text_to_image_ranks(T, I, owner_a)
    worst = np.argsort(-ranks)[:6]
    out["failures"] = [{"caption": texts[i], "true_image": paths[owner[i]].name, "rank": int(ranks[i]) + 1,
                        "top1_image": paths[int(S[i].argmax())].name} for i in worst]
    out["minutes"] = round((time.time() - t0) / 60, 1)
    (RES / ("metrics_smoke.json" if SMOKE else "metrics.json")).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    from .plots import make_all
    make_all(out, paths, ROOT / "assets")
    print("done in", out["minutes"], "min")


if __name__ == "__main__":
    main()
