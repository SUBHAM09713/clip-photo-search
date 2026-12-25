"""Retrieval metrics and the small experiments: compressed indexes and word-order probes."""
from __future__ import annotations

import numpy as np


def text_to_image_ranks(T: np.ndarray, I: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """For each caption, the rank (0 = top) of the image it describes among all images."""
    S = T @ I.T
    true = S[np.arange(len(T)), owner]
    return (S > true[:, None]).sum(1)


def image_to_text_ranks(T: np.ndarray, I: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """For each image, the rank of its best-ranked own caption among all captions."""
    S = I @ T.T                                            # images × captions
    order = np.argsort(-S, axis=1, kind="stable")
    hit = owner[order] == np.arange(len(I))[:, None]      # which ranked captions belong to the image
    return hit.argmax(1)


def recall(ranks: np.ndarray, ks=(1, 5, 10)) -> dict:
    return {f"R@{k}": round(float((ranks < k).mean() * 100), 1) for k in ks}


def retrieval(T, I, owner) -> dict:
    owner = np.asarray(owner)
    t2i, i2t = text_to_image_ranks(T, I, owner), image_to_text_ranks(T, I, owner)
    return {"text→image": recall(t2i), "image→text": recall(i2t),
            "text→image median rank": int(np.median(t2i)) + 1}


# ---- making the index smaller -------------------------------------------------------------

def quantise_int8(X: np.ndarray) -> np.ndarray:
    """Symmetric 8-bit quantisation with one scale for the whole index: 4x smaller than float32."""
    scale = np.abs(X).max() / 127
    return np.round(X / scale).astype(np.int8).astype(np.float32) * scale


def binarise(X: np.ndarray) -> np.ndarray:
    """1 bit per dimension (sign only): 32x smaller. Compared by dot product of ±1 vectors."""
    return np.where(X > 0, 1.0, -1.0).astype(np.float32)


def pca_reduce(I: np.ndarray, T: np.ndarray, dims: int, fit_on: np.ndarray):
    """Project both sides onto the top principal directions of `fit_on`, then re-normalise."""
    mu = fit_on.mean(0)
    _, _, Vt = np.linalg.svd(fit_on - mu, full_matrices=False)
    P = Vt[:dims].T
    f = lambda X: (lambda Y: Y / np.linalg.norm(Y, axis=1, keepdims=True))((X - mu) @ P)
    return f(I), f(T)


# ---- does the model read the sentence, or just the words? ----------------------------------

def shuffle_words(text: str, rng: np.random.Generator) -> str:
    """Same words, random order (keeps the words, destroys who-does-what-to-whom)."""
    w = text.rstrip(" .").split()
    if len(w) < 3:
        return text
    for _ in range(10):
        p = list(rng.permutation(w))
        if p != w:
            return " ".join(p)
    return text


def swap_two_words(text: str, a: str, b: str, min_gap: int = 3) -> str | None:
    """Swap the first occurrences of words a and b ('a man on a horse' -> 'a horse on a man').

    Words closer than min_gap are skipped: 'a black and white dog' -> 'a white and black dog'
    means the same thing, so it can't test whether the model reads the sentence."""
    w = text.rstrip(" .").split()
    low = [x.lower() for x in w]
    if a not in low or b not in low:
        return None
    i, j = low.index(a), low.index(b)
    if abs(i - j) < min_gap:
        return None
    w[i], w[j] = w[j], w[i]
    return " ".join(w)


def prefers_true(img_vec: np.ndarray, true_vec: np.ndarray, fake_vec: np.ndarray) -> np.ndarray:
    """Share of pairs where the image is closer to the real caption than to the altered one."""
    return (np.sum(img_vec * true_vec, 1) > np.sum(img_vec * fake_vec, 1))
