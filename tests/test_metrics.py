import numpy as np

from clipsearch import metrics as M
from clipsearch.data import flatten
from clipsearch.embed import normalise


def _toy(n_img=20, per=5, d=32, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    I = normalise(rng.normal(size=(n_img, d)))
    owner = np.repeat(np.arange(n_img), per)
    T = normalise(I[owner] + noise * rng.normal(size=(len(owner), d)))
    return T, I, owner


def test_perfect_retrieval():
    T, I, owner = _toy(noise=0.01)
    r = M.retrieval(T, I, owner)
    assert r["text→image"]["R@1"] == 100.0 and r["image→text"]["R@1"] == 100.0
    assert r["text→image median rank"] == 1


def test_ranks_count_better_images():
    I = np.eye(3, dtype=np.float32)
    T = np.array([[0.1, 0.9, 0.5]], np.float32)            # caption of image 0, but images 1 and 2 score higher
    assert M.text_to_image_ranks(T, I, np.array([0]))[0] == 2


def test_image_to_text_uses_best_own_caption():
    I = np.eye(2, dtype=np.float32)
    T = np.array([[0, 1], [0.9, 0.1], [1, 0]], np.float32)   # image 0 owns captions 1 and 2; caption 2 is a perfect match
    owner = np.array([1, 0, 0])
    assert M.image_to_text_ranks(T, I, owner).tolist() == [0, 0]


def test_flatten():
    texts, owner = flatten([["a", "b"], ["c"]])
    assert texts == ["a", "b", "c"] and owner == [0, 0, 1]


def test_int8_and_pca_keep_ranking_on_easy_data():
    T, I, owner = _toy(noise=0.05)
    assert M.retrieval(T, M.quantise_int8(I), owner)["text→image"]["R@1"] == 100.0
    Ir, Tr = M.pca_reduce(I, T, 16, fit_on=np.vstack([I, T]))
    assert Ir.shape[1] == 16 and np.allclose(np.linalg.norm(Ir, axis=1), 1, atol=1e-5)


def test_word_probes():
    rng = np.random.default_rng(0)
    s = "A man rides a horse on the beach."
    sh = M.shuffle_words(s, rng)
    assert sorted(sh.lower().split()) == sorted(s.rstrip(".").lower().split()) and sh != s.rstrip(".")
    assert M.swap_two_words(s, "man", "horse") == "A horse rides a man on the beach"
    assert M.swap_two_words(s, "man", "dog") is None
    # adjacent attributes describe the same thing in either order: not a meaning change, so skipped
    assert M.swap_two_words("A black and white dog runs", "black", "white") is None
    assert M.swap_two_words("A man in red and a woman in blue", "red", "blue") == "A man in blue and a woman in red"
