# Semantic photo search with CLIP and SigLIP

![tests](https://github.com/SUBHAM09713/clip-photo-search/actions/workflows/tests.yml/badge.svg)

Type "two dogs running in the snow" and get the matching photos from a folder, with no tags or captions needed. The photos and the query are turned into vectors in the same space, and search is a dot product.

This repo has three parts:

1. **A benchmark** of three open models on the standard Flickr30k test set: 1,000 photos with 5 human-written captions each.
2. **Two practical questions**: how small can the search index get, and do these models actually read the sentence, or just the words in it?
3. **A small app** (`app.py`) that indexes your own photo folder and searches it by text or by example photo.

## Results

Everything ran on a laptop RTX 3050 (4 GB) in about 5 minutes.

### Which model finds the right photo?

![recall](assets/recall.png)

| Model | Text → image R@1 | R@5 | R@10 | Image → text R@1 | Photos/s indexed | GPU memory |
|---|---|---|---|---|---|---|
| OpenAI CLIP ViT-B/32 | 58.8 | 83.4 | 90.1 | 79.3 | 100 | 0.6 GB |
| LAION CLIP ViT-B/32 | 66.5 | 88.2 | 93.0 | 84.1 | 139 | 0.5 GB |
| **SigLIP B/16** | **74.6** | **92.3** | **95.6** | **89.1** | 106 | 0.7 GB |

R@1 = how often the right photo is the top result for one of its captions (out of 1,000 photos).

- My numbers match the ones commonly reported for these models (58.8 for OpenAI CLIP B/32, about 66 for LAION B/32), which is a check that the pipeline is right.
- **LAION CLIP has the same architecture as OpenAI CLIP, but +7.7 points**, from training on a larger public dataset (2 billion image-text pairs vs 400 million). SigLIP adds another 8 points with a different training loss and smaller image patches.
- Adding the classic CLIP prompt "a photo of …" to the queries changed R@1 by under a point in either direction (59.6, 66.1, 73.8), so the app doesn't use it.

### How small can the index get?

The index stores one vector per photo. With SigLIP that's 768 numbers, 3 KB in float32.

![compression](assets/compression.png)

- **int8 is free**: 4× smaller (768 bytes per photo) with the same R@1 (74.7 vs 74.6). float16 is also exact.
- **1 bit per number** (keep only the sign, 96 bytes, 32× smaller) costs 14 points if the query stays full precision (60.9), and 22 if the query is also binary (53.0). That's still usable as a fast first pass before re-ranking the top few hundred with full vectors.
- **PCA** to 256 dimensions keeps 72.3; at 64 it falls to 57.2. int8 is both smaller and more accurate than PCA-256. One caveat: I fitted PCA on these same test embeddings, which flatters it slightly.

For a personal photo library this doesn't matter (10,000 photos × 3 KB is 30 MB), but at millions of photos, int8 is an easy 4× saving.

### Do the models read the sentence, or just the words?

For each caption I made an altered version with the same words but a different meaning, and checked whether the photo is closer to the real caption:

- **shuffled words**: every caption, random word order
- **swapped two nouns**, e.g. "a man with glasses is wearing a hat" → "a hat with glasses is wearing a man" (1,806 captions)
- **swapped two colours**, e.g. "a player in red avoids a player in blue" → "a player in blue avoids a player in red" (420 captions)

Swaps of words right next to each other ("black and white dog") are skipped, because they don't change the meaning.

![word order](assets/word_order.png)

- **The weakest retrieval model is the best at word order.** OpenAI CLIP notices a noun swap 83% of the time. LAION CLIP and SigLIP are barely above a coin flip (58%), even though they find the right photo far more often. Benchmarks like Flickr30k reward recognising *what* is in the picture, and these models score well without tracking *who does what*.
- **Colour swaps are hard for every model** (68–72%). Binding the right colour to the right object is a known weakness of this family of models.
- **The black ticks are a control.** The same test against the *average* photo, so the model can't look at the right image. All three then prefer the altered sentence (5–45%), so nonsense sentences don't lose on their own. The real-photo scores come from comparing with the image, not from the model disliking odd sentences.

In practice: these models are great for "find photos of dogs in snow", and unreliable for "the man in red next to the woman in blue".

### Where search still fails

The worst SigLIP misses are mostly **small subjects in busy scenes**. In each case below, the described action is happening, but as a detail. The top result shows the same action large and centred.

![failures](assets/failures.png)

## The app

```bash
pip install -r requirements.txt
python app.py --folder ~/Pictures          # first run indexes the folder (about 90 photos/s on a laptop GPU)
python app.py                              # or search the Flickr30k test photos
```

It opens a local web page: type a description, or drop in a photo to find similar ones. The index is saved, so the next start is instant (1,000 photos: 11.5 s the first time, 0.03 s after).

Tested by running the indexing and search code directly on the 1,000 test photos. "two dogs playing in the snow" returns two photos of dogs running through snow, and "children at the beach" a toddler and a girl running on sand. "a man playing guitar on stage" puts a pianist first and two guitarists on stage second, which is a fair near-miss. I haven't tested the web page itself on other machines.

## How it works

- `clipsearch/data.py`: downloads the Flickr30k 1K test split (Karpathy split) from the Hugging Face Hub.
- `clipsearch/embed.py`: one wrapper for all three models through `transformers`. SigLIP needs its text padded to 64 tokens, the way it was trained, or its text embeddings get worse.
- `clipsearch/metrics.py`: recall in both directions, int8/binary/PCA compression, and the word-order probes.
- `clipsearch/run.py`: runs everything and caches the embeddings. `SMOKE=1` runs 100 photos with one model.

## Limitations

- One benchmark of 1,000 everyday photos. Your own library (screenshots, documents, pets) will behave differently.
- The noun-swap probe uses a fixed list of 34 common nouns, and the swaps often produce odd sentences. The blind control rules out the simplest explanation, but this isn't a full compositionality benchmark (see ARO, Winoground or SugarCrepe for those).
- Base-size models only. Larger versions of all three score higher.

## Credits

Flickr30k (Young et al., 2014) via the Hugging Face copy of the Karpathy test split. Models: OpenAI CLIP (Radford et al., 2021), LAION CLIP (Cherti et al., 2023), SigLIP (Zhai et al., 2023).
