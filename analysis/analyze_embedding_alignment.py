r"""Do a model's word embeddings place spelling variants near their standard form?

Each lexicon variant is a query; the retrieval pool is all other variants plus
all standard forms. A hit is any item of the query's equivalence class
(its standard form or another variant of it). Reported per model
and carrier, plus a per-model "mean" row averaged over the carriers:
  recall@k         a class member is in the top k (k = 1, 10)
  std_recall@k     the standard form itself is in the top k
Type-level embeddings: each word is embedded in fixed carrier phrases (CARRIERS,
e.g. "Dat Wuert ass ___", with the tokenizer's leading [CLS] as in pretraining)
and the hidden states of the word's own subword tokens are mean-pooled;
similarity is cosine. Metrics (not embeddings) are averaged over carriers.
Only variants that occur in every --seen-corpus are used as queries.

    python analyze_embedding_alignment.py --lexicon LEXICON.csv \
        --seen-corpus path/to/union.txt --seen-corpus path/to/half-diverse.txt \
        --seen-corpus path/to/half-para.txt --seen-corpus path/to/original.txt \
        --model encoder_mini_luni=instilux/luni-mini \
        --out ../results/embedding_alignment.csv

Inputs (lexicon, corpora, unreleased checkpoints) are not public; see README.md.
"""

import argparse
import hashlib
import os
from collections import Counter

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from lexicon import equivalence_classes, named_paths, read_lexicon

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
from transformers import AutoModel, AutoTokenizer  # noqa: E402

torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True

BATCH_SIZE = 256
POOLING = "carrier_v1"  # part of the cache key; bump when embed() changes

# "{}" marks the word. Embedding bare words instead makes the results depend on how
# lines start in each pretraining corpus (one sample per line, so the first word of a
# sample follows [CLS] directly, with or without a leading space depending on the
# corpus). Every template therefore puts a space before the word, so it gets its
# mid-sentence form (the byte-level BPE's leading-space token), and never puts the
# word first, where "[CLS] <space>word" would reintroduce that dependence.
CARRIERS = {
    "wuert": "Dat Wuert ass {}",
    "said": "Hien huet {} gesot",
    "about": "Mir schwätzen iwwer {}.",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--seen-corpus", action="append", required=True, metavar="PATH",
                   help="keep only variants occurring in every one of these corpora (repeatable)")
    p.add_argument("--model", action="append", required=True, metavar="NAME=PATH",
                   help="HF model id or local HF checkpoint dir (repeatable)")
    p.add_argument("--out", default="../results/embedding_alignment.csv",
                   help="results CSV; existing rows for other models are kept")
    p.add_argument("--cache-dir", default=".cache")
    return p.parse_args()


def _hash(*parts):
    return hashlib.md5("\n".join(parts).encode()).hexdigest()[:12]


def load_lexicon(path):
    df = read_lexicon(path)
    unique_standards = list(dict.fromkeys(df["replacement"]))
    standard_to_idx = {s: i for i, s in enumerate(unique_standards)}
    variants = list(df["word"])
    positive_idx = np.array([standard_to_idx[s] for s in df["replacement"]])
    return variants, unique_standards, positive_idx, equivalence_classes(df)


def corpus_vocab_intersection(corpora, cache_dir):
    path = os.path.join(cache_dir, f"vocab_intersection_{_hash(*map(os.path.abspath, corpora))}.npy")
    if os.path.exists(path):
        return set(np.load(path, allow_pickle=True).item())
    vocab = None
    for corpus in corpora:
        words = Counter()
        with open(corpus, encoding="utf-8") as f:
            for line in f:
                words.update(line.split())
        vocab = set(words) if vocab is None else vocab & set(words)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, np.array(vocab, dtype=object))
    return vocab


def seen_mask(variants, equiv, corpora, cache_dir):
    print("Building seen-variant mask from corpus intersection...")
    vocab = corpus_vocab_intersection(corpora, cache_dir)
    seen = {v for vs in equiv.values() for v in vs if v in vocab}
    mask = np.array([v in seen for v in variants])
    print(f"  {mask.sum():,} / {len(variants):,} seen ({mask.mean() * 100:.1f}%)")
    return mask


@torch.inference_mode()
def embed(words, tokenizer, model, device, template):
    """Embed each word as '[CLS] <template filled with the word>'; pool only the word's tokens."""
    start = template.index("{}")  # char offset of the word in the filled template
    out = []
    for i in tqdm(range(0, len(words), BATCH_SIZE), leave=False):
        ws = words[i : i + BATCH_SIZE]
        enc = tokenizer(
            [template.format(w) for w in ws],
            padding="longest",
            truncation=True,
            add_special_tokens=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = enc.pop("offset_mapping")
        end = torch.tensor([start + len(w) for w in ws]).unsqueeze(1)
        # Word tokens: non-empty and overlapping the word's char span [start, end).
        # (A leading-space token's span includes the space; special/pad tokens are (0, 0).)
        word_mask = (offsets[..., 0] < end) & (offsets[..., 1] > start)
        word_mask &= offsets[..., 1] > offsets[..., 0]
        word_mask &= enc["attention_mask"].bool()
        assert word_mask.any(1).all(), "a word got no tokens (truncated?)"
        H = model(**enc.to(device)).last_hidden_state
        mask = word_mask.to(device).float().unsqueeze(-1)
        pooled = (H * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
        out.append(torch.nn.functional.normalize(pooled, p=2, dim=1).cpu())
    return torch.cat(out, dim=0).numpy()


def embed_cached(words, model_path, tokenizer, model, device, template, cache_dir):
    """Cached on (model path, carrier template, exact word list)."""
    path = os.path.join(cache_dir, f"emb_{POOLING}_{_hash(model_path, template, *words)}.npy")
    if os.path.exists(path):
        return np.load(path)
    emb = embed(words, tokenizer, model, device, template)
    os.makedirs(cache_dir, exist_ok=True)
    np.save(path, emb)
    return emb


def retrieval_metrics(Xt, Xs, positive_idx):
    N, M = len(Xt), len(Xs)
    pool = np.concatenate([Xt, Xs], axis=0)
    pool_labels = np.concatenate([positive_idx, np.arange(M)], axis=0)

    sim = Xt @ pool.T
    sim[np.arange(N), np.arange(N)] = -np.inf  # a query never retrieves itself

    metrics = {}
    for k in (1, 10):
        topk = np.argpartition(sim, -k, axis=1)[:, -k:]
        topk_labels = pool_labels[topk]
        metrics[f"recall@{k}"] = round(
            float((topk_labels == positive_idx[:, None]).any(axis=1).mean() * 100), 1
        )
        topk_is_standard = (topk >= N) & (topk_labels == positive_idx[:, None])
        metrics[f"std_recall@{k}"] = round(float(topk_is_standard.any(axis=1).mean() * 100), 1)
    return metrics


def main():
    args = parse_args()
    models = named_paths(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    variants, standards, positive_idx, equiv = load_lexicon(args.lexicon)
    print(f"Pairs: {len(variants):,}, unique standards: {len(standards):,}")
    mask = seen_mask(variants, equiv, args.seen_corpus, args.cache_dir)
    variants = [v for v, s in zip(variants, mask) if s]
    positive_idx = positive_idx[mask]
    print(f"Filtered to {len(variants):,} seen variants")

    # One row per (model, carrier), plus a per-model "mean" row. Rows of an existing
    # results file are kept, so models can be added one run at a time.
    rows = {}
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        if "carrier" in prev.columns:
            prev = prev[prev["carrier"] != "mean"]
            rows = {(r["model"], r["carrier"]): r for r in prev.to_dict("records")}

    def save():
        df = pd.DataFrame(list(rows.values()))
        metrics = [c for c in df.columns if c not in ("model", "carrier")]
        mean = df.groupby("model", sort=False)[metrics].mean().round(1).reset_index()
        mean["carrier"] = "mean"
        pd.concat([df, mean], ignore_index=True).to_csv(args.out, index=False)

    for name, model_path in models.items():
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        if not tokenizer.is_fast:
            raise ValueError(f"{model_path}: need a fast tokenizer (for offset mappings)")
        model = AutoModel.from_pretrained(model_path).to(device).eval()
        for carrier, template in CARRIERS.items():
            print(f"\n=== {name} / {carrier} ===")
            Xs = embed_cached(standards, model_path, tokenizer, model, device, template, args.cache_dir)
            Xt = embed_cached(variants, model_path, tokenizer, model, device, template, args.cache_dir)
            rows[(name, carrier)] = {"model": name, "carrier": carrier,
                                     **retrieval_metrics(Xt, Xs, positive_idx)}
            print(rows[(name, carrier)])
            save()
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
