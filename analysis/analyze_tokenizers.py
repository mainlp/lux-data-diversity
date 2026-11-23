r"""Tokenizer fertility on standard forms vs. their spelling variants, and on corpora.

For every (standard, variant) pair in the lexicon: fertility (number of
subword tokens, word encoded with a leading space) of each side and the gap
variant - standard, unweighted and weighted by the variant's hits.
Optionally also mean per-word fertility over whitespace-split corpora.

    python analyze_tokenizers.py --lexicon LEXICON.csv \
        --tokenizer union=path/to/union-tokenizer/tokenizer.json \
        --tokenizer original=path/to/original-tokenizer/tokenizer.json \
        --corpus wikipedia=path/to/wikipedia.txt --corpus chamber=path/to/chamber.txt \
        --out tokenizer_analysis_results.txt

Inputs (lexicon, tokenizers, corpora) are not public; see README.md.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tokenizers import Tokenizer

from lexicon import equivalence_classes, named_paths, read_lexicon


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--tokenizer", action="append", required=True, metavar="NAME=PATH",
                   help="tokenizer.json to analyse (repeatable)")
    p.add_argument("--corpus", action="append", metavar="NAME=PATH",
                   help="text file for corpus fertility (repeatable)")
    p.add_argument("--out", default="tokenizer_analysis_results.txt")
    return p.parse_args()


def n_tokens(tokenizer, word):
    return len(tokenizer.encode(" " + word, add_special_tokens=False).tokens)


def pair_records(tokenizer, df, equiv):
    all_words = set(equiv) | {v for variants in equiv.values() for v in variants}
    tokens = {w: tokenizer.encode(" " + w, add_special_tokens=False).tokens for w in all_words}
    hits = df.set_index("word")["hits"].to_dict()
    records = []
    for standard, variants in equiv.items():
        for variant in variants:
            records.append({
                "standard": standard,
                "variant": variant,
                "std_fertility": len(tokens[standard]),
                "var_fertility": len(tokens[variant]),
                "fertility_gap": len(tokens[variant]) - len(tokens[standard]),
                "hits": hits.get(variant, 0),
            })
    return pd.DataFrame(records)


def corpus_fertility(tokenizer, path):
    words = Path(path).read_text(encoding="utf-8").split()
    return np.mean([n_tokens(tokenizer, w) for w in words])


def main():
    args = parse_args()
    df = read_lexicon(args.lexicon)
    equiv = equivalence_classes(df)
    corpora = named_paths(args.corpus)

    with open(args.out, "w", encoding="utf-8") as out:
        for name, path in named_paths(args.tokenizer).items():
            tokenizer = Tokenizer.from_file(path)
            results = pair_records(tokenizer, df, equiv)
            weighted = results[results["hits"] > 0]
            weights = weighted["hits"].values

            out.write(f"=== {name} ===\n")
            out.write("Fertility metrics:\n")
            out.write(f"  overall fertility on standards: {results['std_fertility'].mean():.4f}\n")
            out.write(f"  overall fertility on variants: {results['var_fertility'].mean():.4f}\n")
            out.write(f"  mean fertility gap:            {results['fertility_gap'].mean():.4f}\n")
            out.write(f"  % variants cost more tokens:   "
                      f"{(results['fertility_gap'] > 0).mean() * 100:.1f}%\n")
            out.write("Weighted (by hits):\n")
            out.write(f"  fertility gap: "
                      f"{np.average(weighted['fertility_gap'], weights=weights):.4f}\n")
            if corpora:
                out.write("Corpus fertility:\n")
                for corpus_name, corpus_path in corpora.items():
                    out.write(f"  {corpus_name:15s}: "
                              f"{corpus_fertility(tokenizer, corpus_path):.4f}\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
