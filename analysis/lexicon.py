"""Variant lexicon shared by the destandardisation-related analyses.

The lexicon (not public) is a CSV with one row per observed spelling variant:
  word         the non-standard variant
  replacement  its standard form
  hits         how often the variant was observed
Only variants with hits > MIN_HITS are used, everywhere (also in
destandardization/destandardize.py).
"""

import pandas as pd

MIN_HITS = 10


def read_lexicon(path, min_hits=MIN_HITS):
    df = pd.read_csv(path, sep=",", header=0, encoding="utf-8")
    return df[df["hits"] > min_hits].dropna()


def equivalence_classes(df):
    """{standard form: set of its variants}"""
    return df.groupby("replacement")["word"].apply(set).to_dict()


def named_paths(items):
    """Parse repeated NAME=PATH command-line arguments into a dict."""
    out = {}
    for item in items or []:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise ValueError(f"expected NAME=PATH, got {item!r}")
        out[name] = path
    return out
