r"""How much spelling variation each pretraining corpus contains.

For every standard form in the lexicon, its equivalence class is
{standard} + its variants. Per corpus this reports
  - mean equivalence-class entropy (bits) over the class's token counts,
    weighted by how often the standard form occurs in a fixed baseline
    corpus (so all corpora are weighted identically), and
  - lexicon coverage: how many variants / standard forms occur at all.

    python analyze_destandardization.py --lexicon LEXICON.csv \
        --baseline-dir path/to/original_sources/ \
        --corpus union=path/to/union.txt --corpus half-diverse=path/to/half-diverse.txt \
        --corpus half-para=path/to/half-para.txt --corpus original=path/to/original.txt

Tokens are whitespace-split. Inputs (lexicon, corpora) are not public; see README.md.
"""

import argparse
import os
from collections import Counter

import numpy as np

from lexicon import equivalence_classes, named_paths, read_lexicon


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--baseline-dir", required=True,
                   help="directory of text files; standard-form counts here are the weights")
    p.add_argument("--corpus", action="append", required=True, metavar="NAME=PATH",
                   help="corpus text file to analyse (repeatable)")
    return p.parse_args()


def entropy(counts):
    counts = np.array(counts, dtype=float)
    counts = counts[counts > 0]
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p))


def count_file(fpath):
    freq = Counter()
    with open(fpath, "r", encoding="utf-8") as f:
        for line in f:
            freq.update(line.split())
    return freq


def count_dir(dirpath):
    freq = Counter()
    for fname in sorted(os.listdir(dirpath)):
        freq.update(count_file(os.path.join(dirpath, fname)))
    return freq


def coverage_report(freq, equiv):
    total_variants = sum(len(variants) for variants in equiv.values())
    total_std_forms = len(equiv)
    var_present = sum(1 for variants in equiv.values() for v in variants if freq[v] > 0)
    std_present = sum(1 for standard in equiv if freq[standard] > 0)
    forms_with_any = sum(1 for variants in equiv.values() if any(freq[v] > 0 for v in variants))
    print(f"  variants in lexicon:       {total_variants:,}")
    print(f"  variants present:          {var_present:,} "
          f"({var_present / total_variants * 100:.1f}%)")
    print(f"  std forms in lexicon:      {total_std_forms:,}")
    print(f"  std forms present:         {std_present:,} "
          f"({std_present / total_std_forms * 100:.1f}%)")
    print(f"  std forms with ≥1 variant: {forms_with_any:,} / {total_std_forms:,} "
          f"({forms_with_any / total_std_forms * 100:.1f}%)")


def report(freq, weights, equiv):
    H_total, total_weight = 0.0, 0.0
    for standard, variants in equiv.items():
        w = weights[standard]
        if w == 0:
            continue
        counts = [freq[standard]] + [freq[v] for v in variants]
        H_total += w * entropy(counts)
        total_weight += w
    H = H_total / total_weight if total_weight > 0 else 0.0
    print(f"  total tokens:   {sum(freq.values()):,}")
    print(f"  mean equiv H:   {H:.4f} bits")


def main():
    args = parse_args()
    equiv = equivalence_classes(read_lexicon(args.lexicon))

    print(f"\nBuilding baseline weights from {os.path.basename(os.path.normpath(args.baseline_dir))}...")
    baseline = count_dir(args.baseline_dir)
    weights = {standard: baseline[standard] for standard in equiv}
    report(baseline, weights, equiv)
    coverage_report(baseline, equiv)

    for name, path in named_paths(args.corpus).items():
        print(f"\n=== {name} ===")
        freq = count_file(path)
        report(freq, weights, equiv)
        coverage_report(freq, equiv)


if __name__ == "__main__":
    main()
