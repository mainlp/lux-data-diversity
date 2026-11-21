import argparse
import json
from pathlib import Path

from tokenizers import (
    Tokenizer,
    models,
    trainers,
    normalizers,
    pre_tokenizers,
    decoders,
)
from tokenizers.processors import TemplateProcessing


tokenizer_config = {
    "clean_up_tokenization_spaces": True,
    "cls_token": "[CLS]",
    "mask_token": "[MASK]",
    "model_max_length": 1024,
    "add_prefix_space": False,
    "add_bos_token": True,
    "pad_token": "[PAD]",
    "sep_token": "[SEP]",
    "eos_token": "[SEP]",
    "bos_token": "[CLS]",
    "is_causal": True,
    "tokenizer_class": "GPTNeoXTokenizerFast",
    "model_input_names": ["input_ids", "attention_mask"],
    "unk_token": "[UNK]",
}


def train_tokenizer(
    corpus_paths,
    output_dir,
    vocab_size=50368,
    min_freq=2,
):
    print(f"Training tokenizer on {len(corpus_paths)} files...")
    print(f"Saving to: {output_dir}")
    print(f"Vocab size: {vocab_size}")

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, trim_offsets=True
    )

    special_tokens = [
        "[CLS]",
        "[SEP]",
        "[PAD]",
        "[MASK]",
        "[UNK]",
    ]

    tokenizer.add_special_tokens(special_tokens)

    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $0 [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[(t, tokenizer.token_to_id(t)) for t in special_tokens],
    )

    # copy ettin-tokenizer settings, even though these are overriden
    tokenizer.decoder = decoders.ByteLevel(
        add_prefix_space=False, trim_offsets=True, use_regex=True
    )

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        show_progress=True,
        min_frequency=min_freq,
    )

    tokenizer.train(corpus_paths, trainer)

    tokenizer_json_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_json_path))
    print(f"Saved tokenizer.json → {tokenizer_json_path}")

    special_tokens_map = {
        "unk_token": "[UNK]",
        "bos_token": "[CLS]",
        "eos_token": "[SEP]",
        "pad_token": "[PAD]",
        "mask_token": "[MASK]",
    }

    with open(output_dir / "special_tokens_map.json", "w") as f:
        json.dump(special_tokens_map, f, indent=2)

    with open(output_dir / "tokenizer_config.json", "w") as f:
        json.dump(tokenizer_config, f, indent=2)

    path = Path(output_dir / "tokenizer.json")
    data = json.load(path.open())

    print("Updating tokenizer.json with overridden decoder info...")
    data["decoder"]["add_prefix_space"] = False

    json.dump(data, path.open("w"), indent=2)

    print(f"Saved tokenizer_config.json & special_tokens_map.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_files", "-d", type=str, nargs="+", required=True)
    parser.add_argument("--tokenizer_path", type=str, default="union-tokenizer")
    parser.add_argument("--vocab-size", type=int, default=50368)
    parser.add_argument("--min-freq", type=int, default=2)
    args = parser.parse_args()

    all_files = []
    for path in args.data_files:
        p = Path(path)
        if p.is_dir():
            all_files.extend([str(f) for f in p.rglob("*.txt")])
        else:
            all_files.append(str(p))

    output_dir = Path(args.tokenizer_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_tokenizer(
        corpus_paths=all_files,
        output_dir=output_dir,
        vocab_size=args.vocab_size,
        min_freq=args.min_freq,
    )
    with open(output_dir / "args.json", "w") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
