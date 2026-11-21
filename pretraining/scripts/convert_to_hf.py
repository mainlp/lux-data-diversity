"""Convert a Composer (bert24 / FlexBERT) encoder checkpoint to a Hugging Face ModernBertForMaskedLM.

The HF config starts from the matching Ettin encoder config (jhu-clsp/ettin-encoder-{68m,150m}).
Vocabulary size and special-token IDs (incl. pad_token_id=2) are taken from the tokenizer.
The tokenizer is read from the pretraining config (`tokenizer_name`) unless --tokenizer_path is given.
"""

import argparse
import os
import re
from typing import Any

from composer.utils import safe_torch_load
from omegaconf import OmegaConf
from transformers import AutoConfig, AutoTokenizer, ModernBertForMaskedLM


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--checkpoint_path", required=True, help="Composer checkpoint (.pt)")
    parser.add_argument("-p", "--pretrain_yaml", required=True, help="Pretraining config used for the run")
    parser.add_argument("-o", "--output_dir", required=True, help="Output directory for the HF model")
    parser.add_argument("-t", "--tokenizer_path", default=None, help="Override tokenizer (default: from config)")
    return parser.parse_args()


def load_composer_checkpoint(ckpt_path):
    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "state" in ckpt and isinstance(ckpt["state"], dict):
        model_state = ckpt["state"].get("model", {})
    else:
        model_state = ckpt
    if not model_state:
        raise RuntimeError(f"No model state found in checkpoint {ckpt_path}")
    return model_state


def replace_prefix_in_state_dict_if_present(state_dict: dict[str, Any], prefix: str, replacement: str) -> None:
    for key in list(state_dict.keys()):
        newkey = re.sub(prefix, replacement, key, count=1)
        state_dict[newkey] = state_dict.pop(key)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    cfg = OmegaConf.load(args.pretrain_yaml)
    model_config = OmegaConf.to_container(cfg.model.model_config, resolve=True)
    tokenizer_path = args.tokenizer_path or cfg.tokenizer_name  # resolves ${oc.env:LUX_DATA_DIR}

    size = "68m" if model_config["hidden_size"] == 512 else "150m"
    config = AutoConfig.from_pretrained(f"jhu-clsp/ettin-encoder-{size}")
    config.is_decoder = False
    config.is_causal = False
    config.tie_word_embeddings = True

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    config.vocab_size = len(tokenizer)
    for attr in ["pad_token_id", "bos_token_id", "eos_token_id", "sep_token_id", "cls_token_id", "mask_token_id"]:
        val = getattr(tokenizer, attr, None)
        if val is not None:
            setattr(config, attr, val)
    if hasattr(tokenizer, "model_max_length"):
        config.model_max_length = tokenizer.model_max_length
    config.tokenizer_class = tokenizer.__class__.__name__
    for k, v in tokenizer.init_kwargs.items():
        if hasattr(config, k):
            setattr(config, k, v)

    state_dict = load_composer_checkpoint(args.checkpoint_path)
    replace_prefix_in_state_dict_if_present(state_dict, "model.bert.", "model.")
    replace_prefix_in_state_dict_if_present(state_dict, "model.encoder.", "model.")
    replace_prefix_in_state_dict_if_present(state_dict, "model.decoder.", "decoder.")
    replace_prefix_in_state_dict_if_present(state_dict, "model.head.", "head.")

    model = ModernBertForMaskedLM(config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    model.tie_weights()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved HF encoder and tokenizer ({tokenizer_path}) to: {args.output_dir}")


if __name__ == "__main__":
    main()
