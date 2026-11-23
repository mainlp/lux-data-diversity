# Pretraining

We pretrain ModernBERT-style encoders following the [Ettin](https://github.com/jhu-clsp/ettin-encoder-vs-decoder) recipe in two sizes (`mini`, `base`) and five data settings.
Released models:

| Model | Setting | Configs |
|---|---|---|
| [LUNI](https://huggingface.co/collections/instilux/luni): `instilux/luni-mini`, `instilux/luni-base` | `luni` | `configs/{mini,base}/encoder_{mini,base}_luni.yaml` |
| [LTZ-E1](https://huggingface.co/collections/instilux/ltz-e1): `instilux/ltz-e1-mini`, `instilux/ltz-e1-base` | `ltz-e1` | `configs/{mini,base}/encoder_{mini,base}_ltz-e1.yaml` |

The released weights are the **final checkpoint** of each run (end of epoch 10, after the learning-rate decay). This is also the checkpoint with the highest validation masked-token accuracy.

> **Data:** the pretraining corpora cannot be released. This folder documents how they were built and processed and how the models were trained, so you can run the pipeline on your own data. See [Data](#data).

## Data

### Sources

The pretraining data follows the ltzGLUE pretraining corpus (Plum et al., 2026) and combines several Luxembourgish sources. A large part is provided by [RTL](https://rtl.lu), the main Luxembourgish news broadcaster. Sources are grouped by whether they follow the orthographic standard:

- **standard:** radio interview transcriptions (Radio), news articles 2008–2024 (News), 1M sentences from the Leipzig Collection excluding RTL (Web), a full crawl of Luxembourgish Wikipedia up to October 2023 (Wikipedia), example sentences from the [Luxembourgish Online Dictionary](https://lod.lu) retrieved in March 2024 (LOD), podcast transcriptions (Podcasts), and speeches and debates from the Chambre des Députés (Chamber);
- **non-standard:** user comments from RTL's comment sections (Comments) and the *Luxusbuerg* web chat (Webchat), which are written largely "as you speak" and contain a lot of orthographic variation.

Sentences with fewer than three whitespace-separated words are discarded. This leaves 11.7M sentences (about 287.1M tokens). This is the `original` dataset.

### Adding and removing variation

Every sentence is also given a counterpart in the other orthographic register, using the tools of Lutgen et al. (2025):

- **Normalisation** (non-standard → standard) uses [spellux](https://github.com/questoph/spellux) (Purschke, 2020). This multi-stage pipeline combines a word embedding model, a correction dictionary, a tf-idf matrix and the Norvig spelling corrector.
- **Destandardisation** (standard → non-standard) uses the algorithm of Lutgen et al. (2025), based on variant data from [Spellchecker.lu](https://spellchecker.lu). Each word whose lemma is in the variant dictionary is replaced, sequentially, by a spelling variant sampled according to the variant's frequency of use.

Standard sources are destandardised and non-standard sources are normalised. This gives one aligned counterpart per `original` sentence.

### Datasets

| Dataset | Size | Content |
|---|---|---|
| `original` | 11.7M | the unchanged sentences |
| `union` | 23.4M | every `original` sentence plus its normalised or destandardised counterpart |
| `half-para` | 11.7M | a random half of the `original` sentences, each with both versions (≈5.85M parallel pairs) |
| `half-diverse` | 11.7M | every `original` sentence exactly once, in a randomly chosen version (original or counterpart), so there are no aligned pairs |

All datasets are shuffled at the sentence level before tokenizer training and MDS conversion (see [Pipeline](#pipeline)). The original scripts for building `union` and for subsampling and shuffling were not kept, so no seeds can be given. The steps above follow directly from the descriptions.

## Settings

Model variant names follow the paper; the run name is `encoder_<size>_<setting>`.

| Model Variant | Dataset (`$LUX_DATA_DIR/<dataset>.txt`) | Tokenizer |
|---|---|---|
| `luni` | `union` | `union-tokenizer` |
| `diverse` | `half-diverse` | `union-tokenizer` |
| `para` | `half-para` | `union-tokenizer` |
| `vanilla` | `original` | `union-tokenizer` |
| `ltz-e1` | `original` | `original-tokenizer` |

There are two tokenizers, both byte-level BPE with a vocabulary of 50,368 and `min_freq=2`:
- `union-tokenizer`: trained on `union` and used by `luni`, `diverse`, `para` and `vanilla`;
- `original-tokenizer`: trained on `original` and used by `ltz-e1` only.

`vanilla` and `ltz-e1` are therefore trained on the same data and differ only in the tokenizer.

Both tokenizers have the same special-token IDs: `[CLS]`=0, `[SEP]`=1, `[PAD]`=2, `[MASK]`=3, `[UNK]`=4.

## Known quirks

These are documented so the released checkpoints can be reproduced exactly; the configs are left as they were used.

**Tokenizer: `[CLS]` is prepended, but no `[SEP]` is appended.** `train_tokenizer.py` defines a `[CLS] … [SEP]` post-processing template, but the tokenizer config (copied from Ettin's shared encoder/decoder tokenizer) loads as `GPTNeoXTokenizerFast` with `add_bos_token: true`, which replaces that template. Encoded sequences are therefore `[CLS] tok_1 … tok_n` with no end marker, during pretraining and in the released models.

**`pad_token_id` during pretraining was 0 (= `[CLS]`).** The configs do not set `pad_token_id`, so FlexBERT inherits `pad_token_id=0` from the `bert-base-uncased` base config, while the tokenizer's `[PAD]` is 2. During pretraining this value is only used as the `padding_idx` of the input embedding (actual padding and attention masks use the tokenizer's `[PAD]`=2 and are correct). Consequently the `[CLS]` row of the embedding matrix receives no gradient from its use as an input token. Because input and output embeddings are tied, it is still updated through the MLM output layer, but its input vector is not trained for its input role. All other tokens are unaffected, and the transformer layers still compute a fully contextual `[CLS]` representation. All ten runs share this setting, so comparisons between settings are not affected. In the released Hugging Face models, `pad_token_id` (and the other special-token IDs) are set correctly from the tokenizer (`pad_token_id=2`); the weights are unchanged.

Model sizes (all other hyperparameters are shared; see `configs/`):

| | layers | hidden | intermediate | heads | peak LR | weight decay |
|---|---|---|---|---|---|---|
| mini | 19 | 512 | 768 | 8 | 3e-3 | 3e-4 |
| base | 22 | 768 | 1152 | 12 | 8e-4 | 1e-5 |

Shared settings: 30% MLM masking (15% for evaluation), sequence length 1,024, global batch size 1,024, 10 epochs, warmup-stable-decay schedule (500 batches of warmup and 500 of decay, decaying to 0.02× the peak LR), StableAdamW, bf16, seed 21.

These differ from the original Ettin configs only in data and tokenizer paths, run names, schedule and duration (`t_warmup`, `t_decay`, `max_duration`, epoch-based checkpointing), batch size (1,024 instead of 4,608, no batch-size warmup), and evaluation interval.

## Setup

Training code is [bert24](https://github.com/orionw/bert24) (Apache-2.0) at commit `9ca0df4b8b2a3256047cbf187831bb1c13861a73`, with a small compatibility patch for newer library versions:

```bash
git clone https://github.com/orionw/bert24.git && cd bert24
git checkout 9ca0df4b8b2a3256047cbf187831bb1c13861a73
git apply /path/to/lux-data-diversity/pretraining/bert24.patch
pip install -r /path/to/lux-data-diversity/pretraining/requirements.txt
pip install <flash-attn wheel URL from requirements.txt>
```

`requirements.txt` pins the exact versions used for the runs. This is a separate environment from the top-level [`../requirements.txt`](../requirements.txt) (fine-tuning and analysis), whose `torch`, `numpy` and `wandb` versions Composer 0.32.1 does not allow. Composer's `[nlp]` extra is not used because it caps `transformers<4.54`, while the runs used `transformers==4.57.0`. That release has since been yanked on PyPI, but the exact pin still installs.

The patch (`bert24.patch`):
- disables passing `fsdp_config` to the Composer `Trainer` (removed in newer Composer),
- uses `tokenizer.pad_token` instead of the private `_pad_token` (newer `transformers`),
- loads checkpoints with `composer.utils.safe_torch_load` (newer `torch` defaults to `weights_only=True`).

Set the paths used by the configs and scripts:

```bash
export BERT24_DIR=/path/to/bert24
export LUX_DATA_DIR=/path/to/data      # holds <dataset>.txt, tokenizers, mds_data/
export LUX_RUNS_DIR=/path/to/runs      # checkpoints are written to $LUX_RUNS_DIR/<run_name>
export WANDB_ENTITY=<your-wandb-entity> # required (see below)
export WANDB_PROJECT=luni              # optional, defaults to "luni"
```

The configs log to Weights & Biases, and `WANDB_ENTITY` must be set. With `autoresume: true`, Composer looks for a checkpoint through the W&B logger on a fresh start and fails if no entity is configured. To train without a W&B account, set `WANDB_MODE=offline` and any entity name. Extra `key=value` arguments to `train_encoder.sh` are passed on to `main.py` as config overrides, e.g. `max_duration=20ba` for a quick test.

## Pipeline

```bash
bash scripts/train_tokenizers.sh                 # 1. tokenizers
bash scripts/prepare_data.sh                     # 2. text -> MDS (first 1,024 lines = validation split)
bash scripts/train_encoder.sh mini luni          # 3. pretrain (repeat for each size × setting)
bash scripts/convert_encoder.sh mini luni        # 4. final checkpoint -> Hugging Face (ModernBertForMaskedLM)
```

**Conversion to Hugging Face.** `convert_encoder.sh` converts `latest-rank0.pt` (the final checkpoint; pass a different path as the third argument if needed) to `$LUX_RUNS_DIR/<run_name>/huggingface/`. `convert_to_hf.py` starts from the matching Ettin config (`jhu-clsp/ettin-encoder-68m` for mini, `-150m` for base), and takes the vocabulary size and special-token IDs from the run's tokenizer, so `pad_token_id` is 2 (see *Known quirks*).

**Input format and shuffling.** Each `<dataset>.txt` holds one sequence per line and **must already be shuffled** at the line level. `text_to_mds.py` does not shuffle: it keeps the file order and uses the first 1,024 non-empty lines as the validation split, so an unshuffled file gives a validation set drawn from a single source. During training the train split is shuffled again by the data loader (`shuffle: true`, `shuffle_seed: 21`).
