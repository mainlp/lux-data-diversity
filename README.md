# Repository for [Data Diversity Matters: How Varied Data Mixtures Lead to Robust Pretrained Language Models for Luxembourgish](https://arxiv.org/abs/2612.04461)

The pipeline has three stages:

1. [`pretraining/`](pretraining/): tokenizers, encoder pretraining and conversion to Hugging Face format. The released models are [LUNI](https://huggingface.co/collections/instilux/luni) (`luni` setting) and [LTZ-E1](https://huggingface.co/collections/instilux/ltz-e1) (`ltz-e1` setting, released as part of [ltzGLUE: Luxembourgish General Language Understanding Evaluation](https://aclanthology.org/2026.findings-acl.476/)).
2. [`finetuning/`](finetuning/): hyperparameter sweeps and evaluation on the ltzGLUE tasks.
3. [`analysis/`](analysis/): significance tests (ASO), and the destandardisation, tokenizer and embedding-alignment analyses.

[`results/`](results/) contains the fine-tuning results reported in the paper (per seed, summarised, and the selected hyperparameters); the analysis scripts read them by default.
[`paper_helpers/`](paper_helpers/) regenerates the paper's LaTeX results and hyperparameter tables.

The pretraining corpora are not released.

## Setup

Fine-tuning, analysis and the paper helpers share one environment (Python 3.12.3):

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Pretraining needs a separate environment for reproducibility: its framework (Composer) requires older `torch`, `numpy` and `wandb` versions than the fine-tuning runs used. See [`pretraining/README.md`](pretraining/README.md).

## License

This repository is licensed under the [GNU General Public License v3.0](LICENSE).
The fine-tuning code in [`finetuning/`](finetuning/) is derived from glux, which is licensed under GPL-3.0; the task modules in [`finetuning/tasks/`](finetuning/tasks/) build on code by Alistair Plum.
Third-party code that is only referenced (bert24 via [`pretraining/bert24.patch`](pretraining/bert24.patch), the ltzGLUE data downloaded by [`finetuning/download_data.sh`](finetuning/download_data.sh)) is not included and remains under its own license.

## Citation

If you use this code or find it useful please cite (preprint for now, to be presented at EACL 2027):
```
@misc{lutgen2026datadiversitymattersvaried,
      title={Data Diversity Matters: How Varied Data Mixtures Lead to Robust Pretrained Language Models for Luxembourgish}, 
      author={Anne-Marie Lutgen and Felicia Körner and Alistair Plum and Christoph Purschke and Barbara Plank},
      year={2026},
      eprint={2612.04461},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2612.04461}, 
}
```
