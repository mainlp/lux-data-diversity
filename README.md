# Repository for Data Diversity Matters: How Varied Data Mixtures Lead to Robust Pretrained Language Models for Luxembourgish

The pipeline has three stages:

1. [`pretraining/`](pretraining/): tokenizers, encoder pretraining and conversion to Hugging Face format. The released models are [LUNI](https://huggingface.co/collections/instilux/luni) (`luni` setting) and [LTZ-E1](https://huggingface.co/collections/instilux/ltz-e1) (`ltz-e1` setting).
2. [`finetuning/`](finetuning/): hyperparameter sweeps and evaluation on the ltzGLUE tasks.
3. Analysis (to be added).

The pretraining corpora are not released.
