# MedGAN: Medical Generative Adversarial Network

Production-level implementation of MedGAN for the Katabatic framework.

## Paper

**Generating Multi-label Discrete Patient Records using Generative Adversarial Networks**
Edward Choi et al., MLHC 2017
[arXiv:1703.06490](https://arxiv.org/abs/1703.06490)

## Overview

MedGAN uses a three-component architecture:

1. **Autoencoder** - Compresses high-dimensional binary/count data
2. **Generator** - Generates synthetic data in the latent space
3. **Discriminator** - Distinguishes real from synthetic representations

## Installation

```bash
poetry install --extras medgan
```

## Usage

```python
from katabatic.experimental.models.medgan import MEDGAN
from katabatic.pipeline.train_test_split.pipeline import TrainTestSplitPipeline

pipeline = TrainTestSplitPipeline(model=MEDGAN)
pipeline.run(
    input_csv='data/adult.csv',
    output_dir='sample_data/adult',
    synthetic_dir='synthetic/adult/medgan',
    real_test_dir='sample_data/adult'
)
```

See `benchmarks/examples/medgan/` for full runs.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `encoder_dim`, `latent_dim` | `128`, `128` | Autoencoder encoder and latent sizes. |
| `generator_hidden_dim`, `discriminator_hidden_dim` | `128` | Hidden layer sizes. |
| `generator_num_layers`, `discriminator_num_layers` | `2` | Number of layers. |
| `ae_pretrain_epochs` | `100` | Autoencoder pretraining epochs. |
| `gan_epochs` | `1000` | GAN training epochs. |
| `batch_size` | `1000` | Training batch size. |
| `ae_lr`, `generator_lr`, `discriminator_lr` | `1e-3` | Learning rates. |
| `dropout` | `0.1` | Dropout rate. |
| `bn_decay` | `0.99` | Batch-normalisation decay. |
| `random_state` | `42` | Seed. |
| `device` | `None` | Torch device; chosen automatically when `None`. |

## Key Features

- 🏥 Designed for binary/count medical records
- 🎯 Works with any high-dimensional tabular data
- 🚀 Two-phase training (AE pretraining + GAN)
- 📊 Excellent for sparse, high-dimensional data

## Architecture

```
Input Data
    ↓
Autoencoder (Pretrained)
    ↓ (encode to latent space)
Latent Representation
    ↑
Generator ← Noise
    ↓
Discriminator (Real vs Fake)
```

## Citation

```bibtex
@inproceedings{choi2017generating,
  title={Generating multi-label discrete patient records using generative adversarial networks},
  author={Choi, Edward and Biswal, Siddharth and Malin, Bradley and Duke, Jon and Stewart, Walter F and Sun, Jimeng},
  booktitle={Machine Learning for Healthcare Conference},
  pages={286--305},
  year={2017}
}
```

## Evaluation and Known Limitations

Benchmark scripts for all five datasets are in [benchmarks/examples/medgan/](../../../benchmarks/examples/medgan/). Results are written to the Katabatic results folder in the standard six-dimension format.

MedGAN is designed for binary and count medical records. On general tabular benchmarks it can lose the class label (label collapse), so its utility scores should be read with that in mind.
