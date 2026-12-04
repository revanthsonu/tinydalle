# tinydalle

A small text-to-image model written from scratch in JAX. A VQ-VAE turns
images into discrete tokens, and an autoregressive transformer generates
those tokens from a text prompt, using classifier-free guidance.

It trains end to end on a laptop CPU in about 25 minutes.

![samples](runs/default/figures/05b_guidance_grid_nucleus.png)

## Features

- Pure JAX + NumPy. No Flax or Optax.
- Procedural shapes dataset with captions and held-out attribute
  combinations.
- VQ-VAE with an EMA codebook and dead-code restarts.
- Decoder-only transformer with multi-head attention and a KV cache.
- Classifier-free guided sampling.
- Built-in evaluation: prompt accuracy, Fréchet distance, diversity and
  likelihood.

## Installation

```bash
git clone https://github.com/revanthsonu/tinydalle.git tinydalle && cd tinydalle
pip install "jax[cpu]" numpy matplotlib    # use jax[cuda12] for an NVIDIA GPU
```

## Usage

Train and evaluate the whole pipeline:

```bash
python run_pipeline.py                 # full run, about 25 min on CPU
python run_pipeline.py --quick         # smoke test, about 3 min
```

Generate images from a trained checkpoint:

```bash
python generate.py --prompt "a large blue triangle at bottom left" --guidance 1 3 5
```

Run the tests:

```bash
python -m tests.test_core
```

## Project structure

```
tinydalle/
├── data.py           # dataset, captions, tokenizer
├── vqvae.py          # patch encoder/decoder, vector quantizer
├── transformer.py    # sequences, attention, training step, sampler
├── evaluate.py       # judge classifier and metrics
├── nn.py             # layers, AdamW, LR schedule
└── plots.py          # figures
run_pipeline.py       # end-to-end training + evaluation
generate.py           # sampling from a checkpoint
tests/test_core.py    # correctness checks
runs/default/         # reference run: checkpoint, metrics, figures
```

## Results

Results are from the reference run, at guidance scale w = 3. Accuracy is the
share of images with all five attributes correct, as scored by a trained
judge classifier.

| | Seen prompts | Held-out prompts |
|---|---|---|
| Accuracy | 95% | 86% |

- The VQ-VAE reconstructs images at 29.8 dB PSNR, using all 256 codes.
- The judge itself is 97.7% accurate on reconstructed images, so 95% is close
  to the highest score it can measure.

See [DESIGN.md](DESIGN.md) for the full results and a discussion of the
design tradeoffs.

## Configuration

All hyperparameters are in `CONFIG` at the top of `run_pipeline.py`.
