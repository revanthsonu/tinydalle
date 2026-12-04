# Design notes

The key choices at each stage, and what the reference run (`runs/default`)
measured. A tradeoff marked **measured** comes from that run. Everything
else is reasoning that was not tested against an alternative.

## Choices by stage

### 1. Dataset
| Choice | Main alternative | Tradeoff |
|---|---|---|
| Procedural shapes, 5 attributes, 192 combinations | Real captioned images | Exact ground truth and free data, but no texture, clutter or real language |
| One object per image | Two objects with relations | Simple, but never tests *binding* ("red circle and blue square") |
| 24×24 images | 16×16 or 32×32 | Smallest size where shapes stay legible; 32×32 would roughly double training cost |
| Jittered position, size and brightness | Fixed renders | Makes the diversity metric meaningful, but edges become harder to tokenize |
| 3 caption templates with different word orders | 1 template | Forces the model to read words, not fixed slots |
| 16 held-out combinations; every attribute pair still seen | Random hold-out | Tests composition of seen parts, but only 256 test images, so scores are noisy (**measured**: ±10 points between runs) |

### 2. Patch encoder/decoder
| Choice | Main alternative | Tradeoff |
|---|---|---|
| 4×4 patches, giving 36 tokens per image | 2×2 patches (144 tokens) or 8×8 (9 tokens) | The central lever: more tokens give better reconstruction but a longer, harder prior |
| 3×3 convolutions over the patch grid | One MLP per patch | Each token sees its neighbours, but one bad token can smear into nearby pixels |
| MSE loss only | Perceptual + adversarial loss (VQGAN) | Fine for flat shapes, blurry on real photos; errors concentrate at edges (**measured**: foreground error is 8× the average) |

### 3. Vector quantization
| Choice | Main alternative | Tradeoff |
|---|---|---|
| Nearest-code lookup with straight-through gradients | FSQ (finite scalar quantization) | Canonical and easy to follow, but prone to codebook collapse. FSQ has no codebook to collapse |
| 256 codes of dimension 16 | Bigger or smaller codebook | More codes give better reconstruction but a harder prior; all 256 are used (**measured**) |
| EMA codebook updates | Codebook loss | More stable, no codebook learning rate; one extra decay hyperparameter |
| Dead-code restarts, sampled by quantization error | Uniform restarts, or none | Keeps codes alive. A threshold of 0.05 let usage collapse; 1.0 kept all codes active (**measured**) |

### 4. Multimodal sequences
| Choice | Main alternative | Tradeoff |
|---|---|---|
| Single stream: `[caption] [BOI] [image]` | Pretrained text encoder + cross-attention | One network and simple code, but text is learned from scratch, which only works for a closed vocabulary |
| Prefix-LM mask (caption bidirectional) | Fully causal mask | Every caption word sees the whole caption; the model can no longer generate captions |
| Learned 1-D position embeddings | Separate row and column embeddings | Simplest, but the model must learn 2-D layout itself |
| Raster token order | Masked or coarse-to-fine order | Standard, but the model commits to the top rows before placing the shape |
| Output head over image codes only | Head over the full vocabulary | No probability wasted on text tokens; no captioning ability |

### 5–6. Transformer and training
| Choice | Main alternative | Tradeoff |
|---|---|---|
| Pre-LN, 4 layers, d=128 (868k params) | Larger model | Fits a laptop CPU (about 0.3 s/step); capacity is not the bottleneck |
| 15% of captions replaced with `<null>` | 10–30% | Needed for guidance; too low leaves the null branch underfit (see findings) |
| AdamW, warmup + cosine, gradient clipping | Learning-rate sweep | Standard defaults, not tuned |
| Data tokenized once, up front | Fresh images every epoch | Fast, but fixes the dataset size, which causes the overfitting below |
| No dropout | Dropout | The data is procedural, so more data is the cheaper fix |

### 7. Sampling
| Choice | Main alternative | Tradeoff |
|---|---|---|
| KV cache inside `lax.scan` | Recompute every step | How real models sample; verified equal to the full pass by a test |
| Conditional and unconditional streams in one batch | Two separate passes | One forward pass per step, at double the memory |
| Guidance only inside the conditional top-80% nucleus | Plain classifier-free guidance | Fixes high-guidance artifacts, but reduces diversity and w=0 is no longer unconditional (**measured**) |

### 8. Evaluation
| Choice | Main alternative | Tradeoff |
|---|---|---|
| CNN judge trained on real and VQ-reconstructed images | Exact pixel rules (colour, position, size) | One model for all attributes, but it caps measurable accuracy at 97.7% (**measured**) |
| Fréchet distance in the judge's feature space | Inception FID | Works on 24×24 images; only comparable within this repo |
| Pixel-distance diversity | No diversity metric | Simple, but it rewards noise, so read it alongside Fréchet distance |

## What the experiments showed

**1. Plain classifier-free guidance breaks down above w≈1.** Samples fill with
scattered junk patches
([figure](runs/default/figures/05a_guidance_grid_plain.png)). Restricting
guidance to the codes the conditional model already finds plausible fixes
this. Top-k filtering did not help.

| Sampler | w | Seen | Held-out | Fréchet dist. | Diversity (real = 0.172) |
|---|---|---|---|---|---|
| Plain | 1 | 0.81 | 0.71 | 58 | 0.164 |
| Plain | 3 | 0.51 | 0.42 | 431 | 0.196 |
| Nucleus 0.8 | 2 | 0.93 | 0.81 | 75 | 0.137 |
| Nucleus 0.8 | 3 | 0.95 | 0.86 | 108 | 0.130 |

Seen and held-out columns are the share of images with all five attributes
right. Full sweep: [figure](runs/default/figures/06_guidance_metrics.png).

**2. The unconditional branch is underfit.** The likelihood gap between the
model's unconditional and conditional predictions is about 16 bits per
image. A caption can carry at most log₂(176) ≈ 7.5 bits, so more than half
of the gap is a weak null branch, not caption information. That probably
contributes to finding 1.

**3. Composition mostly works; shape is the weak point.** On held-out
combinations (w=3, nucleus), colour, size and position are each at least
97.7% correct, but shape is 86.7%.

**4. The model has started to overfit.** Validation loss flattens near 0.75
nats per token while training loss keeps falling
([figure](runs/default/figures/04_training_curves.png)).

## Next experiments
1. Raise `p_uncond` to 0.2–0.3, then re-test plain guidance.
2. Render fresh training images every epoch to remove overfitting.
3. Add row and column position embeddings, aimed at shape accuracy.
4. Replace the judge with exact rules for colour, position and size.
5. Run 3 seeds before trusting held-out differences under 10 points.
