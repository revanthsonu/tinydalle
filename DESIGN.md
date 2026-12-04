# Design notes and tradeoffs

This document explains every significant design choice in `tinydalle`: what was
chosen, what the alternatives were, what the choice costs, and when you should
change it.

**How much to trust each claim.** Every decision is tagged with its evidence:

- **Measured.** Backed by a number from this repo's reference run
  (`runs/default`) or from a side experiment during development. Side
  experiments are named as such; their logs are not in the repo.
- **Not tested.** Reasoning or common practice that was not ablated here.
  Treat these as defaults to question, not findings.

Most choices are *not tested*. A one-day toy project cannot ablate 40
decisions, and pretending otherwise would be worse than saying so.

---

## 0. Global decisions

### Two-stage model (VQ-VAE tokenizer + autoregressive prior)
- **Choice:** Train a VQ-VAE first and freeze it. Then train a transformer on
  its tokens. This is the DALL·E 1 / VQGAN recipe.
- **Alternatives:** A diffusion model on pixels or latents (the dominant
  approach today). A masked-token model such as MaskGIT, which uses the same
  tokenizer with parallel decoding. An end-to-end model in pixel space.
- **Why:** Each stage can be checked on its own: reconstruction quality first,
  then likelihood. It also shows the "images as a language" idea most
  directly, and every part is small enough to write by hand.
- **Cost:**
  - The VQ decoder caps image quality: the prior can never beat
    reconstruction.
  - Errors compound across the two stages, and the stages cannot be tuned
    jointly.
  - Autoregressive sampling takes one network call per token (36 here).
    MaskGIT needs about 8; a diffusion model needs 20–50 calls but generates
    every location at once.
- **Evidence:** Measured. The Fréchet-distance floor set by the VQ decoder is
  5.6; the best generated FD is 58. So the prior, not the tokenizer, is the
  bottleneck in this run.

### Pure JAX, no Flax or Optax
- **Choice:** Parameters are nested dicts. Layers, AdamW, schedules,
  attention and the KV cache are all written by hand (`tinydalle/nn.py`).
- **Alternatives:** Flax/Equinox for modules, Optax for optimizers.
- **Why:** The goal was to implement every piece. Plain pytrees also make
  `jit`, `grad` and checkpointing obvious.
- **Cost:**
  - No module system: parameter names are dict keys, and shape errors show up
    late.
  - No mixed precision, sharding or optimizer-state partitioning.
  - Easy to make subtle mistakes. One happened during development: `m` and
    `v` in Adam shared buffers, which broke buffer donation. It is fixed in
    `adam_init`.
- **When to change:** As soon as you scale past one device, or want to try
  optimizers quickly.

### Scale chosen for a 2-core CPU
- **Choice:** 24×24 images, 36 image tokens, an 868k-parameter transformer,
  26 minutes end to end.
- **Why:** The project should run anywhere, including on a laptop with no GPU.
- **Cost:** Every finding is about a toy. In particular, how CFG behaves at
  this scale may not carry over to large models.
- **Evidence:** Measured. Transformer training takes about 21 of the 26
  minutes, at 0.27–0.32 s per step.

---

## 1. Toy multimodal dataset (`tinydalle/data.py`)

### Procedural shapes instead of a real dataset
- **Choice:** Render one shape per image from five independent attributes:
  size (2), colour (6), shape (4), vertical position (2) and horizontal
  position (2). That gives 192 combinations.
- **Alternatives:** Captioned real images (CIFAR plus labels, COCO crops) or
  MNIST with digit captions.
- **Why:**
  1. Ground truth is exact, so prompt fidelity can be scored automatically.
  2. Data is free and unlimited.
  3. We know exactly which combinations the model has seen.
- **Cost:** Real images have texture, clutter and ambiguous captions; this
  data has none of them. Conclusions about realism do not transfer.

### Attribute design
- **Choice:** Five attributes with uniform, independent values.
- **Why:** Independence means the caption carries a known amount of
  information: log₂(192) ≈ 7.6 bits, or log₂(176) ≈ 7.5 bits over the
  training combinations. That bound turned out to be useful for diagnosis
  (see §6, condition dropout).
- **Cost:** There is only one object, so there is no *binding* problem.
  "Red circle and blue square" is the hard compositional case for real
  text-to-image models, and this dataset never tests it.
- **When to change:** Add a second object and relations ("left of") to stress
  the model properly. That roughly doubles the image complexity and lengthens
  the captions.

### Image size 24×24
- **Alternatives:** 16×16 (16 tokens) or 32×32 (64 tokens).
- **Why:** At 16×16 a small triangle is about 6 px wide and barely different
  from a circle. At 32×32 the sequence grows from 45 to 73 tokens, which on
  CPU roughly doubles the cost per step. 24×24 is the smallest size where
  shapes stay clearly legible.
- **Evidence:** Not tested as an ablation. Step cost was measured only for
  the chosen size.

### Jitter: position, radius and brightness
- **Choice:** Centres move by ±12% of the image (±2.9 px), radius by ±10%,
  and brightness is scaled by a factor between 0.85 and 1.0.
- **Why:**
  - Without jitter, each combination is exactly one image. The task becomes a
    192-row lookup table and the diversity metric means nothing.
  - Jitter also forces the VQ-VAE to handle sub-patch offsets.
- **Cost:** Jitter makes the tokenizer's job harder. Edges fall at arbitrary
  sub-patch positions, so many more distinct patch appearances must be
  coded.
- **Evidence:** Measured. Error on foreground pixels (MSE 0.0081) is about 8×
  the image-wide average (0.00105). Edges are where the reconstruction error
  lives.

### Black background
- **Why:** It is simple, and the shapes contrast with it strongly.
- **Cost:** Most tokens are a single "background" code. A shape covers
  roughly 4–9 of the 36 patches, so an estimated 75–90% of tokens are
  background (estimated from shape sizes, not counted). Two
  consequences follow:
  1. Codebook perplexity looks low (30.6) even though all 256 codes are used.
  2. Average loss is dominated by easy tokens, which hides errors on the
     tokens that matter.
- **When to change:** Use coloured or textured backgrounds if you want the
  tokenizer and prior to work harder. Otherwise, report metrics on foreground
  tokens only.

### Caption templates
- **Choice:** Three templates with different word orders. For example,
  `a {size} {color} {shape} at {vpos} {hpos}` and
  `{vpos} {hpos} : {size} {color} {shape}`.
- **Why:** With a single template, attribute *k* always sits at the same
  token position. The model could then read fixed slots instead of the
  words. Varying the order forces it to attend by content.
- **Cost:** The vocabulary is still tiny and closed (22 words), with no
  synonyms, negation or paraphrase.
- **Evidence:** Not tested. A single-template control run would show how much
  this matters.

### Word-level tokenizer with `<pad>` and `<null>`
- **Alternatives:** Character-level, BPE, or a pretrained tokenizer and text
  encoder.
- **Why word-level:** The vocabulary is closed, and one word = one attribute
  makes the attention maps readable.
- **Why `<null>` is a separate token from `<pad>`:**
  - Pad positions are masked out of attention.
  - If the empty prompt were all pads, every text key would be masked. The
    model could still run, but "no caption" would look like "very short
    caption".
  - A dedicated visible `<null>` gives the unconditional mode an unambiguous
    signal.
- **Cost:** An unknown word is a hard error. `generate.py` prints the
  vocabulary instead of guessing.

### Held-out split with pairwise coverage
- **Choice:** Hold out 16 of the 192 combinations. Every pair of attribute
  values (for example "blue" + "triangle", "large" + "bottom") must still
  appear in training.
- **Alternatives:** Random hold-out (a value pair might never be seen), or
  holding out a whole value (zero-shot, which is far harder).
- **Why:** This tests genuine composition of seen parts. If a pair were
  missing, a failure could not be told apart from a missing concept.
- **Cost:** Only 16 combinations × 16 samples = 256 images. The estimates are
  noisy.
- **Evidence:** Measured. Held-out accuracy for plain CFG at w=1 was 0.711 in
  the reference run and 0.602 in a side experiment, which differed only in
  sampling keys and judge seed. Treat held-out differences under about 10
  points as noise.

---

## 2. Patch encoder and decoder (`tinydalle/vqvae.py`)

### Patch size 4 (6×6 = 36 tokens)
- **Alternatives:**
  - Patch 2: 144 tokens. Reconstruction is near-perfect, but the prior's
    sequence is 4× longer, attention cost is about 16× higher, and sampling
    takes 144 steps.
  - Patch 8: 9 tokens. Each 8×8×3 patch has huge variety (a whole shape
    plus its position offset), so a 256-entry codebook cannot cover it and
    reconstructions blur.
- **Tradeoff:** This is the central lever of the whole pipeline. *Tokens per
  image* trades reconstruction fidelity against the difficulty and cost of
  the prior.
- **Evidence:** Patch 4 was measured (29.8 dB PSNR). The others were not
  tested.

### Patchify + residual blocks with 3×3 convolutions over the patch grid
- **Choice:**
  - A non-overlapping 4×4 patchify followed by a linear projection. This is
    exactly equivalent to a stride-4 convolution with a 4×4 kernel.
  - Then two residual blocks: `h + Dense(GELU(Conv3x3(LayerNorm(h))))`.
- **Alternatives:**
  1. A per-patch MLP only. Each token sees only its own pixels.
  2. A VQGAN-style CNN with gradual downsampling.
  3. A ViT encoder with global attention.
- **Why:** Option 1 is the purest "patch encoder", but a token cannot tell a
  circle's left edge from a square's left edge without looking at its
  neighbours. Two 3×3 blocks give each token a 5×5-patch (20 px) receptive
  field, enough to see most of a shape. Options 2 and 3 are heavier and
  bring nothing at 24×24.
- **Cost:** Context-dependent tokens are a double-edged sword:
  - A token's meaning now depends on its neighbours, which makes the
    codebook more expressive.
  - The *decoder* also mixes neighbours. So one wrong token from the prior
    can smear into adjacent pixels instead of staying confined to its 4×4
    square.
- **Evidence:** Not tested against the per-patch MLP.

### LayerNorm on channels
- **Alternatives:** BatchNorm (needs running statistics and behaves
  differently in train and eval) or GroupNorm.
- **Why:** It is stateless, which keeps the training step a pure function and
  easy to `jit`.
- **Cost:** It normalises every spatial position independently, and on
  mostly black inputs this can amplify tiny noise. That was not observed as a
  problem here.

### Inputs in [−1, 1], linear output, MSE loss
- **Alternatives:**
  - A sigmoid output.
  - Perceptual (LPIPS) and adversarial losses, as in VQGAN.
  - L1 loss.
- **Why:** The images are flat-coloured shapes. MSE's tendency to blur
  ambiguous regions barely matters, and a GAN loss would add a discriminator
  and training instability for little gain.
- **Cost:**
  - MSE is dominated by background pixels (see §1, black background).
  - Colours at edges get averaged: an early run turned yellow edges orange.
- **When to change:**
  - Weight the loss by a foreground mask if edges matter.
  - Add a perceptual or adversarial loss for natural images. MSE-only VQ-VAEs
    look badly blurred on real photos.

### Width: hidden 64, latent dimension 16
- **Why:** The model is small enough that VQ-VAE training is about 2 of the 26
  minutes, and the reconstructions were good enough for the judge to score
  97.7% on them.
- **Evidence:** Measured: PSNR 29.8 dB, and the judge's accuracy on
  reconstructions. Not tested: whether more width helps the downstream
  prior.

---

## 3. Vector quantisation and VQ-VAE training (`tinydalle/vqvae.py`)

### Nearest-neighbour quantisation with the straight-through estimator
- **Choice:** `z_q = codebook[argmin ||z - e_k||²]`, with the gradient passed
  through by `z + stop_gradient(z_q - z)`.
- **Alternatives:**
  - Gumbel-softmax relaxation (the dVAE in DALL·E 1).
  - FSQ (finite scalar quantisation: round each latent dimension to a few
    levels; no codebook, so no collapse).
  - LFQ (lookup-free quantisation).
- **Why:** It is the canonical VQ-VAE and the clearest to implement and
  explain.
- **Cost:**
  - The straight-through gradient is biased: the decoder is trained on
    `z_q`, but the encoder receives gradients as if it had produced `z_q`.
  - It is the source of codebook collapse, hence all the machinery below.
- **When to change:** FSQ is a strong modern default. It removes EMA, dead
  codes and the commitment loss in one step. Try it if you find yourself
  tuning restart thresholds.

### Codebook size K = 256
- **Tradeoff:**
  - A larger K improves reconstruction (finer patch vocabulary).
  - But it makes the prior's job harder: more classes per softmax, and fewer
    training examples per code (30,000 images × 36 tokens / K).
  - A smaller K forces several edge patterns to share one code.
- **Evidence:** Measured: all 256 codes are used on the training set. Other
  values of K were not tested.

### Latent dimension 16
- **Why:** Euclidean nearest-neighbour search works better in low dimensions,
  where distances are less concentrated. Low-dimensional codes also die less
  often. ViT-VQGAN uses 8–32 dimensions for this reason.
- **Cost:** Less information per token before quantisation. At K=256 the
  codebook, not the dimension, is the bottleneck anyway.

### EMA codebook updates instead of a codebook loss
- **Choice:**
  - Keep running averages of per-code assignment counts and summed encoder
    outputs, with decay 0.99.
  - Set each code to their ratio, with Laplace smoothing on the counts.
- **Alternatives:** The original VQ-VAE codebook loss,
  `||sg(z) − e||²`, optimised by Adam.
- **Why:** EMA is effectively online k-means. It converges faster, needs no
  learning rate for the codebook, and was more stable in VQ-VAE-2.
- **Cost:**
  - The codebook sits outside the gradient path, so the training step has to
    carry an extra state dict.
  - The decay rate is one more hyperparameter.
  - Laplace smoothing stops a zero count from producing a division by zero
    (NaN codes).

### Commitment loss with β = 0.25
- **Why:** Without it, encoder outputs can drift arbitrarily far from the
  codes. 0.25 is the standard value from the VQ-VAE paper.
- **Evidence:** Not tested.

### Data-dependent codebook initialisation
- **Choice:** Initialise the codebook as 256 randomly chosen encoder outputs
  from the first 512 images.
- **Alternative:** Random Gaussian codes.
- **Why:** Random codes may lie far from any encoder output and never be
  selected; they are dead from step 0.

### Dead-code restarts sampled in proportion to quantisation error
- **Choice:**
  - Every 25 steps, for the first 80% of training, find every code whose EMA
    count is below 1.0. The expected count is 18 per step: 128 images × 36
    tokens / 256 codes.
  - Re-seed each such code with an encoder output, sampled with probability
    proportional to how badly that output is currently quantised.
- **Alternatives:** Restart from *uniformly* sampled encoder outputs (the
  common version), or no restarts.
- **Why weight by error:** Most patches are black background. Uniform
  sampling would re-seed most dead codes onto yet more background, wasting
  them. Sampling by error targets badly represented edges and colours (this
  is like k-means++ seeding).
- **Why stop at 80%:** The codebook should settle before the final weights
  are used to tokenise the data. A late restart moves a code that the
  decoder has not yet adapted to.
- **Cost:** Three hyperparameters (threshold, period, cut-off), and
  sensitivity to the threshold.
- **Evidence:**
  - Side experiment (measured): with threshold 0.05 and restarts every 50
    steps, batch perplexity collapsed to about 2 near step 250 before partly
    recovering.
  - Reference run (measured): with threshold 1.0 every 25 steps, all 256
    codes are active at the end.
  - Not tested: error-weighted versus uniform sampling, as an isolated
    comparison.

### Metrics: active codes, not just perplexity
- **Why:** Perplexity (30.6) is dragged down by the background code, so it
  looks like collapse even when all 256 codes are in use. The log therefore
  reports both, and the usage histogram (`figures/03`) shows the long tail.

---

## 4. Multimodal sequences and embeddings (`tinydalle/transformer.py`)

### Single stream: `[caption] [BOI] [image tokens]`
- **Alternatives:**
  1. An encoder-decoder with cross-attention (Parti, Muse).
  2. A frozen pretrained text encoder (T5 or CLIP) whose embeddings are
     prepended.
- **Why:** One decoder-only network learns both text understanding and image
  generation, as in DALL·E 1. It is the least code, and there is one
  attention mechanism to understand.
- **Cost:**
  - Caption tokens take up sequence length (8 of the 44 input positions).
  - The text representation is learned from scratch on 30,000 captions. That
    is fine for a 22-word vocabulary, but hopeless for open-ended text.
- **When to change:** For real captions, use a pretrained text encoder (option
  2). It is the single biggest lever for prompt understanding.

### Shared vocabulary with offsets
- **Choice:** Text ids are `[0, 24)`, `BOI` is 24, and image code *c* is
  `25 + c`. That makes 281 entries in total and one embedding table.
- **Alternative:** Separate text and image embedding tables, with a
  modality-dependent lookup.
- **Tradeoff:** The two are mathematically equivalent. A shared table is
  simpler and matches the "everything is a token" framing.

### `BOI` (begin-of-image) token
- **Why:** The first image token needs a position whose output predicts it.
  `BOI` provides that position and marks the boundary between text and image.
  Without it, the last caption token, which is often `<pad>`, would have to
  predict the first image token.

### Learned absolute 1-D position embeddings
- **Alternatives:**
  - Separate 2-D row and column embeddings for image tokens.
  - RoPE or ALiBi.
- **Why:** It is the simplest option, and with only 44 positions there is
  plenty of data per position.
- **Cost:** The model must *learn* that token *i* and token *i + 6* are
  vertical neighbours. A factorised row + column embedding gives that
  structure for free.
- **Evidence:** Not tested. This is the cheapest likely improvement for shape
  accuracy, the weakest attribute.

### Modality embedding (text vs image)
- **Honest assessment:** In this layout it is **redundant**. Positions 0–7
  are always text and 8+ always image, so position embeddings already encode
  modality.
- **Why keep it:** It costs 256 parameters, documents intent, and becomes
  necessary if you ever use variable-length captions or interleaved
  sequences.

### Fixed caption length 8, right-padded
- **Alternative:** Variable length with sequence packing.
- **Why:** Static shapes, which JAX's `jit` requires (a new shape means a
  recompile).
- **Cost:** It wastes compute on padding (25% of the text positions for a
  6-word caption). Captions longer than 8 words raise an error.

### Raster-order image tokens
- **Alternatives:** Spiral or centre-out ordering; random-order or masked
  modelling (MaskGIT); coarse-to-fine (VAR).
- **Why:** It is the standard choice and the simplest.
- **Cost:** Raster order is a real inductive bias. The model commits to the
  top rows before "placing" a bottom-right shape, so most early tokens are
  just predicting background. An ordering that decides layout first might
  improve position and shape coherence.
- **Evidence:** Not tested.

### Prefix-LM attention mask
- **Choice:** Caption tokens attend to each other bidirectionally. Image
  tokens attend to the whole caption plus earlier image tokens. `<pad>` keys
  are masked.
- **Alternative:** Fully causal attention everywhere, as in GPT and DALL·E 1.
- **Why:** The caption is fully known before generation starts, so there is
  no reason for word 2 to be blind to word 5. With varied word order,
  bidirectional text lets every caption position build a representation of
  the *whole* caption.
- **Cost:** The model can no longer be used to generate captions
  autoregressively, which is not a goal here.
- **Evidence:** Two tests check that no future image token leaks into the
  mask, and that the KV-cached path agrees with the full pass. The effect on
  accuracy was not ablated.

### Loss on image tokens only; output head over the 256 codes only
- **Alternatives:** Also predict caption tokens, which models p(text) and
  makes captioning possible. Or a head over the full 281-token vocabulary.
- **Why:**
  - The caption is the condition, not the target.
  - Restricting the head to image codes means probability mass is never
    wasted on text tokens.
  - It also means a text token can never be sampled in the middle of an
    image.
- **Cost:** The model has no language-model objective, so its text
  representation comes only from what helps image prediction.

---

## 5. Transformer backbone (`tinydalle/transformer.py`)

### Pre-LayerNorm blocks
- **Alternative:** Post-LN, as in the original Transformer.
- **Why:** Pre-LN trains stably without careful warmup or learning-rate
  tuning; post-LN often diverges early.
- **Cost:** At depth, Pre-LN can underuse its later layers. That is
  irrelevant at 4 layers.

### Size: d_model 128, 4 layers, 4 heads (head dim 32), MLP ratio 4
- **Why:** It fits the CPU budget.
- **Evidence:**
  - Measured: about 0.27 s per step at batch 64 for this size, in a
    pre-run timing probe; the full run averaged about 0.32 s per step.
  - Measured: training NLL is still falling while validation flattens (see
    §6, overfitting), so the model has enough capacity to memorise. More
    capacity alone is not the fix.
  - Not tested: whether depth specifically helps held-out shape accuracy.

### GPT-2-style residual init
- **Choice:** The output projections of attention and MLP are scaled by
  1/√(2L).
- **Why:** It keeps the residual stream's variance roughly constant with
  depth at initialisation.
- **Evidence:** Not tested.

### Attention written out with `einsum`
- **Choice:** Explicit Q, K and V; scores scaled by 1/√d_head; masked entries
  set to −1e30 before the softmax.
- **Alternative:** `jax.nn.dot_product_attention` or flash attention.
- **Why:** The point was to implement it. With 44 tokens the O(T²) memory is
  negligible.
- **Cost:** It is slower and needs more memory at long sequence lengths. It
  is the first thing to swap if the image grid grows.
- **Why −1e30 and not −∞:** A row whose keys are all masked would give
  softmax(−∞, …) = NaN. With −1e30 it degrades to a uniform average instead.

### No dropout
- **Why:**
  - The data is procedural, so the right fix for overfitting is more data,
    not regularisation.
  - It also keeps the training step free of random-number plumbing beyond
    condition dropout.
- **Evidence:** Measured: overfitting appeared anyway (§6). Dropout was not
  tested. Generating more data is the cheaper fix.

### No weight tying
- **Why:** The input embedding covers 281 tokens; the output head covers only
  the 256 image codes. They could be tied over the image-code rows, but at
  this size it saves only 33k parameters.

### float32 throughout
- **Cost:** About 2× slower than bfloat16 on accelerators. On CPU there is no
  gain from bfloat16.

---

## 6. Transformer training (`tinydalle/transformer.py`, `nn.py`)

### Condition dropout (`p_uncond = 0.15`)
- **Choice:** With probability 0.15, replace the whole caption with 8
  `<null>` tokens. One network then learns both p(x | text) and p(x), which
  classifier-free guidance requires.
- **Alternatives:**
  - Train a separate unconditional model, at double the cost.
  - Drop individual words instead of the whole caption. That gives partial
    conditioning but no clean p(x).
- **The tradeoff:** A higher p trains the unconditional branch better but
  wastes more conditional signal; typical values are 0.1–0.2.
- **Evidence (measured, and the most important diagnostic in the repo):**
  - The gap in NLL between unconditional and conditional predictions is about
    16 bits per image.
  - A caption is a function of 5 attributes, so it can carry at most
    log₂(176) ≈ 7.5 bits about the image.
  - So more than half the gap comes from the null branch being **underfit**,
    not from the captions being informative.
  - A weak null branch makes `cond − uncond` noisy, which plausibly causes
    the CFG breakdown in §7.
  - Not tested: raising p to 0.2–0.3. This is the first experiment to run.

### AdamW
- **Settings:**
  - β₂ = 0.95 for the transformer, 0.99 for the VQ-VAE.
  - Weight decay 0.01 on every ≥2-D parameter in the transformer. That
    includes the embedding tables.
  - No weight decay in the VQ-VAE.
- **Why β₂ = 0.95:** It is the usual choice for transformers. It reacts
  faster to gradient-scale changes and reduces loss spikes.
- **Cost:** Decaying the embeddings is a choice many implementations avoid.
  It shrinks rarely used token embeddings toward zero. Here every token is
  frequent, so it is harmless, but be aware of it.
- **Evidence:** Not tested.

### Learning-rate schedule
- **Settings:** Peak 1e-3, 200 warmup steps, cosine decay to 10% of peak,
  gradient clipping at a global norm of 1.0.
- **Why:** Small models tolerate high learning rates. Warmup protects the
  early Adam steps, whose variance estimates are poor. Clipping guards
  against rare spikes.
- **Evidence:** Not tested. No learning-rate sweep was done.

### Training budget: batch 64 × 4,000 steps
- **What it means:** 256,000 sequences, about 8.5 passes over the 30,000
  training images.
- **Evidence (measured):** Validation NLL flattens near 0.75 nats per token
  while training NLL keeps falling (0.64, and that figure is inflated by the
  15% of dropped captions). The model has started to memorise images.
- **Fix:** Data is free here, so raise `n_train` or re-render images every
  epoch. Lowering the number of steps would throw away the useful part of
  training.

### Tokenise once up front with a frozen VQ-VAE
- **Alternative:** Tokenise on the fly from freshly rendered images.
- **Why:** It is fast. Tokenising 30,000 images takes seconds, and the
  training loop then only indexes arrays.
- **Cost:** It ties the dataset to a fixed size, which is exactly the source
  of the overfitting above. On-the-fly rendering and tokenising would remove the problem. The
  VQ encoder is small next to the transformer, so the extra cost should be
  modest (not measured).

### Loss units
- **Choice:** Training logs report nats per image token. The metrics file
  reports bits per token.
- **Why:** Bits make the information-theory comparison in the condition
  dropout section possible.

---

## 7. Guided sampling (`tinydalle/transformer.py`)

### KV-cached decoding inside `lax.scan`
- **Choice:**
  - One prefill pass over caption + BOI.
  - Then 35 single-token steps. Each writes its key and value into a
    preallocated cache with `dynamic_update_slice`.
  - The whole loop is one compiled `lax.scan`.
- **Alternative:** Recompute the full sequence at every step.
- **Why:** At 44 tokens, recomputing would actually be fast enough. The cache
  is here because it is how real autoregressive models sample, and it is
  where subtle bugs hide.
- **Cost:**
  - Cache size and mask logic must be exactly right, or decoding silently
    differs from training.
  - The fixed-size cache wastes memory on unwritten slots, which is needed
    to keep shapes static.
- **Evidence:** `test_kv_cache_matches_full_forward` checks that cached logits
  equal full-pass logits to within 1e-5.

### Conditional and unconditional streams in one batch of 2B
- **Why:** It needs one forward pass per step instead of two, and both
  streams share the sampled token.
- **Cost:** It doubles memory per step. At w = 1 the unconditional half is
  computed and then ignored.

### Guidance in logit space: `u + w·(c − u)`
- **Detail:** Raw logits differ from log-probabilities by a constant per
  row. That constant passes through the formula unchanged and cancels in the
  softmax. So guiding logits and guiding normalised log-probabilities give
  identical samples, and there is no need to normalise first.
- **Meaning of w:** w = 0 is unconditional, w = 1 is plain conditional, and
  w > 1 extrapolates away from the unconditional distribution.

### Plain CFG breaks down above w ≈ 1 (measured)
- **Measured:** All-five-correct accuracy on seen combinations goes 0.81 →
  0.51 → 0.21 at w = 1 → 3 → 5. Fréchet distance goes 58 → 431 → 1254.
  Samples fill with scattered single-patch junk (`figures/05a`).
- **Explanation (reasoned, not proven):**
  - For codes that both branches consider nearly impossible, `c − u` is a
    difference of two poorly estimated small numbers: mostly noise.
  - Multiplying that noise by w lets some of those codes overtake the
    background code at random positions.
  - An underfit unconditional branch (§6) makes the noise worse.
- **Top-k does not fix it:**
  - Side experiment (measured): top-k = 16 on the guided logits gave no
    meaningful improvement.
  - The junk codes rank *inside* the top 16 after guidance, so filtering
    after guiding comes too late.

### Fix: guidance only inside the conditional nucleus (`cond_top_p = 0.8`)
- **Choice:**
  - Before sampling, mask every code outside the smallest set that holds 80%
    of the *conditional* model's probability.
  - Guidance then only re-ranks codes the conditional model already finds
    plausible.
- **Evidence (measured):** At w = 3, all-correct rises from 0.51 to 0.95 on
  seen combinations and from 0.42 to 0.86 on held-out ones. FD drops from 431
  to 108.
- **Costs (also measured):**
  1. **Diversity falls below real data.** Within-prompt diversity is 0.130 at
     w = 3, against 0.172 for real images. The sampler is mode-seeking.
  2. **w = 0 is no longer unconditional.** The mask comes from the
     conditional branch and leaks the caption: seen-combination accuracy at
     w = 0 is 0.62, not near 0. Use the plain w = 0 row as the
     unconditional baseline.
  3. **Fréchet distance rises again past w = 2** (75 → 108 → 144). The best
     tradeoff point is w = 2–3, not "as high as possible".
  4. Not tested: other values of p.
- **Related alternatives (not tested):**
  - Lower the sampling temperature instead of guiding.
  - Ramp guidance up over the decoding steps.
  - Fix the null branch first (§6) and see whether plain CFG recovers.

### Static batch shapes when sampling
- **Choice:** The last partial batch is padded to `sample_batch`.
- **Why:** Every new shape triggers an XLA recompile, which takes seconds.
  The wasted compute on padding rows is cheaper.

---

## 8. Evaluation (`tinydalle/evaluate.py`)

### A learned judge instead of a human or CLIP
- **Choice:** A small CNN (3 convolutional layers, a 128-dimensional feature
  layer, one head per attribute).
- **Alternatives:**
  - CLIP score. Meaningless on 24×24 synthetic images.
  - Human rating. Doesn't scale.
  - **Rule-based checks.** Colour from mean foreground RGB, position from the
    pixel centroid, size from pixel area.
- **Why a classifier:** Shape needs a learned recogniser, and one model for
  all five attributes keeps the code small.
- **Cost:** The judge has its own error rate, which caps the measurable
  fidelity.
  - Measured: it gets all five right on 99.2% of real images and 97.7% of
    VQ reconstructions.
  - So a generator score of 95% is near the ceiling and should not be read
    as "5% wrong".
- **When to change:** Replace size, colour and position with the exact rules
  above. Keep the classifier only for shape. That removes most of the judge
  noise for free.

### Judge trained on real images and VQ reconstructions
- **Why:** Every generated image goes through the VQ decoder. A judge that
  has only seen crisp real images could misread decoder artefacts as
  attribute errors.
- **Evidence:** Measured: on reconstructions it is 1.5 points worse than on
  real images even with this training. Without it, the gap would likely be
  larger (not tested).

### Fréchet distance in the judge's feature space ("FID-lite")
- **Alternative:** Standard FID with Inception-v3, which needs 299×299
  natural images and is meaningless here.
- **Why:** It is the same maths as FID on the features we have.
- **Costs:**
  1. The features were trained to recognise attributes. They may ignore
     artefacts that do not change the attributes. (They did catch the junk
     patches: FD 1254 at plain w = 5.)
  2. A 128-dimensional covariance from 704 samples is noisy and biased.
     Compare FD values only within this setup, never against published FID
     numbers.
  3. The VQ floor (5.6) is the meaningful baseline, not 0.

### Within-prompt diversity (RMS pixel distance)
- **Why:** It is the simplest possible measure of mode collapse.
- **Cost (measured):** It rewards noise. Plain CFG at w = 5 scores 0.233, the
  "most diverse" setting, *because* of the scattered junk. Always read
  diversity together with FD and accuracy, never on its own.

### Seen vs held-out combinations reported separately
- **Why:** With 192 combinations and 30,000 images, seen-combination accuracy
  is mostly memorisation. Held-out accuracy is the generalisation number.
- **Measured finding:** On held-out combinations at w = 3 (nucleus), colour,
  size and both position attributes are each 97.7% or higher, while shape is
  86.7%. Composition largely works; shape is the weak attribute. Shape is
  also the attribute spread across the most tokens, which is consistent
  with the raster-order and position-embedding points in §4. That link is
  reasoned, not proven.

### Likelihood: conditional and unconditional bits per token
- **Why:** NLL is the training objective, so it is the most direct check of
  the prior. The conditional-minus-unconditional gap, compared with its
  information-theoretic bound, exposed the underfit null branch (§6). No
  sample-based metric shows that.

### What the evaluation does not do
- **One seed only.** There are no confidence intervals. Held-out numbers
  moved about 10 points between two runs (§1).
- **No human check of realism beyond the figure grids.**
- **No metric for edge quality.** Foreground MSE is reported for the VQ-VAE
  only, not for generated images.

---

## Pipeline engineering (`run_pipeline.py`)

- **One script, stages in order, fixed seeds.**
  - Measured: a second full run reproduced the same losses at steps 500 and
    1000. On the same hardware the pipeline is deterministic.
  - Determinism across different hardware or JAX versions is not
    guaranteed.
- **`--quick` mode (about 3 minutes):** It exercises every code path, but its
  numbers are meaningless; the judge reaches only about 57%. Use it for
  smoke tests, never for conclusions.
- **Checkpoint is a pickle of NumPy arrays.**
  - Simple, with no extra dependency.
  - Unpickling can execute arbitrary code, so only load checkpoints you made
    yourself.
  - Switch to `.npz` or Orbax if you share them.
- **The judge is saved in the checkpoint** (`judge_params`), so the
  evaluation can be rerun without retraining it.

---

## What to change first, ranked by expected payoff for effort

1. **Raise `p_uncond` to 0.2–0.3**, then re-test plain CFG. If the null
   branch was the cause, plain guidance may stop breaking down and the
   nucleus filter becomes optional.
2. **Raise `n_train`, or render fresh images every epoch.** This removes
   overfitting at zero design cost.
3. **Row + column position embeddings for image tokens.** A small change,
   aimed at shape accuracy, the weakest held-out attribute.
4. **Rule-based judge for size, colour and position.** This removes judge
   noise from 4 of the 5 attributes.
5. **Run 3 seeds** and report mean ± spread before believing any difference
   under about 10 points on held-out combinations.
6. **Add a second object to each image.** This tests binding, the
   compositional problem that actually matters.
