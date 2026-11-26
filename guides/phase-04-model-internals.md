# Phase 4: How the Models Work Inside

In this phase you open the black box. You install MLX (and confirm PyTorch inside the new package's own environment) on Python 3.12, verify the `src/rag/device.py` that already exists from Phase 3, and then build a separate package, `llm_from_scratch/`, that shares no code with the RAG system. Inside it you write a byte-level BPE tokenizer, a GPT-style transformer (attention, multi-head attention, MLP, layer norm, residuals), a training loop's key pieces, a sampler, a KV cache, a hand-written contrastive (InfoNCE) loss, a block-wise quantiser, and an MLX port of the attention block. You train a 12.3M-parameter GPT on TinyStories on your Mac (MPS), rerun the same script on a free Kaggle GPU, break the model on purpose to see what each part does, and then read Qwen's architecture and map every piece to your own.

Why it matters for the whole system: Phases 5 and 6 train embedders, rerankers and LoRA adapters. You cannot debug a contrastive loss, a LoRA rank choice, a KV-cache memory problem or a quantisation quality drop if attention is a black box. The RAG system itself does not change in this phase. What changes is you: from this point on, every model in the stack is something you can draw and explain.

--------------------------------------------------------------------------------

## At a glance

**Time box (about 38 hours; Roadmap weeks 9-11 at 10 h/week gives 30 h, so expect to spill into week 12 or cut the items marked "optional").**

| Step | What | Hours |
|---|---|---|
| 4.0 | Install MLX on 3.12 (PyTorch in the package's own env); verify `src/rag/device.py` from Phase 3 | 1 |
| 4.1 | Package skeleton `llm_from_scratch/`; download datasets | 1 |
| 4.2 | BPE tokenizer from scratch + comparison with tiktoken and HF tokenizers | 4.5 |
| 4.3 | Tokenise datasets to binary files | 0.5 |
| 4.4 | Scaled dot-product attention with causal mask + tests | 2.5 |
| 4.5 | Multi-head attention, MLP, block, GPT + tests | 3 |
| 4.6 | Sanity checks: initial loss, overfit one batch | 1 |
| 4.7 | Read and understand the training loop (AI scaffolding) | 1.5 |
| 4.8 | Train: Shakespeare smoke run, then the main TinyStories run on MPS | 2 active (+ ~1-2 h background) |
| 4.9 | Sampling: temperature, top-k, top-p | 1.5 |
| 4.10 | Break-it experiments | 2.5 (mostly background) |
| 4.11 | Same script on Kaggle GPU; speed comparison | 2 |
| 4.12 | KV cache + benchmark | 2.5 |
| 4.13 | Port attention to MLX | 2 |
| 4.14 | InfoNCE loss with in-batch negatives | 2 |
| 4.15 | Read Qwen; write RMSNorm, RoPE, GQA, SwiGLU; mapping table | 4 |
| 4.16 | Quantisation: block-wise quantiser, Q4_K_M explained | 2 |
| 4.17 | Report, quiz, interview prep | 2 |

**Prerequisites.**
- Phase 0: repo, `uv`, Python 3.12 pinned, ruff, pytest, pre-commit, CI on Ubuntu.
- Phases 1-3 are done. Nothing from them is imported here, but you will reuse the habits: tests first, one change at a time, everything logged.
- `~/.cache/openwhispr/models/Qwen_Qwen3.5-4B-Q4_K_M.gguf` must stay untouched. You only read its architecture (from a config file), never load two big models at once.
- A Kaggle account with phone verification (needed to enable GPU and Internet in notebooks; check: kaggle.com settings).

**What you'll be able to explain afterwards.**
- How byte-level BPE is trained and applied, why bytes make it never fail on unknown text, and what a "merge rank" is.
- Why attention divides by sqrt(d_k), how the causal mask works, and why masked positions get -inf before softmax.
- Why a transformer block has a residual path and layer norm, and what breaks when you remove each.
- Where the parameters and the FLOPs of a GPT are (the 12 * L * d^2 rule and the 6 * N FLOPs-per-token rule).
- How temperature, top-k and top-p change the next-token distribution.
- What a KV cache stores, why it speeds up generation, and how its memory grows (bytes per token per layer).
- How InfoNCE with in-batch negatives works, and what the temperature does (this is the loss you will use in Phase 5).
- How Qwen differs from your GPT: RMSNorm, RoPE, grouped-query attention, SwiGLU, and what each buys.
- What Q4_K_M does to a weight matrix: block-wise scales and mins, super-blocks, about 4.5 bits per weight, and why it costs little quality.
- How PyTorch (eager, MPS/CUDA), and MLX (lazy, unified memory) differ in practice.

**What runs overnight / in the background.**
- Main TinyStories run (4.8): about 0.5-2 h on the Air depending on throttling. Run it under `caffeinate -i`, on power, lid open. Resumable via checkpoints.
- Break-it runs (4.10): a queue of short runs, about 6-10 min each.
- Kaggle run (4.11): runs in the cloud while you do 4.12.
- Tokenising 200 MB of text (4.3): a few minutes, run with `taskpolicy -b`.

**Phase 4 and the three rules.**
- Rule 1 (measure): every experiment here is logged with a name, config, seed, val loss and tokens/sec. Phase 4 experiments measure validation loss and speed, not RAG quality, so they do not use the Phase 2 harness (`rag eval ...`). They follow the same discipline (fixed seed, one change at a time, a decision rule). If you ever use anything from this phase inside the RAG system (Phase 5), that will go through the harness.
- Rule 2 (build first, then library): you write attention before reading Qwen's or Hugging Face's, and BPE before using `tokenizers`/`tiktoken`. Libraries are used here only to check your work.
- Rule 3 (write it down): `reports/phase4.md`.

--------------------------------------------------------------------------------

## Concepts primer

Read this whole section once before step 4.0. The tutor should return to the relevant part at each step.

### 1. Tokens, bytes and BPE

A model sees integers, not text. A tokenizer maps text to a list of integer token ids and back. Three designs:
- Characters: tiny vocabulary, very long sequences.
- Words: huge vocabulary, and any new word is "unknown".
- Subwords (BPE): a middle path. Frequent strings become one token, rare strings are spelled with smaller pieces.

**Byte-level BPE (what GPT-2, tiktoken, Llama 3 and Qwen use).** Start from the 256 possible byte values as the base vocabulary. Any text is a sequence of bytes (UTF-8), so nothing is ever unknown. Then repeat: count every adjacent pair of tokens in the training corpus, merge the most frequent pair into a new token, and record the merge. Stop when the vocabulary reaches the target size.

Worked example (the classic one). Text: `aaabdaaabac`, base tokens are letters here.
1. Pair counts: `aa` appears 4 times (positions 0-1, 1-2, 5-6, 6-7), `ab` 2, others 1. Merge `aa` -> `Z`. Text: `Z a b d Z a b a c`.
2. Counts now: `Za` 2, `ab` 2, rest 1. Tie. Pick one by a fixed rule (yours: the pair created earliest / smallest ids; write your rule down, because tiktoken and HF may break ties differently). Merge `ab` -> `Y`. Text: `Z Y d Z Y a c`.
3. Merge `ZY` -> `X`. Text: `X d X a c`. Nine symbols became five.

**Encoding new text** applies the learned merges in the order they were learned (merge rank), not by current frequency. **Decoding** maps ids back to bytes and joins them; the bytes are then decoded as UTF-8.

**Pre-tokenisation.** Before BPE, text is split with a regex into chunks (roughly: words with their leading space, numbers, punctuation, whitespace), and merges never cross chunk boundaries. Without this, you would learn tokens like `dog.\n\nThe`. GPT-2's pattern (needs the third-party `regex` package, not `re`, because of `\p{L}`):

```text
's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
```

**Speed trick.** Count chunks once (`Counter` of chunk -> frequency) and run BPE over the unique chunks weighted by frequency. TinyStories has a few tens of thousands of unique chunks, so training on a few MB takes seconds per hundred merges, not hours.

**Special tokens.** `<|endoftext|>` separates documents. It gets one id, is never produced by merges, and the encoder must handle it before the regex step.

**Vocabulary size trade-off.** Larger vocab: fewer tokens per text (faster, longer effective context) but a bigger embedding matrix and rarer tokens that train poorly. For a 12M model on simple English, 4,096 is a good size: embeddings cost 4096 * 384 = 1.57M parameters (13% of the model). A 50k vocab (GPT-2) would make the embedding matrix 19M, bigger than the whole rest of the model.

### 2. Embeddings

A token id selects a row of a learned matrix `wte` of shape `[vocab, d_model]`. That row is the token's vector. The transformer has no sense of order, so a second table `wpe` of shape `[ctx, d_model]` gives each position a learned vector. The input to the first block is `wte[token] + wpe[position]`.

### 3. Attention (the central idea)

Each token produces three vectors from its current representation `x` (dimension d):
- a **query** `q = x Wq` ("what am I looking for"),
- a **key** `k = x Wk` ("what do I contain"),
- a **value** `v = x Wv` ("what I hand over if you attend to me").

The output for token i is a weighted average of all values, where the weight on token j is how well `q_i` matches `k_j`:

```text
Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) + mask ) V
```

Tiny worked example, d_k = 1 (ignore the scaling for now), looking at one row. A query q=2 is compared with two keys k=[1, 0], so the scores are q*k = [2, 0]. Softmax: e^2 / (e^2 + e^0) = 7.389 / 8.389 = 0.881, and 0.119. Output = 0.881 * v_1 + 0.119 * v_2. If the values are v_1 = 10 and v_2 = 0, the output is 8.81. The weights in a row sum to 1.

**Why divide by sqrt(d_k).** If q and k have independent entries with mean 0 and variance 1, then q . k has variance d_k. For d_k = 64 the scores have standard deviation 8. Large scores push softmax into a near one-hot state where gradients vanish. Dividing by sqrt(d_k) = 8 restores standard deviation 1. You will test this numerically.

**Causal mask.** A language model predicts token t+1 from tokens 0..t. If token t could attend to token t+5, it would simply copy the answer. So positions j > i get score -inf before softmax, which makes their weight exactly 0. The mask is a lower-triangular matrix:

```text
        j=0   j=1   j=2   j=3
i=0   [  ok   -inf  -inf  -inf ]
i=1   [  ok    ok   -inf  -inf ]
i=2   [  ok    ok    ok   -inf ]
i=3   [  ok    ok    ok    ok  ]
```

**Multi-head attention.** Run h attention operations in parallel, each on a slice of dimension d_head = d / h, then concatenate and mix with an output projection `Wo`. Different heads can learn different relationships (previous token, matching brackets, subject-verb).

**Shape-annotated pseudocode** (B = batch, T = sequence length, d = d_model, H = heads, Dh = d / H):

```text
x:        [B, T, d]
qkv = x @ W_qkv                      -> [B, T, 3d]
q, k, v = split(qkv, 3, dim=-1)      -> each [B, T, d]
q = q.view(B, T, H, Dh).transpose(1, 2)   -> [B, H, T, Dh]    (same for k, v)
scores = q @ k.transpose(-2, -1)     -> [B, H, T, T]
scores = scores / sqrt(Dh)
scores = masked_fill(scores, ~causal[:T, :T], -inf)
w = softmax(scores, dim=-1)          -> [B, H, T, T]   rows sum to 1
out = w @ v                          -> [B, H, T, Dh]
out = out.transpose(1, 2).reshape(B, T, d)    -> [B, T, d]   (heads concatenated)
y = out @ W_o                        -> [B, T, d]
```

### 4. The transformer block (pre-LN GPT-2 style)

```text
x = x + Attention( LayerNorm(x) )
x = x + MLP( LayerNorm(x) )
```
- **Residual connection** (`x + ...`): each sublayer adds a correction to a running "residual stream". Gradients flow straight through the `+`, which makes deep networks trainable.
- **LayerNorm**: per token, subtract the mean and divide by the standard deviation across the d features, then apply a learned scale and shift. Keeps activations in a stable range. "Pre-LN" (norm before the sublayer) trains more stably than the original paper's post-LN.
- **MLP**: `Linear(d, 4d) -> GELU -> Linear(4d, d)`. Applied to each token independently. It holds about two thirds of the block's parameters.
- **Final**: after the last block, a LayerNorm, then a linear map to vocabulary logits `[B, T, vocab]`. This map shares (ties) its weights with `wte`, which saves parameters and usually helps small models.

### 5. Counting parameters and compute

Per block with d_model = d and no biases on linear layers: attention `4d^2` (Wq, Wk, Wv, Wo) + MLP `8d^2` (d*4d + 4d*d) = `12d^2`, plus LayerNorm scale/shift `2 * 2d`. Whole model: `L * (12d^2 + 4d) + vocab*d + ctx*d + 2d`.

Training FLOPs per token is about `6 * N` (2N forward, 4N backward) plus a small attention term. This lets you estimate run time before starting: `time = 6 * N * tokens / (FLOPs per second you actually achieve)`.

### 6. Training a language model

- **Objective:** next-token cross-entropy. Input `x = tokens[0:T]`, target `y = tokens[1:T+1]`. Loss is the average negative log-probability of the correct next token. A model that guesses uniformly over a 4,096 vocabulary scores `ln(4096) = 8.318` nats. That is your expected loss at step 0, and your first sanity check.
- **AdamW** with weight decay applied only to matrices (not biases, norms or embeddings' scale), **warmup** then **cosine decay** of the learning rate, **gradient clipping** at 1.0.
- **Validation loss** on held-out text is the number to track. Perplexity = `exp(loss)`.
- **Overfit one batch first.** If the model cannot drive the loss on a single fixed batch to near zero, there is a bug. This single test catches most mistakes.

### 7. Sampling

The model outputs logits over the vocabulary. To generate, you turn them into a distribution and draw a token.
- **Temperature T:** `softmax(logits / T)`. T < 1 sharpens (safer, repetitive), T > 1 flattens (more varied, more errors), T -> 0 approaches greedy (argmax).
- **Top-k:** keep only the k most likely tokens, renormalise.
- **Top-p (nucleus):** keep the smallest set of tokens whose cumulative probability is >= p, renormalise. Adapts the number of candidates to how confident the model is.

Tiny example: probabilities [0.5, 0.3, 0.1, 0.05, 0.05], p = 0.8. Cumulative: 0.5, 0.8, 0.9, ... The smallest set reaching 0.8 is the first two tokens. Renormalise to [0.625, 0.375]. Note that exactly reaching 0.8 counts, and you must always keep at least one token.

### 8. KV cache

Generating token t+1 needs attention of the new query over keys and values of all previous tokens. Without a cache you re-run the whole sequence each step: cost per step grows with t, so total generation is O(T^2) block evaluations. But keys and values of old tokens never change (causal mask), so store them. Each step then processes one token: compute its q, k, v, append k and v to the cache, attend over the cache.

Cache memory per token = `2 (K and V) * n_layers * n_kv_heads * head_dim * bytes_per_element`. For your GPT in fp32: 2 * 6 * 6 * 64 * 4 = 18,432 bytes per token, so a 256-token context is 4.7 MB. For a real model this dominates memory at long context, which is why grouped-query attention reduces `n_kv_heads`.

### 9. Contrastive loss with in-batch negatives (InfoNCE)

Embedding models (Phase 5) learn that a question and its relevant passage should be close, and unrelated ones far. Take a batch of B pairs `(q_i, p_i)`. Embed all, L2-normalise, and compute the `B x B` similarity matrix `S[i][j] = cos(q_i, p_j)`. The diagonal entries are the positives; every off-diagonal entry in a row is a free negative (another pair's passage). Divide by a temperature tau and apply cross-entropy with label `i` for row `i`:

```text
loss_i = -log( exp(S[i][i]/tau) / sum_j exp(S[i][j]/tau) )
```

Worked example, B = 3, tau = 1, row 0 of S = [0.8, 0.2, 0.1]: sum = e^0.8 + e^0.2 + e^0.1 = 2.2255 + 1.2214 + 1.1052 = 4.5521; `loss_0 = ln(4.5521) - 0.8 = 1.5156 - 0.8 = 0.7156`. A model that cannot tell passages apart gives equal scores and loss `ln(B) = ln 3 = 1.0986`. Small tau (0.02-0.1 in practice) makes the loss focus on the hardest negatives. Larger batches give more negatives; this is why memory matters for embedder training.

### 10. Modern LLM changes (what Qwen does differently)

- **RMSNorm:** normalise by the root-mean-square only (no mean subtraction, no bias): `x / sqrt(mean(x^2) + eps) * g`. Cheaper, works as well.
- **RoPE (rotary position embedding):** instead of adding a position vector to the input, rotate each pair of dimensions of q and k by an angle proportional to the position. The dot product `q_m . k_n` then depends only on the relative offset `m - n`. Works for longer contexts than learned absolute positions.
- **Grouped-query attention (GQA):** many query heads share fewer key/value heads (e.g. 16 query heads, 8 KV heads). Cuts KV cache size by the group factor with a small quality cost. Multi-query attention (MQA) is the extreme: 1 KV head.
- **SwiGLU MLP:** `down( silu(gate(x)) * up(x) )`: three matrices instead of two, with hidden size about 8/3 d to keep parameters equal to a 4d GELU MLP.
- No biases in most linear layers; untied or tied embeddings depending on model size.
- Qwen3.5 may also contain layers that are not standard softmax attention (a hybrid with linear-attention layers). check: open the model's `config.json` on the Hugging Face hub and look at the layer-type fields. If it is hybrid, map the standard layers to your version and describe the other layer type in your report without implementing it.

### 11. Quantisation (what Q4_K_M means)

Weights are stored as floats (16 bits). Quantisation stores each weight as a small integer plus a shared scale, and multiplies back at run time. Doing it per **block** (e.g. 32 weights share one scale) means one outlier only ruins its own block.

Numeric example, block of 8 weights, symmetric 4-bit (integer range -8..7, use scale = absmax / 7):

```text
w     = [ 0.12, -0.50,  0.33,  0.05, -0.08,  0.91, -0.27,  0.40 ]
absmax = 0.91  ->  s = 0.91 / 7 = 0.13
q = round(w / s) = [ 1, -4, 3, 0, -1, 7, -2, 3 ]          (4 bits each)
w' = q * s       = [ 0.13, -0.52, 0.39, 0.00, -0.13, 0.91, -0.26, 0.39 ]
error |w - w'|   = [ 0.01,  0.02, 0.06, 0.05,  0.05, 0.00,  0.01, 0.01 ]
```
The maximum error is at most s/2 = 0.065. Now suppose one weight in the block were 5.0: then s = 0.714, and every weight below 0.357 in magnitude rounds to 0. That is why blocks are small.

**Q4_K_M in llama.cpp (GGUF).** "K" = the k-quant family; "4" = 4-bit weights; "M" = medium mix.
- Weights are grouped into **super-blocks of 256**, each split into **8 sub-blocks of 32**.
- Each sub-block has its own scale and its own min (an asymmetric quantiser: `w ~ scale * q - min`), stored in 6 bits each.
- The super-block stores two fp16 numbers that scale the 6-bit scales and mins.
- Storage: 256 * 4 bits = 1024, plus 8 * 6 (scales) + 8 * 6 (mins) = 96, plus 2 * 16 = 32, total 1152 bits = 144 bytes per 256 weights = **4.5 bits per weight** (versus 16 for fp16: about 3.5x smaller).
- "M" means the file mixes types: most tensors are Q4_K, but some sensitive ones (reportedly half of the attention `v` and FFN `down` tensors) use Q6_K (6.5625 bits per weight). check: llama.cpp `quantize` source / `llama-quantize --help` and the k-quants pull request for the exact rule in your version.
- Inference dequantises on the fly; the matrix multiply is memory-bandwidth bound, so fewer bytes per weight means faster tokens/sec, not only smaller files.

--------------------------------------------------------------------------------

## Fixed decisions for this phase (use these exactly)

**Package.** `llm_from_scratch/` at the repo root is its own uv project (own `pyproject.toml`, own `.venv`, own lock file). It must not import `rag`, and `rag` must not import it. The RAG project's CI, dependencies and lock file stay free of PyTorch for now. (Phase 5 adds a training dependency group to the RAG project when it needs torch.)

**Model (the "main" config, ~12.3M parameters).**

| Setting | Value |
|---|---|
| vocabulary size | 4096 (4095 BPE tokens + `<|endoftext|>`; ids 0-255 are bytes) |
| context length `ctx` | 256 |
| `d_model` | 384 |
| layers `L` | 6 |
| heads `H` | 6 (head dim 64) |
| MLP hidden | 1536 (4 x d), GELU |
| linear layers | no bias; LayerNorm has weight and bias |
| dropout | 0.0 (single pass over a large dataset); 0.1 on Shakespeare |
| tied input/output embedding | yes |
| positional embedding | learned absolute (`wpe`, 256 x 384) |
| parameter count | **12,297,984** (your unit test asserts this exact number) |

Parameter arithmetic: per block `4d^2 + 8d^2 + 4d` = 589,824 + 1,179,648 + 1,536 = 1,771,008; times 6 = 10,626,048; plus `wte` 1,572,864; plus `wpe` 98,304; plus final LayerNorm 768. Total 12,297,984.

Stretch size (~21M): `d_model=512, L=6, H=8`: about 1.7x slower. Only try it after everything else is done.

**Training (main run).**

| Setting | Value |
|---|---|
| data | first ~200 MB of TinyStories V2 train text, validation = the dataset's valid file (first 5 MB) |
| batch | 32 sequences x 256 tokens = 8,192 tokens/step |
| steps | 5,000 (= 41M tokens, about 1 pass over ~170 MB of text) |
| optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1 on 2-D weights only |
| LR | peak 1e-3, linear warmup 200 steps, cosine to 1e-4 |
| grad clip | 1.0 |
| dtype | fp32 on MPS (try bf16 autocast later, see pitfalls); fp16 autocast + GradScaler on Kaggle T4 |
| eval | every 250 steps, 50 batches of validation |
| checkpoint | every 500 steps (model, optimizer, step, RNG state, data position) |
| seed | 1337 |

**Compute and memory estimates (estimates, not measurements; you replace them with measured numbers in 4.8).**
- FLOPs per token: `6 * 12.3M = 7.4e7` plus attention (`12 * L * d * T = 12*6*384*256 = 7.1e6`), about 8.1e7. For 41M tokens: about 3.3e15 FLOPs.
- If the Air's GPU sustains 1.5-3 TFLOPS in fp32 on these small matrices (an optimistic guess; check by measuring), the run takes about 20-40 minutes. Small kernels and Python overhead often give a third of peak, so plan for **30-90 minutes**, and add 1.3-2x if the fanless chassis throttles. Measure 50 steps first and project.
- Memory: parameters 49 MB + gradients 49 MB + AdamW state 98 MB = about 0.2 GB. Activations at batch 32 x 256 are the bulk: roughly 2-4 GB in fp32 (attention matrices `32*6*256*256*4 B = 50 MB` each, several per layer; logits `8192 * 4096 * 4 B = 134 MB` with a few copies). Read the real figure with `torch.mps.current_allocated_memory()` and `driver_allocated_memory()`. If it exceeds about 6 GB, halve the batch to 16 and double gradient accumulation. Close other apps; Ollama must be idle (`ollama stop <model>`).
- Throttling: log tokens/sec every 50 steps. A falling curve during a long run is thermal throttling. This is data for your report, not a bug.

**Datasets.**
- **Tiny Shakespeare** (~1.1 MB, one text file, ~1M characters): smoke tests and break-it experiments. Source: `https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt`. The text is public domain. check: the repository's licence file if you redistribute the file (you do not need to commit it; download it).
- **TinyStories** (Eldan and Li, 2023): short synthetic stories written with simple vocabulary, designed so that models of a few million parameters can produce coherent text. Hugging Face dataset `roneneldan/TinyStories`; the V2 files are about 2 GB for train and about 20 MB for valid (check: the dataset page "Files" tab for exact filenames and sizes). Licence: check the dataset card (it is listed as CDLA-Sharing-1.0 as far as I know; verify, and note that the stories were generated by OpenAI models, so check the card for any terms you want to cite). Do not commit the data; `.gitignore` it.
- You do not need the whole 2 GB. Download the first 200 MB with an HTTP range request and cut at the last complete story (see 4.1).

--------------------------------------------------------------------------------

## Steps

Conventions: all commands run from the repo root unless a step says otherwise. For the `llm_from_scratch` package, `cd llm_from_scratch` first; commands there use its own environment (`uv run ...`).

### Step 4.0: Install MLX on Python 3.12, and verify `src/rag/device.py` (from Phase 3)

**Goal:** MLX and PyTorch both import and compute on the GPU under Python 3.12 (PyTorch inside `llm_from_scratch/`'s own environment, MLX new), and you have verified that the RAG repo's `get_device()` from Phase 3 picks `cuda`, then `mps`, then `cpu`.

**Why:** PyTorch and `src/rag/device.py` already arrived in Phase 3 (for the in-process reranker); MLX is the new install here, and the design doc lists its Python 3.12 support as something to check when it is installed. The device helper is the one place that decides where training code runs, so the same script runs on your Mac and on Kaggle.

**Mode:** installation = AI MAY WRITE (commands below). Verifying `device.py` and its test = **YOU WRITE** (read it line by line and explain it back; fix it if it is wrong).

**Files:**
- `llm_from_scratch/pyproject.toml` (created in 4.1; for now do a throwaway check in a temp folder)
- `src/rag/device.py` and `tests/test_device.py` (already exist from Phase 3; verify only)
- `docs/setup-mac.md` (append an "MLX" section with what you found, and the versions of both frameworks)

**Instructions:**
1. Throwaway check (does not touch the RAG lock file):
   ```bash
   mkdir -p /tmp/p4-check && cd /tmp/p4-check
   uv init --python 3.12 --bare && uv add torch mlx
   uv run python - <<'EOF'
   import sys, torch, mlx.core as mx
   print(sys.version)
   print("torch", torch.__version__, "mps built:", torch.backends.mps.is_built(), "mps available:", torch.backends.mps.is_available())
   x = torch.randn(1024, 1024, device="mps"); print((x @ x).sum().item())
   a = mx.random.normal((1024, 1024)); print(mx.sum(a @ a).item(), mx.default_device())
   EOF
   ```
   Expected: Python 3.12.x; `mps available: True`; two finite numbers; MLX default device `Device(gpu, 0)`. If `uv add` fails for either package on 3.12, record the exact error and try `uv add "torch" --python 3.12 -v`; do not fall back to the system 3.15. Record the installed versions (`uv pip list | grep -i -E "torch|mlx"`) in `docs/setup-mac.md`. (check: PyTorch and MLX release pages for the supported Python and macOS versions; MLX needs a recent macOS, check its README.)
2. **Verify** `src/rag/device.py`, which **already exists from Phase 3** (do not rewrite it). Read it and confirm the contract:
   ```python
   def get_device(prefer: str | None = None) -> str:
       """Return 'cuda', 'mps' or 'cpu'. `prefer` forces a choice if it is available; raises ValueError if not."""
   ```
   It imports torch lazily inside the function and returns `"cpu"` if torch is missing (CI installs no torch). Order: cuda, then mps, then cpu. If `prefer` is given and unavailable, it raises `ValueError` (never silently fall back when the caller asked for something specific). If anything differs, fix it now and tell the tutor.
3. Verify `tests/test_device.py` (also from Phase 3) runs in CI without torch, using `monkeypatch.setitem(sys.modules, "torch", fake)` with a `types.SimpleNamespace`. Cases that must be covered: torch missing returns `cpu`; cuda available returns `cuda` even if mps is also available; only mps returns `mps`; neither returns `cpu`; `prefer="cuda"` with no cuda raises; `prefer="cpu"` always works. Add any missing case.
4. Copy it into `llm_from_scratch/` (step 4.1); the package gets its own copy. This duplication is deliberate: "shares nothing with the RAG code".

**Hints for the tutor:** explain what MPS is (Metal Performance Shaders backend of PyTorch) and that MLX is a different framework with its own arrays. Ask: "Why do we import torch inside the function instead of at the top of the file?" (Answer: so importing `rag` never requires torch; CI stays light.) Explain why a silent fallback when a caller asks for `cuda` is dangerous (a Kaggle run that silently trains on CPU for 12 hours).

**Acceptance check:**
```bash
uv run pytest tests/test_device.py -q          # passes on the Mac and on Ubuntu CI (no torch)
uv run ruff check src/rag/device.py tests/test_device.py
cd /tmp/p4-check && uv run python -c "import torch, mlx.core as mx; print('ok')"
```
Expected: tests pass; `ok`; versions recorded in `docs/setup-mac.md`. Overall RAG coverage stays at or above 80%.

**Common pitfalls:**
- Running the check with the system Python 3.15 (no wheels): always `uv run` inside a project pinned to 3.12.
- Importing torch at module top in `device.py`: breaks CI (check that the Phase 3 file does not).
- `torch.backends.mps.is_available()` is False in some sandboxes/containers; run the check in a normal Terminal tab.
- Adding torch to the RAG project's default dependencies: do not. It is an optional dependency group since Phase 3, and CI installs without it.

---

### Step 4.1: Package skeleton and data

**Goal:** `llm_from_scratch/` exists as an independent uv project with tests, linting, and the two datasets downloaded.

**Why:** isolation keeps the RAG project clean and forces the from-scratch code to depend on nothing but PyTorch and NumPy.

**Mode:** AI MAY WRITE (scaffolding, download script, Makefile targets, `device.py` copy).

**Files:**
```text
llm_from_scratch/
├── pyproject.toml            own project, requires-python ">=3.12,<3.13"
├── README.md                 short: how to run each script
├── Makefile                  test, lint, data, train-smoke, train-main
├── src/llm_from_scratch/
│   ├── __init__.py
│   ├── device.py             copy of get_device() + sync(device) + mem(device)
│   ├── bpe.py                (4.2, YOU WRITE)
│   ├── attention.py          (4.4, YOU WRITE)
│   ├── model.py              (4.5, YOU WRITE)
│   ├── data.py               (4.3, AI) memmap batch loader
│   ├── train.py              (4.7, AI) training loop + CLI
│   ├── sample.py             (4.9, YOU WRITE)
│   ├── kvcache.py            (4.12, YOU WRITE)
│   ├── contrastive.py        (4.14, YOU WRITE)
│   ├── modern.py             (4.15, YOU WRITE) RMSNorm, RoPE, GQA, SwiGLU
│   ├── quant.py              (4.16, YOU WRITE)
│   └── mlx_attention.py      (4.13, YOU WRITE)
├── scripts/  prepare_data.py  compare_tokenizers.py  bench_kv.py  quant_report.py
├── configs/  smoke.yaml  main.yaml  breakit_*.yaml  kaggle.yaml
├── kaggle/   train_kaggle.ipynb  (4.11)
├── tests/    test_bpe.py test_attention.py test_model.py test_sample.py test_kvcache.py
│             test_contrastive.py test_modern.py test_quant.py test_mlx.py
├── data/     (git-ignored) raw text, tokenizer.json, *.bin
└── runs/     (git-ignored) checkpoints, metrics.jsonl, mlflow.db
```
Dependencies: runtime `torch`, `numpy`, `regex`, `pyyaml`, `tqdm`; dev `pytest`, `ruff`; optional group `compare` = `tiktoken`, `tokenizers`, `transformers`, `matplotlib`, `mlflow-skinny`; optional group `mlx` = `mlx` (Mac only; tests use `pytest.importorskip("mlx.core")` so they skip on Linux).

**Instructions:**
1. `mkdir llm_from_scratch && cd llm_from_scratch && uv init --python 3.12 --lib`, then add dependencies as above. Commit `uv.lock`.
2. Download the data (run from `llm_from_scratch/`):
   ```bash
   mkdir -p data && cd data
   curl -L -o shakespeare.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
   # first 200 MB of TinyStories V2 train via an HTTP range request (check the filename on the dataset page)
   curl -L -r 0-209715199 -o tinystories_train_200mb.txt \
     https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
   curl -L -r 0-5242879 -o tinystories_valid_5mb.txt \
     https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
   ```
   Then a small script trims each file to its last complete `<|endoftext|>` so no story is cut mid-sentence. Verify: `wc -c data/*.txt`, and `head -c 600 data/tinystories_train_200mb.txt`.
3. `.gitignore` inside `llm_from_scratch/`: `data/`, `runs/`, `.venv/`, `*.bin`, `*.pt`.
4. Note the licence and size of each dataset in `llm_from_scratch/README.md` (from the dataset cards).
5. Optional CI (AI MAY WRITE): `.github/workflows/llm-from-scratch.yml` that runs only when `llm_from_scratch/**` changes, installs the CPU build of torch, runs `ruff` and `pytest -m "not slow"` on Ubuntu. check: the uv documentation page "PyTorch" for how to select the CPU index (`[tool.uv.sources]` with a custom index); the default Linux wheel pulls CUDA libraries (several GB).

**Hints for the tutor:** explain why separate packages (the RAG code can be deployed and tested without 2 GB of torch; the from-scratch code is not tangled in application concerns). Check understanding: "What does a range request do, and why is it safe to cut a text file at an arbitrary byte?" (Answer: it fetches only those bytes; the cut can split a story or a multi-byte character, so trim to the last separator.)

**Acceptance check:**
```bash
cd llm_from_scratch && uv run pytest -q && uv run ruff check . && ls -la data/ && grep -c "<|endoftext|>" data/tinystories_train_200mb.txt
```
Expected: tests pass (only the device smoke test exists so far); three text files present; the train file has on the order of 90,000-100,000 separators (about 200 MB / ~2,000 characters per story; if the count differs by more than 2x, inspect the file).

**Common pitfalls:**
- A Hugging Face redirect returning an HTML page: `head` the file; it must start with story text.
- Range requests sometimes ignored by a mirror, giving the whole 2 GB: use `curl -r ... -m 120` and check the size; or use `huggingface_hub.hf_hub_download` for the valid file and the range trick for train only.
- Committing data: check `git status` before committing.

---

### Step 4.2: BPE tokenizer from scratch

**Goal:** a byte-level BPE `Tokenizer` class with `train`, `encode`, `decode`, `save`, `load`, trained on TinyStories to vocab 4096, with round-trip tests, plus a comparison against tiktoken and Hugging Face `tokenizers`.

**Why:** every later phase reasons in tokens (context windows, chunk sizes, embedding limits, KV cache sizes). Writing BPE shows why models stumble on spelling, numbers and non-English text, and why the vocabulary size shapes the model.

**Mode:** **YOU WRITE** `bpe.py`, `tests/test_bpe.py`. AI MAY WRITE `scripts/compare_tokenizers.py` (plotting and table printing) after your tokenizer works.

**Files:** `llm_from_scratch/src/llm_from_scratch/bpe.py`, `tests/test_bpe.py`, `scripts/compare_tokenizers.py`, `data/tokenizer.json`.

**Instructions (interface):**
```python
class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None, special_tokens: dict[str, int] | None = None): ...
    @classmethod
    def train(cls, text: str, vocab_size: int, special_tokens: list[str]) -> "BPETokenizer": ...
    def encode(self, text: str, allowed_special: set[str] | str = "all") -> list[int]: ...
    def decode(self, ids: list[int]) -> str: ...
    def save(self, path: str) -> None: ...
    @classmethod
    def load(cls, path: str) -> "BPETokenizer": ...
    @property
    def vocab_size(self) -> int: ...
```
Design contract:
- Base vocabulary: ids 0-255 are the byte values. Merge number `m` creates id `256 + m`. Special tokens get the last ids (so `<|endoftext|>` = 4095 when `vocab_size=4096`). Number of merges = `vocab_size - 256 - len(special_tokens)` = 3,839.
- Pre-tokenise with the GPT-2 regex above using the `regex` package.
- `train`: split the text into chunks with the regex, count chunks (`Counter`), represent each unique chunk as a list of byte ids with its frequency. Loop `n_merges` times: count adjacent pairs weighted by chunk frequency, pick the max (tie rule: the pair with the smallest `(id_a, id_b)`; write this in your docstring), merge it in every chunk, record `(a, b)`. Incremental pair-count updates are an optional optimisation; the simple full recount over unique chunks is fast enough on a 5-10 MB training sample.
- Train the tokenizer on the first ~10 MB of the TinyStories train file (not on the valid file).
- `encode`: first split on special tokens (so `<|endoftext|>` in the text becomes its single id), then regex-split the rest, then for each chunk convert to bytes and apply merges in rank order: repeatedly find the pair in the current chunk with the lowest merge rank and merge it, until no pair is in the merge table. Cache `chunk -> ids` in a dict; this makes encoding 200 MB feasible.
- `decode`: ids to bytes (merged tokens expand recursively to bytes; precompute a `vocab: dict[int, bytes]`), join, `.decode("utf-8", errors="replace")`. Special token ids decode to their text.
- `save` / `load`: one JSON file with `merges` (list of pairs) and `special_tokens`. No pickle.

Tests to pass (`tests/test_bpe.py`):
1. Worked example: train on `"aaabdaaabac"` with a tiny pattern-free setup (or assert on your own small corpus) and check the first learned merge is the most frequent pair.
2. Round trip: `decode(encode(s)) == s` for: empty string, ASCII sentence, text with newlines and multiple spaces, emoji, accented letters, Chinese characters, a string containing `<|endoftext|>`, and 1,000 random strings built from random bytes decoded with `errors="ignore"`.
3. `encode("<|endoftext|>") == [special_id]`.
4. Determinism: training twice on the same text gives identical merges. `save` then `load` gives identical encodings.
5. Compression: on a held-out 100 KB of TinyStories valid, tokens per character is below 0.35 and the average token has more than 3 characters (record your numbers).
6. `vocab_size == 4096`; every id from 0 to 4095 decodes without error.
7. Merges are applied by rank: construct a case where applying by frequency would differ and assert the rank-based result.

**Comparison (after tests pass).** Install the `compare` group. In `scripts/compare_tokenizers.py` (AI may write the scaffolding; you decide what to measure):
- Train a Hugging Face tokenizer on the same 10 MB: `Tokenizer(models.BPE())`, `pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)`, `decoder = decoders.ByteLevel()`, `trainers.BpeTrainer(vocab_size=4096, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), special_tokens=["<|endoftext|>"])`. (check: the `tokenizers` docs, API details change between versions.)
- Load tiktoken's `gpt2` encoding: `tiktoken.get_encoding("gpt2")` (downloads its vocabulary file the first time; needs network once).
- On the held-out valid text and on one page of a paper from your Phase 1 corpus (copy a plain-text file into `llm_from_scratch/data/`; do not import RAG code), report: tokens per character, tokens per word, encode speed (chars/s), and for the two 4096-vocab tokenizers the fraction of merges they share (your merge as a byte string vs HF's merge as a byte string).
- Expect: your tokenizer and HF's give similar but not identical tokenisations (different tie-breaking and details); GPT-2's 50k vocab has far fewer tokens per word on paper text (technical vocabulary) than your 4096-vocab model trained on children's stories. That gap is the point: a tokenizer is tied to its training data.

**Hints for the tutor:** have the learner do the `aaabdaaabac` example on paper first. Typical misconceptions: "BPE merges whole words" (no: pairs, within regex chunks); "decode is the inverse of the regex split" (no, decode is bytes concatenation; spaces live inside tokens like ` the`); "ids are assigned by frequency" (no, by merge order). Check-your-understanding: "Why can a byte-level BPE tokenizer never produce an unknown token?" and "Why does encoding apply merges by rank, not by frequency of the pair in the new text?"

**Acceptance check:**
```bash
cd llm_from_scratch
uv run pytest tests/test_bpe.py -q
uv run python scripts/compare_tokenizers.py     # prints a table; save its output to notes/tokenizer-comparison.txt
```
Expected: all tests pass; `data/tokenizer.json` exists with 3,839 merges; the comparison table prints tokens/char for four tokenizers. Training on 10 MB takes well under 5 minutes; if it takes longer, you are probably re-counting at the character level rather than over unique chunks.

**Common pitfalls:**
- Using `re` instead of `regex`: `\p{L}` is a syntax error in `re`.
- Merging across chunk boundaries (running BPE on the whole text): gives tokens like `.\n\n` plus part of the next word and slow training.
- Applying merges in the order of the list when encoding but picking by "first occurrence in the text" instead of lowest rank: results differ from training.
- Forgetting overlapping pairs when counting/merging runs like `a a a`: left-to-right non-overlapping merge, consistently in training and encoding.
- Storing special tokens inside the merge table or letting merges swallow `<|endoftext|>`.
- `bytes.decode` crashing on a partial UTF-8 sequence when decoding an arbitrary id list: use `errors="replace"`.
- Training the tokenizer on the validation text (leakage; only the tokenizer, but record it as a rule anyway).

---

### Step 4.3: Tokenise the datasets to binary files

**Goal:** `data/*.bin` files of `uint16` token ids for Shakespeare, TinyStories train and TinyStories valid, plus a batch loader.

**Why:** training must not wait on Python tokenisation. `uint16` holds ids up to 65,535, enough for a 4,096 vocabulary, and a memory-mapped file costs no RAM.

**Mode:** AI MAY WRITE (`scripts/prepare_data.py`, `src/llm_from_scratch/data.py`), but you review the batch loader because the shift-by-one target construction is the thing to understand.

**Instructions:** `prepare_data.py` loads `data/tokenizer.json`, encodes each file (documents separated by `<|endoftext|>`), writes `np.uint16` arrays to `data/shakespeare.bin`, `data/tinystories_train.bin`, `data/tinystories_valid.bin`. Process in 5 MB text slices cut on separator boundaries and append to the file, printing tokens/second. Run it with `taskpolicy -b`. `data.py`:
```python
def get_batch(split_bin: np.memmap, batch_size: int, ctx: int, device: str, gen: torch.Generator) -> tuple[Tensor, Tensor]:
    """x: [B, ctx] int64 ids; y: [B, ctx] = x shifted left by one token (next-token targets)."""
```
Sample `B` random start offsets in `[0, len - ctx - 1)`; `x = data[i:i+ctx]`, `y = data[i+1:i+1+ctx]`; convert to `int64` before `torch.from_numpy`.

**Hints:** explain that every position in a sequence is a training example (T predictions per sequence). Question: "If a batch is `[B, T]`, how many next-token predictions does one step make?" (B*T = 8,192.)

**Acceptance check:**
```bash
cd llm_from_scratch
taskpolicy -b uv run python scripts/prepare_data.py
ls -la data/*.bin
uv run python -c "import numpy as np; a=np.memmap('data/tinystories_train.bin',dtype=np.uint16,mode='r'); print(len(a), a.max())"
```
Expected: train.bin about 40-60M tokens (about 4 characters per token on 200 MB; record yours), `a.max() <= 4095`, valid.bin about 1.2M tokens, Shakespeare about 300k tokens. Decoding the first 200 ids of train.bin with your tokenizer reads as a story. If 41M tokens (the main run) exceeds the file length, you will do more than one epoch; note it.

**Common pitfalls:**
- Writing `int64` by accident (8x bigger file): check dtype in `ls` size = 2 bytes x tokens.
- Re-opening the memmap on every batch: open once, pass the object.
- Using the same tokenizer file for Kaggle: upload `tokenizer.json` and the `.bin` files together.

---

### Step 4.4: Scaled dot-product attention with a causal mask

**Goal:** a function and module for single-head and multi-head causal self-attention, with unit tests proving the mask leaks nothing and weights sum to 1.

**Why:** this is the one operation that makes a transformer a transformer. Phase 5's rerankers and Phase 6's LoRA targets are attention matrices.

**Mode:** **YOU WRITE.**

**Files:** `src/llm_from_scratch/attention.py`, `tests/test_attention.py`.

**Instructions (interface):**
```python
def scaled_dot_product_attention(q, k, v, causal: bool = True, return_weights: bool = False):
    """q, k, v: [B, H, T, Dh]. Returns out [B, H, T, Dh] (and weights [B, H, T, T] if requested)."""

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, ctx: int, dropout: float = 0.0, bias: bool = False): ...
    def forward(self, x):   # x: [B, T, d_model] -> [B, T, d_model]
```
Use the shape-annotated pseudocode in the primer. Requirements: one fused `qkv` linear (`d -> 3d`) and an output projection; scores scaled by `1/sqrt(Dh)`; a mask built once with `torch.tril(torch.ones(ctx, ctx, dtype=torch.bool))` and registered with `register_buffer("mask", ..., persistent=False)`; `masked_fill` with `-inf` before softmax; softmax in the last dimension; optional dropout on weights. Do not call `F.scaled_dot_product_attention` in your version; use it only as a reference in the tests.

Tests to pass (`tests/test_attention.py`), all on CPU with fixed seeds:
1. **Weights rows sum to 1:** `weights.sum(-1)` is `ones` (atol 1e-6) for random input.
2. **Causality, structurally:** `weights` above the diagonal are exactly 0 (use `torch.triu(weights, diagonal=1).abs().max() == 0`).
3. **Causality, behaviourally (no leak):** make input `x` of shape `[1, 8, d]`; compute output; then change tokens at positions 5-7 to different random values and recompute. Outputs at positions 0-4 must be bit-identical (or within 1e-6); outputs at 5-7 differ. This is the strongest test; it also catches a mask applied after softmax.
4. **Matches the reference:** your output equals `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)` within 1e-5.
5. **Scaling matters:** with `q, k ~ N(0, 1)` and `Dh = 64`, the std of unscaled scores is about 8 and of scaled scores about 1 (assert within 15%); the max softmax weight with unscaled scores is much larger on average than with scaled.
6. **Shape and permutation behaviour:** output shape equals input shape; for `T=1` the weight is `[[1.0]]`.
7. **Head-split correctness:** feed a batch where you know the answer, e.g. set `Wq, Wk` so that attention is uniform over visible tokens; the output at position i equals the mean of values 0..i.
8. **First row:** token 0 can only attend to itself, so `weights[..., 0, :]` is `[1, 0, 0, ...]`.

**Hints for the tutor:** have the learner draw the `[T, T]` weight matrix for a 4-token sequence and mark which cells are -inf. Common misconceptions: "the mask sets weights to 0 after softmax" (then rows do not sum to 1; -inf before softmax makes the remaining weights renormalise); "attention weights are parameters" (no, they are computed from the input; the parameters are Wq, Wk, Wv, Wo). Check: "What would happen at sampling time if training had no mask?" (the model learned to read the answer from the future; at inference no future exists; it fails.)

**Acceptance check:**
```bash
cd llm_from_scratch && uv run pytest tests/test_attention.py -q
```
Expected: all pass. Also print one attention weight matrix for a 6-token input and paste it into your notes; it must be lower-triangular with rows summing to 1.

**Common pitfalls:**
- Using `float("-inf")` on a row that is entirely masked gives NaN (not possible with a causal mask where the diagonal is visible, but possible if you add padding masks later).
- `mask[:T, :T]` slicing forgotten when `T < ctx`.
- Using `view` after `transpose` without `.contiguous()`, or mixing up the head dimension order: write down the shape after every line.
- Putting the scale on `v` or the output rather than on the scores.
- `masked_fill` with a mask of the wrong polarity (masking the lower triangle). Test 3 catches it.
- Computing softmax in fp16 with -inf: fine in fp32; keep scores in fp32 if you try autocast.

---

### Step 4.5: Multi-head attention, MLP, block, and the full GPT

**Goal:** `GPT` model with `forward(idx, targets=None) -> (logits, loss)` and exactly 12,297,984 parameters in the main config.

**Why:** wiring the pieces teaches residual streams, normalisation placement and weight tying. Parameter counting is the first interview skill.

**Mode:** **YOU WRITE.**

**Files:** `src/llm_from_scratch/model.py`, `tests/test_model.py`.

**Instructions (interface):**
```python
@dataclass
class GPTConfig:
    vocab_size: int = 4096; ctx: int = 256; d_model: int = 384
    n_layer: int = 6; n_head: int = 6; dropout: float = 0.0; bias: bool = False

class MLP(nn.Module): ...            # Linear(d, 4d) -> GELU -> Linear(4d, d)
class Block(nn.Module): ...          # x = x + attn(ln1(x)); x = x + mlp(ln2(x))
class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig): ...
    def forward(self, idx, targets=None):
        """idx: [B, T] int64. Returns logits [B, T, vocab] and loss (cross entropy over B*T) or None."""
    def num_params(self) -> int: ...
```
Details:
- Embeddings: `wte = nn.Embedding(vocab, d)`, `wpe = nn.Embedding(ctx, d)`; `x = wte(idx) + wpe(arange(T))`.
- Final `LayerNorm`, then `lm_head = nn.Linear(d, vocab, bias=False)` with `lm_head.weight = wte.weight` (tying).
- Initialisation (GPT-2): normal(0, 0.02) for all Linear and Embedding weights; the output projections of attention and MLP (`Wo` and the MLP's second linear) use `0.02 / sqrt(2 * n_layer)` so the residual stream's variance does not grow with depth. LayerNorm weight 1, bias 0.
- `num_params()` counts each parameter once (tied weights counted once).
- Optional config flags you will need for the break-it experiments (add them now, default to the correct behaviour): `use_mask: bool = True`, `use_residual: bool = True`, `use_ln: bool = True`, `scale_scores: bool = True`, `use_pos_emb: bool = True`. Keep the default path clean; each flag is one `if`.

Tests (`tests/test_model.py`):
1. `GPT(GPTConfig()).num_params() == 12_297_984`.
2. Output shapes: logits `[B, T, 4096]`; loss is a scalar.
3. Initial loss: on random targets, loss is within 0.15 of `ln(4096) = 8.318` (the logits are near zero with std 0.02 init). This catches a bad initialisation or a missing tie.
4. Whole-model causality: change token at position `t`; logits at positions `< t` are unchanged.
5. `T > ctx` raises a clear error.
6. Tied weights: `model.lm_head.weight is model.wte.weight`.
7. Gradient flows to every parameter after one backward pass (no `None` or all-zero grads except where expected).
8. Parameter breakdown: attention params per layer `4 * d^2`, MLP `8 * d^2`; print a table by module (`name, numel, percent`) and paste it in your notes. MLP should be about two thirds of block parameters; embeddings 13% of the model.

**Hints for the tutor:** have the learner explain "residual stream" in their own words and say what `Wo` does. Misconception: "LayerNorm normalises across the batch" (no, across features of one token). Question: "Why initialise the residual projections smaller?" and "Where would you cut parameters if you needed 6M instead of 12M?" (layers vs width: width costs d^2).

**Acceptance check:**
```bash
cd llm_from_scratch && uv run pytest tests/test_model.py -q
uv run python -c "from llm_from_scratch.model import *; print(GPT(GPTConfig()).num_params())"
```
Expected: `12297984`.

**Common pitfalls:**
- Applying LayerNorm after the residual add (post-LN) by mistake: it still trains, but this guide's numbers assume pre-LN.
- Double-counting tied weights in `num_params` (gives 13,870,848) or not tying (same).
- Positions: `torch.arange(T, device=idx.device)`, not CPU.
- Computing loss with logits of shape `[B, T, V]` directly: flatten to `[B*T, V]` and `[B*T]`.
- Embedding `wpe` too short: `ctx=256` means positions 0-255 only.

---

### Step 4.6: Sanity checks before any real training

**Goal:** prove the model can learn at all, in under a minute.

**Why:** a bug found after a 1-hour run costs an hour; found now it costs a minute.

**Mode:** **YOU WRITE** (a 20-line script `scripts/sanity.py`).

**Instructions:**
1. Print the loss at step 0 on a real batch from `shakespeare.bin`: expect about 8.3.
2. **Overfit one batch:** take a single batch of 8 x 64 tokens, train 200 steps with AdamW (lr 3e-3, no weight decay). The loss must fall below 0.1. Do it on CPU and on MPS (`get_device()`); both should work.
3. Check the CPU and MPS first-step losses agree within 1e-3 for the same weights and input (copy `state_dict`).
4. Check dtype/devices: parameters on `mps:0`, no silent CPU copies (look at tokens/s).

**Hints for the tutor:** if overfitting fails, bisect: remove dropout, remove LR schedule, check the target shift, check the mask polarity. Question: "Why is a loss of exactly ln(V) the expected starting point?"

**Acceptance check:** `uv run python scripts/sanity.py` prints three PASS lines (initial loss in range; overfit below 0.1 within 200 steps; CPU/MPS agree).

**Common pitfalls:** forgetting `optimizer.zero_grad()`; `y` not shifted (the model then learns to copy the input and the loss goes to 0 immediately, which looks like success: the target-shift test is `assert (y[:, :-1] == x[:, 1:]).all()`); learning rate too high for the overfit test.

---

### Step 4.7: The training loop (read, run, and explain it)

**Goal:** a resumable `train.py` driven by a YAML config, logging to a JSONL file and MLflow.

**Why:** training-loop plumbing is not where the learning is. The things to understand are what each piece does and why.

**Mode:** **AI MAY WRITE** `src/llm_from_scratch/train.py`, `configs/*.yaml`, logging, checkpointing, Kaggle compatibility. You then read it line by line and explain it back to the tutor. **YOU WRITE** the learning-rate schedule function `get_lr(step, warmup, max_steps, lr_max, lr_min)` and its test (cosine with linear warmup), because schedules are a common source of silent bugs.

**What the generated script must do:**
- CLI: `uv run python -m llm_from_scratch.train --config configs/main.yaml [--device auto] [--resume] [--run-name NAME]` (any config field overridable as `--set key=value`).
- `device auto` calls `get_device()`; prints device, torch version, parameter count, tokens per step, and the memory estimate.
- Seeds: `torch.manual_seed`, `numpy`, and a `torch.Generator` for batch sampling.
- Optimizer: AdamW with two parameter groups: 2-D weights (with decay 0.1), and 1-D parameters (LayerNorm, biases) with no decay. Tied embedding is a 2-D weight with decay.
- Schedule from your `get_lr`; gradient clipping at 1.0; optional gradient accumulation (`grad_accum` steps) so the effective batch stays 32 even if the micro-batch is 16.
- Mixed precision only on CUDA (fp16 autocast + `GradScaler`); MPS and CPU run fp32 unless `--dtype bf16` is passed (experimental).
- Every 50 steps: log train loss, lr, tokens/sec (over the last 50 steps), grad norm, memory; call `sync(device)` before reading the clock so the timing is real. Every 250 steps: validation loss over 50 batches.
- Checkpoint every 500 steps to `runs/<run-name>/ckpt.pt` (model, optimizer, step, RNG states, config), atomically (write temp, rename). `--resume` continues from it.
- Writes `runs/<run-name>/metrics.jsonl` and logs to MLflow (`sqlite:///runs/mlflow.db`, experiment `phase4-model-internals`, run name from `--run-name`). On Kaggle MLflow is optional; JSONL always works.
- At the end: saves `final.pt`, prints a 3-sample generation, writes `loss_curve.png` (train and val vs step; matplotlib).

**Acceptance check for your `get_lr` test:**
```bash
cd llm_from_scratch && uv run pytest tests/test_lr.py -q
```
Expected: at step 0 lr is 0 (or tiny), at `warmup` it is `lr_max`, at `max_steps` it is `lr_min`, monotone decreasing after warmup.

**Hints for the tutor:** walk the learner through why we clip gradients (one bad batch cannot blow up weights), why AdamW excludes biases and norms from weight decay, why warmup helps (Adam's second-moment estimates are poor at step 0), and what `tokens/sec` measures. Question: "If I double the batch size and keep the LR, what usually happens?"

**Common pitfalls:** timing without `torch.mps.synchronize()` (GPU is asynchronous; you will measure launch time, not compute time); resuming without restoring the RNG and data position (a resumed run then differs from an uninterrupted one); evaluating without `model.eval()` / `torch.no_grad()`.

---

### Step 4.8: Train the tiny GPT on your Mac (MPS)

**Goal:** a trained 12.3M-parameter model that generates readable children's stories, with a loss curve and measured speed and memory.

**Why:** this is the "done when" for the phase: your own tokenizer, your own transformer, your own text.

**Mode:** you run it; AI MAY WRITE the run commands and plotting.

**Instructions:**
1. **Smoke run (Shakespeare, ~5 minutes):** `configs/smoke.yaml`: same model with `dropout: 0.1`, `ctx: 256`, batch 32, 600 steps, lr 1e-3, warmup 50. Run it:
   ```bash
   cd llm_from_scratch
   uv run python -m llm_from_scratch.train --config configs/smoke.yaml --run-name p4/smoke-shakespeare-s1337
   ```
   Expected: train loss falls from 8.3 to below 3 within 100 steps, to about 1.5-2.5 train; validation loss stops improving and diverges from train after a few hundred steps (1M-character data, 12M parameters: overfitting is expected and is itself a lesson). Record tokens/sec and memory.
2. **Project the main run:** run the main config for 50 steps, read tokens/sec, compute `5000 * 8192 / tokens_per_sec`. If the projection exceeds 2.5 hours, reduce to `steps: 3000` or `d_model`/layers (note the change in your report), and say so.
3. **Main run (TinyStories):**
   ```bash
   caffeinate -i uv run python -m llm_from_scratch.train --config configs/main.yaml --run-name p4/main-tinystories-s1337
   ```
   On power, lid open, other apps closed, Ollama idle. If interrupted, add `--resume`. While it runs, work on 4.9 (you can use an earlier checkpoint) and 4.12.
4. Record: final train/val loss, perplexity, tokens/sec at step 100 and at the end (throttling check), peak memory, wall-clock time, and the loss curve image.
5. Generate 5 samples with a prompt (e.g. "Once upon a time"). Save to `notes/samples-main.txt`.

**Hints for the tutor:** explain what a good validation loss means here without relying on a remembered number: compare to `ln(4096)=8.32` (random), the loss of a unigram model of your data (compute it: entropy of token frequencies, probably about 6), and the Shakespeare run. Expected final TinyStories validation loss is in the low-to-mid 1s to about 2 nats for this setup (a rough expectation; the exact value depends on your tokenizer and is not a target). Generated text should be grammatical, simple, and may lose the plot after a few sentences; that is normal for 12M parameters and 41M tokens. Chinchilla-style rule of thumb is about 20 tokens per parameter (about 250M tokens for this model), so this run is deliberately under-trained; mention it in the report.

**Acceptance check:**
```bash
ls runs/p4/main-tinystories-s1337/    # final.pt  metrics.jsonl  loss_curve.png
tail -n 3 runs/p4/main-tinystories-s1337/metrics.jsonl
uv run python -m llm_from_scratch.sample --ckpt runs/p4/main-tinystories-s1337/final.pt --prompt "Once upon a time" --max-new 120
```
Expected: validation loss clearly below the smoke-run and unigram baselines; the sample is readable English sentences about simple characters. Loss curve decreasing, with the validation curve close to training (single pass, no overfitting).

**Common pitfalls:**
- Fan-less throttling: tokens/sec drops 20-50% after 10-20 minutes. Keep the Mac off soft surfaces, on a hard table, and report it.
- The Mac sleeping despite `caffeinate -i` when the lid closes on battery: be on power.
- MPS out-of-memory errors: lower batch to 16 with `grad_accum: 2`.
- Unsupported-op errors on MPS: set `PYTORCH_ENABLE_MPS_FALLBACK=1` and note which op fell back (fallback ops are slow).
- Comparing runs with different seeds or data order and calling the difference "real".

---

### Step 4.9: Sampling: temperature, top-k, top-p

**Goal:** `generate()` with greedy, temperature, top-k and top-p, all unit tested.

**Why:** the same decoding knobs control Ollama's `temperature`/`top_p` options in the RAG system. Knowing what they do to the distribution lets you set `temperature=0` for judges and answer models in later phases with understanding.

**Mode:** **YOU WRITE** `src/llm_from_scratch/sample.py` and `tests/test_sample.py`.

**Instructions (interface):**
```python
def sample_next(logits: Tensor, temperature: float = 1.0, top_k: int | None = None,
                top_p: float | None = None, generator: torch.Generator | None = None) -> Tensor:
    """logits: [B, V] -> next token ids [B]. temperature == 0 means argmax."""

@torch.no_grad()
def generate(model, idx: Tensor, max_new_tokens: int, **sampling_kwargs) -> Tensor:
    """idx: [B, T0] -> [B, T0 + max_new_tokens]. Crops the context to the last cfg.ctx tokens each step."""
```
Order of operations: divide by temperature, then top-k filter, then top-p filter on the sorted probabilities, then renormalise, then sample with `torch.multinomial`. Stop early at `<|endoftext|>` if requested. Also provide a CLI `python -m llm_from_scratch.sample --ckpt ... --prompt ... --temperature ... --top-p ...`.

Tests:
1. `temperature=0` equals argmax; repeated calls are identical.
2. With `top_k=1`, always the argmax token.
3. Top-p example: probabilities `[0.5, 0.3, 0.1, 0.05, 0.05]`, `top_p=0.8`: after filtering, only tokens 0 and 1 have non-zero probability, renormalised to `[0.625, 0.375]` (test the filtered distribution function, not just samples).
4. Top-p always keeps at least one token (`top_p=0.0` or a very peaked distribution).
5. Statistical test: sample 20,000 times from a known 3-token distribution with a fixed generator; empirical frequencies within 0.02 of the true ones; with `temperature=2` the entropy increases, with `temperature=0.5` it decreases.
6. Top-k never returns a token outside the k largest.
7. Determinism: same seed and generator, same output.

Experiment (record in the report): for the same 5 prompts, generate with the grid `temperature in {0, 0.5, 0.8, 1.0, 1.5}` x `top_p in {1.0, 0.9}`; write down what you see (repetition at low temperature, nonsense at high). Compute a simple repetition rate (fraction of 4-gram repeats within the sample) per setting and put it in a small table.

**Hints for the tutor:** misconceptions: "top-p 0.9 keeps 90% of tokens" (no: keeps the smallest set with 90% of the probability mass); "temperature changes what the model knows" (it only reshapes the output distribution). Question: "Why does temperature 0 matter for a judge model in Phase 2?" (reproducible grading).

**Acceptance check:** `uv run pytest tests/test_sample.py -q` passes, and the sampling grid table exists in `notes/sampling-grid.md`.

**Common pitfalls:** applying top-p to unsorted probabilities; including the token that crosses the threshold incorrectly (off-by-one: you want to keep it); dividing by temperature 0; using `torch.multinomial` on probabilities with NaNs; forgetting `model.eval()`; feeding more than `ctx` tokens (crop).

---

### Step 4.10: Break-it experiments

**Goal:** remove or damage one component at a time and measure the effect, so each component has a measured reason to exist.

**Why:** you do not understand a part until you have seen what happens without it. These are also the best interview stories.

**Mode:** **YOU WRITE** the hypotheses (before running) and the interpretation; AI MAY WRITE the config files and a runner script that queues them.

**Setup:** all runs on `shakespeare.bin`, 600 steps (about 5-8 min each on MPS), seed 1337, batch 32, ctx 256, the same eval every 100 steps. Write a one-line prediction for each run before running it. Queue overnight or while doing 4.12:
```bash
for cfg in configs/breakit_*.yaml; do caffeinate -i uv run python -m llm_from_scratch.train --config $cfg; done
```
See the experiments table in the "Experiments" section below. For the "no mask" run, additionally generate text from the trained model and from the baseline and compare; also compute the validation loss **with** the mask applied at evaluation (what a user would experience at generation time).

**Hints for the tutor:** the no-mask result is the lesson: training loss collapses toward 0 because the model copies the next token, and generation is garbage. Ask the learner to predict before running. If a result surprises them, ask them to form a hypothesis and test it before looking up an explanation.

**Acceptance check:** `notes/breakit.md` has the table with baseline mean and spread, each variant's final train and val loss, the prediction, the outcome, and one sentence of explanation. All runs appear in MLflow: `uv run mlflow ui --backend-store-uri sqlite:///runs/mlflow.db --port 5002`.

**Common pitfalls:** changing two things at once; a single baseline seed (you cannot tell noise from effect: run the baseline with seeds 1337 and 7 and use the difference as your noise estimate); declaring "no mask is better" because train loss is lower (it is cheating, look at generation); reading a diverged run's NaN loss as "worse" rather than finding the cause (record the step it diverged).

---

### Step 4.11: Run the same script on a free Kaggle GPU and compare speed

**Goal:** the identical `train.py` and config run on a Kaggle GPU (CUDA); you compare tokens/sec, wall time and final loss with the Mac.

**Why:** this proves the `get_device()` portability claim, gives you a speed comparison on real hardware, and sets up Kaggle for Phases 5-6.

**Mode:** AI MAY WRITE `kaggle/train_kaggle.ipynb` (setup cells) and `configs/kaggle.yaml`. You run it and interpret the numbers.

**Instructions:**
1. On kaggle.com: create a notebook, Settings: Accelerator = GPU (T4 or P100 as offered; check what you are given and record it), Internet = On (needs a verified phone number). Check the weekly GPU quota shown in the notebook UI (about 30 h/week is the unofficial figure; verify).
2. Upload the package: `cd llm_from_scratch && git archive --format=zip -o /tmp/llm_from_scratch_src.zip HEAD src configs pyproject.toml` (or push the repo to GitHub and `git clone` in the notebook). Upload `data/tokenizer.json`, `tinystories_train.bin`, `tinystories_valid.bin` as a private Kaggle Dataset (about 100 MB; do not upload anything copyrighted beyond the dataset licence).
3. Notebook cells (AI writes them): check the GPU (`!nvidia-smi`), `pip install` only what is missing (Kaggle images already have torch; do not reinstall torch), install the package with `pip install -e .`, set `DATA_DIR`, run the same CLI: `python -m llm_from_scratch.train --config configs/kaggle.yaml --device auto --run-name p4/main-tinystories-kaggle-s1337`. Verify the first printed line says `device: cuda`.
4. `configs/kaggle.yaml` is `main.yaml` with only the dtype (fp16 autocast with GradScaler on T4/P100; bf16 is not supported on T4) and data path changed. Keep model, batch, steps, seed the same so only the hardware differs.
5. Download `runs/.../metrics.jsonl` from the notebook output into `llm_from_scratch/runs/kaggle/`.
6. Compare in a table: device, GPU name, dtype, tokens/sec (median over steps 100-end), time for 5,000 steps, peak memory, final val loss. Do the loss curves look alike? Final loss will differ slightly (different numerics, fp16, different RNG streams on CUDA); the question is whether the difference exceeds the seed-to-seed noise you measured in 4.10.
7. Optional: try `torch.compile` on CUDA and on MPS; record speedup or failure. check: PyTorch docs; MPS support for `torch.compile` has been limited.

**Hints for the tutor:** why the GPU is faster (thousands of parallel units, tensor cores in fp16, high-bandwidth memory) and why a 12M model may not saturate a T4 (small matrices, kernel launch overhead; larger batches raise tokens/sec). Question: "If Kaggle gives 5x the tokens/sec, why not always train there?" (queue limits, setup time, session limits of about 12 hours (check), data transfer, you cannot iterate interactively.)

**Acceptance check:** `notes/mac-vs-kaggle.md` with the table, plus a screenshot or copied first lines of the run proving `device: cuda`. The same command and config worked in both places with no code edit.

**Common pitfalls:** reinstalling torch in Kaggle and breaking CUDA; forgetting to enable Internet before `pip install`; session timeout without saving (checkpoint to `/kaggle/working`, which is preserved as output); fp16 NaN losses (GradScaler missing or LR too high in fp16: keep scores softmax in fp32); two GPUs ("T4 x2") do not speed up single-process training: use one.

---

### Step 4.12: KV cache: implement it and measure the speedup

**Goal:** incremental decoding with a per-layer key/value cache that gives the same logits as full recomputation, plus a benchmark.

**Why:** the KV cache explains why long contexts consume memory, why the first token is slow ("prefill") and later tokens fast ("decode"), and why Ollama's `LLM_CONTEXT_LENGTH` is a memory decision in your RAG system.

**Mode:** **YOU WRITE.** (The benchmark plotting script `scripts/bench_kv.py` is AI MAY WRITE.)

**Files:** `src/llm_from_scratch/kvcache.py` (or methods added to `model.py`), `tests/test_kvcache.py`, `scripts/bench_kv.py`.

**Instructions (interface):**
```python
class KVCache:
    """Per layer: k [B, H, T_cached, Dh] and v [B, H, T_cached, Dh]."""
    def __init__(self, n_layer: int): ...
    def update(self, layer: int, k_new, v_new): ...   # appends along T; returns full k, v
    @property
    def length(self) -> int: ...

# GPT.forward gains: forward(idx, targets=None, cache: KVCache | None = None)
# With a cache: idx is [B, T_new]; positions are cache.length ... cache.length + T_new - 1.
```
Contract:
- Prefill: feed the prompt `[B, T0]`; the cache fills; logits for the last position are used to sample.
- Decode: each step feeds only the newest token `[B, 1]`; the position embedding index is `cache.length`; the new q attends over all cached k and v. No causal mask is needed for a single query row (all cached positions are earlier), but your prefill must still apply the mask.
- Generation may not exceed `ctx` positions with learned absolute positions. State this limit; the sampler stops at `ctx`.
- Memory: report `cache bytes = 2 * n_layer * B * H * T * Dh * 4`.

Tests:
1. **Equivalence:** for a random 40-token sequence, the logits from full forward at every position equal the logits obtained by prefilling the first 10 tokens, then decoding tokens 10-39 one by one (atol 1e-4). This is the key test.
2. Greedy generation with and without cache produces identical token ids over 100 steps.
3. Cache length grows by exactly one per decode step; the cache bytes match the formula.
4. Batch: B = 3 equivalence.

Benchmark (`scripts/bench_kv.py`, on MPS and CPU, `model.eval()`, `torch.no_grad()`): generate 200 new tokens from a 16-token prompt with and without the cache; repeat 3 times; report tokens/sec and total time; also plot time per new token vs position (without the cache it should rise with position; with the cache it should be roughly flat). Record speedup and cache size in MB. Also measure it for a batch of 8. Expect the speedup to be large and to grow with length (the uncached cost per step grows linearly in T, the cached cost is nearly constant); on a GPU small-model decode can be limited by Python and kernel-launch overhead, so the measured factor may be smaller than the theoretical one, so explain any gap.

**Hints for the tutor:** have the learner count FLOPs for token t with and without the cache. Misconception: "the cache stores attention weights" (it stores K and V, not the weights; the new query's weights are recomputed each step). Question: "Which of Q, K, V needs to be cached and why not Q?" (Only the newest token's query is ever used.) Extension: compute the cache memory for a hypothetical 36-layer model with 8 KV heads and head dim 128 in fp16 at 32k context: `2*36*8*128*2*32768 = 4.8 GB`. (This is an illustrative configuration, not Qwen's real one; the real figures come from 4.15.)

**Acceptance check:**
```bash
cd llm_from_scratch && uv run pytest tests/test_kvcache.py -q
uv run python scripts/bench_kv.py   # prints a table and writes notes/kv-bench.png
```
Expected: tests pass; the table shows cached decoding faster than uncached at 200 new tokens (record your factor), and the plot shows the flat vs rising lines.

**Common pitfalls:**
- Wrong position index in decode (using 0 instead of `cache.length`): outputs look plausible but diverge from the full forward. Test 1 catches it.
- `torch.cat` each step copies the whole cache (O(T) per step): fine here; mention preallocation as the production approach.
- Forgetting that prefill and decode go through the same code but different mask logic.
- Benchmarking without `sync(device)` on MPS.
- Cache not reset between prompts.

---

### Step 4.13: Port the attention block to MLX

**Goal:** `mlx_attention.py` with a multi-head causal attention module in MLX that, given the same weights as your PyTorch module, produces the same output; plus a speed comparison.

**Why:** shows how the same math is expressed in a different framework (lazy evaluation, functional gradients, unified memory), preparing Phase 6's MLX-LM LoRA run.

**Mode:** **YOU WRITE.**

**Files:** `src/llm_from_scratch/mlx_attention.py`, `tests/test_mlx.py` (starts with `mx = pytest.importorskip("mlx.core")`), `scripts/bench_attention.py`.

**Instructions:**
1. Re-implement `CausalSelfAttention` with `mlx.nn.Module`, `nn.Linear`, `mx.softmax`, `mx.tril`/boolean mask, `mx.where` or additive `-inf` mask. Keep shapes identical: input `[B, T, d]`.
2. Weight transfer: write `load_from_torch(mlx_module, torch_module)` that copies the weights via NumPy (`torch.Tensor.numpy()` to `mx.array`). Watch the layout: PyTorch `nn.Linear` weight is `[out, in]`; check MLX's `nn.Linear` layout in its docs (it stores the same orientation and applies `x @ W.T`; verify with a one-line test rather than trusting memory).
3. Tests: outputs match PyTorch within 1e-4 for random input; causal no-leak test as in 4.4; gradient of a scalar loss w.r.t. `Wq` matches PyTorch's within 1e-3 (use `nn.value_and_grad` in MLX).
4. Also compare against `mx.fast.scaled_dot_product_attention` (check: current signature and how to pass a causal mask in your installed MLX version).
5. Benchmark (`scripts/bench_attention.py`): forward and forward+backward of one attention layer at `B=32, T=256, d=384, H=6`, fp32, 20 iterations after 3 warm-ups: PyTorch MPS vs MLX GPU vs PyTorch CPU. In MLX you must force evaluation: `mx.eval(out)` (otherwise you time graph building); in PyTorch call `torch.mps.synchronize()`. Report ms per iteration and memory.
6. Write down the differences you hit: lazy vs eager, `mx.eval`, no in-place `.to(device)` (unified memory), gradients via function transforms (`mx.grad`, `nn.value_and_grad`) rather than `.backward()`, `mx.compile`.

**Hints for the tutor:** explain unified memory (CPU and GPU share the same RAM so there is no copy) and lazy evaluation (operations build a graph; computation happens at `mx.eval`). Question: "Why does a naive MLX benchmark without `mx.eval` look impossibly fast?" Another: "Why do we still keep PyTorch as the main stack?" (CUDA portability, ecosystem, Phase 6's PEFT/TRL, CI on Ubuntu.)

**Acceptance check:**
```bash
cd llm_from_scratch && uv run pytest tests/test_mlx.py -q   # passes on the Mac, skips on Ubuntu
uv run python scripts/bench_attention.py
```
Expected: output match within tolerance; benchmark table with three rows. Do not predict which is faster; record what you measure (MLX is often faster on Apple silicon for small ops, but measure).

**Common pitfalls:** timing lazy computation; mixing up weight orientation (outputs are wrong but finite); dtype mismatch (MLX defaults to float32 for random normal; check); using NumPy float64 in the transfer and getting a float64 MLX array.

---

### Step 4.14: Contrastive loss with in-batch negatives (InfoNCE)

**Goal:** a hand-written `info_nce(q, p, temperature)` loss, tested against PyTorch's cross-entropy and on a toy training problem.

**Why:** this is the loss behind sentence-transformers' `MultipleNegativesRankingLoss`, which you will use (and understand) in Phase 5 to fine-tune `bge-small`.

**Mode:** **YOU WRITE.**

**Files:** `src/llm_from_scratch/contrastive.py`, `tests/test_contrastive.py`, `scripts/toy_contrastive.py`.

**Instructions (interface):**
```python
def info_nce(q: Tensor, p: Tensor, temperature: float = 0.05, symmetric: bool = False) -> Tensor:
    """q, p: [B, D] embeddings, row i of q matches row i of p. Returns scalar loss.
    L2-normalise inside; logits = (q @ p.T) / temperature  -> [B, B]; labels = arange(B).
    symmetric=True averages loss(q->p) and loss(p->q)."""
```
Write the loss using `logsumexp` yourself (not `F.cross_entropy`) so you see the formula, and use `F.cross_entropy` only in the test as a reference.

Tests:
1. The worked example from the primer: `S = [[0.8,0.2,0.1],...]` with `tau=1` (bypass normalisation with a helper that takes a similarity matrix) gives row-0 loss 0.7156.
2. Equals `F.cross_entropy(logits, arange(B))` within 1e-6.
3. Identical embeddings for all items give loss `ln(B)` (for example B = 8: 2.0794).
4. Perfectly separated orthogonal embeddings with small tau give loss near 0.
5. Gradient flows to both `q` and `p`; no NaN at `temperature=0.01` with large-norm inputs (this is why you normalise and use `logsumexp`).
6. `symmetric=True` gives the average of the two directions; swapping `q` and `p` leaves the symmetric loss unchanged.
7. Permuting the batch (same permutation for q and p) leaves the loss unchanged.
8. A false-negative demonstration: duplicate an item in the batch (two rows of `p` equal) and show the loss for those rows cannot go to 0; write one sentence on why (and what Phase 5 does about duplicates: hard-negative filtering).

Toy training (`scripts/toy_contrastive.py`): 256 "pairs" where `q = e_i + noise`, `p = e_i + noise` for random 32-dim `e_i`, learn a linear encoder, show recall@1 (rank of the true `p` for each `q` in the batch) going from about 1/B to near 1 as the loss drops, and plot it. Run for `B in {8, 32, 128}` and `tau in {1.0, 0.1, 0.02}`; put the nine final recalls in a table: bigger B and smaller tau should help up to a point; report what you find.

**Hints for the tutor:** link to Phase 5: "your question is `q_i`, its gold chunk is `p_i`, the other questions' chunks in the batch are negatives; if two questions in the batch share a gold chunk, you have a false negative." Question: "Why does the loss at initialisation equal ln(B), and what does that tell you about picking batch size?" Misconception: "temperature is a learning rate" (no: it scales logits and sets how sharply the loss focuses on hard negatives).

**Acceptance check:** `uv run pytest tests/test_contrastive.py -q` passes; the 3x3 table is in `notes/infonce-grid.md`.

**Common pitfalls:** forgetting to normalise (then the "temperature" is meaningless); computing softmax over the wrong axis (rows vs columns); `exp` overflow without the max-subtraction trick; labels as `torch.arange(B)` on the wrong device.

---

### Step 4.15: Read Qwen's architecture and map it to yours

**Goal:** a mapping table from each component of your GPT to Qwen's, plus working RMSNorm, RoPE, grouped-query attention and SwiGLU modules in `modern.py`, tested, and the actual KV-cache size of the Qwen model you use.

**Why:** the answer model in your RAG system is Qwen3.5-4B. This step turns it from a name into a diagram, and sets up Phase 6 (LoRA targets: which linear layers; why GGUF layers are what they are).

**Mode:** **YOU WRITE** `modern.py` and `tests/test_modern.py`. Reading is yours; the AI explains confusing code when asked.

**Files:** `src/llm_from_scratch/modern.py`, `tests/test_modern.py`, `notes/qwen-mapping.md`, `scripts/qwen_config_report.py` (AI MAY WRITE: loads a config and prints a table).

**Instructions:**
1. **Get the config without weights.** With the `compare` group installed: `AutoConfig.from_pretrained("<repo id>")` from `transformers` for the Qwen model you use. check: the exact Hugging Face repo id for Qwen3.5-4B (look at the model page; the GGUF file's name `Qwen_Qwen3.5-4B-Q4_K_M.gguf` suggests the upstream repo `Qwen/Qwen3.5-4B`, but verify). The config download is a few KB; do not download weights. If the config shows hybrid or linear-attention layers (see the primer), also read the Qwen3 dense model's config for the standard blocks.
2. **Read the code.** In the installed `transformers` package find `models/qwen3/modeling_qwen3.py` (and the Qwen3.5 module if present; check the folder names). Read, in this order: the attention class (projections, q/k norm if present, RoPE application, `repeat_kv` for GQA), the MLP class (SwiGLU), the RMSNorm class, the decoder layer, and the model's forward. For each, write 2-3 lines in `notes/qwen-mapping.md`.
3. **Fill the mapping table** (use the learner's real config values):

   | Component | Your GPT | Qwen (from config / code) | What it buys |
   |---|---|---|---|
   | Normalisation | LayerNorm (mean and variance, bias) | RMSNorm | fewer ops, no mean subtraction, similar quality |
   | Position | learned `wpe` added to input | RoPE applied to q and k in every layer | relative positions; context extension |
   | Attention heads | H query, H key/value heads | `num_attention_heads` query heads, `num_key_value_heads` KV heads | KV cache size divided by the group factor |
   | MLP | Linear(d,4d), GELU, Linear(4d,d) | gate/up/down with SiLU gating (SwiGLU), hidden `intermediate_size` | better quality per parameter |
   | Biases | none (4.5) | usually none on MLP/attention out; check q,k,v bias | |
   | Embeddings | tied | check `tie_word_embeddings` | |
   | Vocabulary | 4,096 | `vocab_size` (about 150k, check) | |
   | Context | 256 | `max_position_embeddings`; RoPE base `rope_theta` | |

4. **Compute from the config** (script or by hand, shown in your notes): parameters per layer and total (compare with the GGUF file size: 2.8 GB at about 4.5-5 bits/weight; do the arithmetic and see whether it roughly agrees), and the **KV cache bytes per token** = `2 * num_hidden_layers * num_key_value_heads * head_dim * 2 bytes (fp16)`, and at 8,192 tokens (your `LLM_CONTEXT_LENGTH`). Compare with what it would be if there were no GQA (`num_key_value_heads = num_attention_heads`). If the model has non-attention layers, count only attention layers for the cache, and say so.
5. **Write the four modules** with shape annotations in `modern.py`:
   ```python
   class RMSNorm(nn.Module):  # forward(x: [..., d]) -> [..., d];  y = x / sqrt(mean(x^2) + eps) * weight
   def rope_frequencies(head_dim: int, max_pos: int, base: float = 10000.0): ...   # cos, sin tables [max_pos, head_dim/2]
   def apply_rope(x, cos, sin, positions): ...    # x: [B, H, T, Dh]; rotates pairs (x_{2i}, x_{2i+1}) by angle pos * theta_i
   class GroupedQueryAttention(nn.Module):  # n_head query heads, n_kv_head KV heads; n_head % n_kv_head == 0
   class SwiGLU(nn.Module):  # down(silu(gate(x)) * up(x))
   ```
   Note on RoPE conventions: Hugging Face's Llama/Qwen code pairs dimension `i` with `i + Dh/2` ("rotate half"), while the original paper pairs adjacent dimensions. Both are valid but not interchangeable with pretrained weights. Use the Hugging Face convention so you can compare with the library, and say which you chose.
6. **Tests (`tests/test_modern.py`):**
   - RMSNorm output has mean-square about 1 (before the learned weight); matches `torch.nn.RMSNorm` if your torch version has it (check), or a NumPy reference.
   - RoPE: **relative-position property:** for random `q, k`, `dot(rope(q, m), rope(k, n))` is the same for `(m, n) = (3, 1)` and `(10, 8)` (both offsets 2); norm of a vector is preserved by the rotation; position 0 is the identity.
   - GQA: with `n_kv_head == n_head` its output equals your MHA module's with the same weights; with `n_kv_head == 1` (MQA) it runs and the KV tensors have 1 head; causal no-leak test passes; the KV cache bytes are `n_head / n_kv_head` times smaller.
   - SwiGLU: output shape; with `hidden = round(8/3 * d)` rounded to a multiple of 64, the parameter count is within 1% of the 4d GELU MLP (3 * d * 1024 vs 2 * d * 1536 for d = 384: both 1,179,648).
7. **Optional ablation (only if time allows; about 1 hour of background compute):** a `modern` flag in `GPTConfig` swapping LayerNorm to RMSNorm, learned positions to RoPE, MLP to SwiGLU, and `n_kv_head=2`. Train 600 steps on Shakespeare (as in 4.10) and compare val loss and tokens/sec with the baseline, one component at a time. Report as an experiment (see table).

**Hints for the tutor:** have the learner explain RoPE with a clock-hand analogy (each dimension pair is a clock hand rotated by position times a per-pair frequency). Misconceptions: "GQA reduces the number of query heads" (no, KV heads); "SwiGLU just changes the activation" (it adds a third matrix with a gate). Check: "Which of your tensors does LoRA in Phase 6 typically target, and where do they sit in Qwen's layer?" (q_proj, k_proj, v_proj, o_proj, and gate/up/down).

**Acceptance check:**
```bash
cd llm_from_scratch && uv run pytest tests/test_modern.py -q
uv run python scripts/qwen_config_report.py   # prints the table with the real Qwen numbers
```
Expected: tests pass; `notes/qwen-mapping.md` has the completed table with real config values, the KV-cache sizes with and without GQA, and a clear statement of anything in Qwen3.5 that does not appear in your model.

**Common pitfalls:**
- RoPE with the wrong pairing convention or applied to v (only q and k are rotated).
- `repeat_kv` mistakes: KV heads must be repeated to match query heads in contiguous groups (query heads 0..g-1 share KV head 0).
- Trusting a remembered config number: always print it from the config.
- Downloading the full model weights unnecessarily (memory and disk) or loading Qwen weights while Ollama has the 4B model loaded.

---

### Step 4.16: Quantisation: write a block-wise quantiser and explain Q4_K_M

**Goal:** a block-wise quantiser/dequantiser, a measurement of its error and of its effect on your trained GPT, and a written explanation of Q4_K_M using the 8-weight example from the primer.

**Why:** your RAG system runs a Q4_K_M model. Knowing exactly what was lost explains quality differences between quantisation levels, file sizes, and speed.

**Mode:** **YOU WRITE** `quant.py` and `tests/test_quant.py`; AI MAY WRITE `scripts/quant_report.py` (loops and a results table).

**Instructions (interface):**
```python
def quantize_blockwise(w: Tensor, bits: int = 4, block: int = 32, symmetric: bool = True) -> tuple[Tensor, Tensor, Tensor | None]:
    """w: any shape, flattened into blocks of `block` (pad the last block). Returns (q int8 values in [-2^(b-1), 2^(b-1)-1] or [0, 2^b-1], scales [n_blocks], mins [n_blocks] or None)."""
def dequantize_blockwise(q, scales, mins, shape, block, symmetric) -> Tensor: ...
def bits_per_weight(bits: int, block: int, scale_bits: int = 16, min_bits: int = 0) -> float: ...
```
Support symmetric (scale only) and asymmetric (scale and min: `w ~ scale * q + min`, `q` in `[0, 2^b - 1]`) modes. Implement a simplified "k-quant-like" two-level scheme as a stretch: super-block of 256 with 8 sub-blocks of 32, sub-block scales/mins quantised to 6 bits against fp16 super-block factors, to reproduce the 4.5 bits-per-weight figure. (The real Q4_K encoder also searches for the best scale and min per sub-block to minimise error; describe it as such but you do not need to replicate the search. check: llama.cpp `ggml-quants.c` (`make_qkx2_quants` or similar) to read how it does it.)

Tests:
1. The 8-weight worked example from the primer reproduces exactly (`q = [1,-4,3,0,-1,7,-2,3]`, scale 0.13, max error <= 0.065).
2. Round-trip error bound: `max|w - w'| <= scale/2` per block.
3. Outlier isolation: a block with an outlier 5.0 has larger error in its own block but zero effect on the neighbouring block (this is the argument for blocks).
4. Smaller blocks reduce mean squared error on random Gaussian weights with a few injected outliers (block 256 > 64 > 32 > 16).
5. `bits_per_weight(4, 32, 16)` = 4.5 (Q4_0-style, the symmetric 32-block with an fp16 scale: 128 + 16 = 144 bits per 32 weights; here 4.5 bits per weight), and your two-level scheme computes 4.5 for the 256/8x32 layout. (Do the arithmetic in the test docstring.)
6. Shapes and padding: a tensor whose size is not divisible by the block size round-trips.
7. bits = 8 error is far smaller than bits = 4; bits = 2 is much worse.

Measurements (`scripts/quant_report.py`, on your trained main checkpoint):
- For each `bits in {8, 6, 4, 3, 2}` and `block in {256, 64, 32}`: fake-quantise every Linear weight (leave embeddings and LayerNorm in fp32 for the first run, then try including embeddings), evaluate validation loss on 50 batches, and report val loss, perplexity and bits per weight. Plot val loss vs bits per weight.
- Expected shape: 8 and 6 bits are nearly free, 4 bits costs a little (more with larger blocks), 3 bits more, 2 bits is destructive. Record your actual numbers.
- Weights footprint at each setting (parameter count x bits / 8) next to your main model's fp32 size (49 MB).
- Write a short explanation (in `notes/quantization.md`) of why Q4_K_M keeps some tensors at 6 bits (which tensors matter most: report what you measure by quantising one tensor type at a time to 3 bits, e.g. attention `Wv` vs MLP down projection vs `wte`).
- Bandwidth argument: for decoding one token an LLM reads every weight once, so tokens/sec is bounded by `memory bandwidth / model bytes`. Use your measured tokens/sec for Qwen3.5-4B Q4_K_M from `reports/phase0.md` and the model file size to compute the implied bandwidth, and what an fp16 model (about 3.5x larger) would give. State it as an estimate.

**Hints for the tutor:** misconceptions: "4-bit means 16 levels everywhere so quality is awful" (scales are per block and the effective distribution is fine); "quantised models compute in 4-bit" (llama.cpp dequantises blocks to higher precision in the kernel or uses integer dot products with scale factors; weights are stored in 4-bit). Question: "Why do outlier weights matter more in large LLMs than in your 12M model?" (activation/weight outliers appear and grow with scale; check: LLM.int8() paper.)

**Acceptance check:**
```bash
cd llm_from_scratch && uv run pytest tests/test_quant.py -q
uv run python scripts/quant_report.py     # writes notes/quantization.md table and quant_curve.png
```
Expected: tests pass; table with 15 rows; 4-bit/block-32 val loss within a small amount of the fp32 baseline (record the gap in nats and as a percentage), 2-bit clearly worse.

**Common pitfalls:** storing 4-bit values in int8 and thinking the memory shrank (it is the format, not your tensor, that counts); symmetric scale 0 when a block is all zeros (guard divide by zero); clamping error at the edge of the integer range (use absmax/7 not /8 for symmetric int4; understand why); quantising LayerNorm/bias weights (usually kept in higher precision).

---

### Step 4.17: Phase report, quiz, and interview rehearsal

**Goal:** `reports/phase4.md` (template below) with all your numbers, the quiz done, and a 2-minute spoken explanation of a transformer from memory.

**Mode:** you write the analysis; AI MAY WRITE tables from `metrics.jsonl` and plots.

**Acceptance check:** the report exists and every number in it traces to a run name in MLflow or a file in `llm_from_scratch/notes/`; you can draw the block diagram (embeddings -> N x [LN, attention, residual, LN, MLP, residual] -> LN -> logits) on paper with tensor shapes without looking; `uv run pytest` in `llm_from_scratch/` is green; `uv run pytest` at the repo root is still green (device test included); CI is green.

--------------------------------------------------------------------------------

## Experiments to run and record

Phase 4 experiments measure validation loss (and speed) on a fixed validation set. They do not use the Phase 2 RAG harness. The decision rule uses your own measured seed-to-seed spread, which is the same discipline as a confidence interval at this scale.

**Logging.** MLflow experiment `phase4-model-internals`, store `sqlite:///llm_from_scratch/runs/mlflow.db`. Run names `p4/<experiment>-<dataset>-s<seed>`, for example `p4/nomask-shakespeare-s1337`. Log params (full config, device, dtype, torch version), metrics per 50 steps, final train/val loss, tokens/sec, peak memory. Never compare two runs unless their configs differ in exactly the one thing named below.

**Noise estimate (do this first).** Baseline Shakespeare 600-step run with seeds 1337, 7, 42. Define `spread = max(val_loss) - min(val_loss)`. A change counts as real only if its val-loss difference from the baseline mean exceeds `2 x spread` (with three seeds this is a rough rule; say so).

| ID | Run name prefix | What changes | Fixed | Metric | Prediction to write first | Decision rule |
|---|---|---|---|---|---|---|
| E0 | `p4/baseline-shakespeare` | nothing (3 seeds) | data, 600 steps, config | val loss, tokens/s | | defines `spread` |
| E1 | `p4/nomask-shakespeare` | `use_mask=False` | everything else | train loss, val loss (unmasked eval), val loss (masked eval), sample quality | train loss collapses; masked val loss terrible | real if val-masked worse than baseline by > 2x spread; also inspect samples |
| E2 | `p4/noresidual-shakespeare` | `use_residual=False` | | val loss, grad norm per layer | slower or stuck; deeper = worse | as E1 |
| E3 | `p4/noln-shakespeare` | `use_ln=False` | | val loss, divergence step | may diverge at lr 1e-3 | as E1 |
| E4 | `p4/noscale-shakespeare` | `scale_scores=False` | | val loss, attention entropy | worse or unstable | as E1 |
| E5 | `p4/lr1e-2-shakespeare` | peak LR 1e-2 | | val loss, divergence | diverges or plateaus high | as E1 |
| E6 | `p4/lr1e-5-shakespeare` | peak LR 1e-5 | | val loss | barely moves in 600 steps | as E1 |
| E7 | `p4/nowarmup-shakespeare` | warmup 0 | | val loss, early grad norm | maybe fine, maybe spike | as E1 |
| E8 | `p4/nopos-shakespeare` | `use_pos_emb=False` | | val loss | slightly worse (causal masking leaks some position information) | as E1 |
| E9 | `p4/main-tinystories` vs `p4/main-tinystories-kaggle` | hardware and dtype (Mac fp32 vs Kaggle fp16 autocast) | seed, config, data | tokens/s, wall time, final val loss | Kaggle several x faster; loss within noise | speed: ratio of medians; loss: within 2x spread (Shakespeare-based spread is a proxy; say so) |
| E10 | `p4/sampling-grid` | temperature, top-p (4.9) | model | repetition rate, readability notes | | descriptive |
| E11 | `p4/kv-bench` | cache on/off, batch 1 and 8, device | model | tokens/s, ms per token vs position | | descriptive; report speedup |
| E12 | `p4/mlx-vs-torch` | framework | shapes | ms per fwd and fwd+bwd | | descriptive |
| E13 | `p4/infonce-grid` | batch size, temperature | toy data | recall@1 | | descriptive |
| E14 | `p4/quant-grid` | bits, block size | trained main model | val loss, bits per weight | | report gap to fp32 |
| E15 (optional) | `p4/modern-<component>-shakespeare` | RMSNorm / RoPE / SwiGLU / GQA, one at a time | baseline | val loss, tokens/s | | as E1 |

For each break-it run, record the step where behaviour diverged from baseline, not only the endpoint.

--------------------------------------------------------------------------------

## Checkpoint quiz

Ask one at a time; the learner answers before seeing the answer. Answers are in the tutor-only subsection below.

1. In BPE training, what exactly is counted at each iteration, and what is recorded?
2. Why can byte-level BPE never output an "unknown token"?
3. Your `encode` applies merges by rank. What would go wrong if it applied the most frequent current pair instead?
4. Write the attention formula and say what each of Q, K, V is. Why divide by sqrt(d_k)?
5. What does the causal mask do, why is it applied before softmax, and what would you see if you applied it after?
6. In your block, what are the shapes at every stage: input, after QKV projection, after splitting heads, scores, weights, after the value mix, after output projection?
7. Count the parameters in one transformer block with `d_model = 384` and no biases. Which part has the most?
8. What loss do you expect at step 0 for a vocabulary of 4,096? If you see 3.0 at step 0, what is likely wrong?
9. Your training loss goes down to 0.05 within 200 steps on a real dataset. Name two possible causes, and the one-line test for each.
10. What does top-p = 0.9 do to the distribution `[0.6, 0.25, 0.1, 0.05]`? What about top-k = 2 and temperature 0.5?
11. What exactly does the KV cache store, why is it valid to cache it, and how does its memory grow with context length, layers and KV heads?
12. Compute the InfoNCE loss for a batch of 2 with similarity matrix `[[0.9, 0.1], [0.2, 0.8]]` and tau = 1. What is the loss for an uninformative model?
13. Name four differences between your GPT and Qwen's decoder layer, and what each buys.
14. In the 8-weight quantisation example, what happens to the quantisation error if one weight in the block is 10.0? How do blocks mitigate this?
15. What does Q4_K_M mean, and why is it about 4.5 bits per weight, not 4?
16. On the Mac you measured X tokens/sec for training and on Kaggle Y. Give two reasons why the ratio is not simply the ratio of the peak FLOPS of the devices.

### Answers (tutor only)

1. All adjacent token pairs across the corpus (weighted by chunk frequency). The most frequent pair is merged into a new token id, and the pair `(a, b)` is appended to the merge list (its index defines the new id and its rank).
2. The base vocabulary contains all 256 byte values and every string is a byte sequence, so any input can at worst be spelled byte by byte.
3. Merge order defines the tokenisation learned in training. Re-ranking by frequency in new text gives different, text-dependent tokenisation that does not match what the model was trained on, and round trips would still work but token boundaries and ids would be inconsistent with training statistics.
4. `softmax(QK^T / sqrt(d_k) + mask) V`. Q: what each token looks for; K: what each token offers to be matched against; V: the content passed on if attended to. Dot products of d_k-dimensional unit-variance vectors have variance d_k, so dividing by sqrt(d_k) restores unit variance; otherwise softmax saturates and gradients vanish.
5. It forbids token i from using tokens j > i. It sets scores to -inf so softmax assigns exactly 0 and renormalises over visible tokens. After softmax, masked positions would be zeroed but rows would not sum to 1 (and information would already have been mixed into the normalisation, so scores still depend on future tokens: leakage through the denominator).
6. `[B,T,d]`; `[B,T,3d]`; `[B,H,T,Dh]` for each of q, k, v; scores `[B,H,T,T]`; weights `[B,H,T,T]`; value mix `[B,H,T,Dh]` then `[B,T,d]` after merging heads; output projection `[B,T,d]`.
7. Attention `4d^2 = 589,824`, MLP `8d^2 = 1,179,648`, LayerNorms `4d = 1,536` (weight+bias for two norms). Total 1,771,008. The MLP has the most (two thirds).
8. `ln(4096) = 8.32`. A value like 3.0 suggests labels leak (target not shifted, causal mask missing, or targets included in the input), or the test is evaluated on an already-trained model.
9. (a) Target not shifted so the model copies the input; test: assert `y[:, :-1] == x[:, 1:]` and that the first-token loss is high. (b) The mask is missing or wrong so the model reads the future; test: the no-leak test (change future tokens, outputs before them must not change). Also possible: data duplication/overfit on a tiny dataset (check train vs val loss).
10. Top-p 0.9: cumulative 0.6, 0.85, 0.95; the smallest set reaching 0.9 is the first three tokens; renormalise to `[0.632, 0.263, 0.105, 0]`. Top-k = 2 keeps `[0.6, 0.25]`; temperature 0.5 squares the probabilities relative to each other (logits doubled): `[0.6^2, 0.25^2] = [0.36, 0.0625]` normalised: `[0.852, 0.148]`.
11. Keys and values of all previous tokens per layer and KV head. Valid because with a causal mask past tokens' K and V never depend on later tokens. Memory = `2 * layers * kv_heads * head_dim * bytes * tokens * batch`, linear in each.
12. Row 0: `-0.9 + ln(e^0.9 + e^0.1) = -0.9 + ln(2.4596 + 1.1052) = -0.9 + 1.2711 = 0.3711`. Row 1: `-0.8 + ln(e^0.2 + e^0.8) = -0.8 + ln(1.2214 + 2.2255) = -0.8 + 1.2373 = 0.4373`. Mean = 0.4042 (small differences in the last digit are rounding). Uninformative: `ln 2 = 0.693`.
13. Any four of: RMSNorm instead of LayerNorm (cheaper, no mean/bias), RoPE instead of learned absolute positions (relative position, longer contexts), GQA instead of full multi-head (smaller KV cache), SwiGLU instead of GELU MLP (better quality per parameter), no biases, much larger vocabulary, possibly tied/untied embeddings, and (for Qwen3.5, check config) possible non-attention layers.
14. Scale becomes 10/7 = 1.43; all other weights, being below 0.7 in magnitude, round to 0 or +/-0 values (error equals their own magnitude). Smaller blocks isolate the outlier to its own block.
15. A k-quant: 256-weight super-blocks with 8 sub-blocks of 32; each sub-block has a 6-bit scale and 6-bit min; two fp16 super-block factors. 4-bit weights plus metadata gives 144 bytes per 256 weights = 4.5 bits per weight. "M" is a mix where some tensors use higher precision (Q6_K).
16. Examples: small kernels do not saturate the GPU (launch overhead, memory-bound ops like softmax and layer norm); fp16 tensor cores vs fp32 on Mac; throttling on the fanless Air; data loading; different memory bandwidth; software maturity (CUDA kernels versus MPS).

--------------------------------------------------------------------------------

## Reading list

| # | Item | What to look for | Supports |
|---|---|---|---|
| 1 | Vaswani et al., "Attention Is All You Need" (2017) | Figure 1 and 2; the scaling by sqrt(d_k) and why; multi-head; positional encoding | 4.4, 4.5 |
| 2 | Karpathy, "Let's build GPT: from scratch, in code, spelled out" (YouTube) | Watch after you have tried 4.4 yourself, to compare; the "mathematical trick" of masked averaging | 4.4-4.7 |
| 3 | Karpathy, "Let's build the GPT Tokenizer" (YouTube) and the `minbpe` repo | Regex splitting, byte-level BPE, special tokens, why tokenisation causes odd model behaviour | 4.2 |
| 4 | Karpathy, `nanoGPT` repo (GitHub) | Compare `model.py` and `train.py` with yours: init scheme, weight decay groups, LR schedule | 4.5, 4.7 |
| 5 | Sennrich, Haddow, Birch, "Neural Machine Translation of Rare Words with Subword Units" (2016) | The original BPE-for-NLP algorithm | 4.2 |
| 6 | Radford et al., "Language Models are Unsupervised Multitask Learners" (GPT-2, 2019) | Byte-level BPE and the pre-tokenisation rules | 4.2 |
| 7 | Eldan and Li, "TinyStories: How Small Can Language Models Be and Still Speak Coherent English?" (2023) | Why simple synthetic data lets small models work; their model sizes and evaluation | 4.8 |
| 8 | Holtzman et al., "The Curious Case of Neural Text Degeneration" (2019) | Why top-p exists; failures of greedy and pure sampling | 4.9 |
| 9 | Xiong et al., "On Layer Normalization in the Transformer Architecture" (2020) | Pre-LN vs post-LN training stability | 4.5, 4.10 |
| 10 | Reimers and Gurevych, "Sentence-BERT" (2019) | How siamese training makes embeddings comparable with cosine | 4.14 |
| 11 | van den Oord et al., "Representation Learning with Contrastive Predictive Coding" (2018) | Origin of InfoNCE | 4.14 |
| 12 | Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding" (2021) | Section on the rotation matrix and the relative-position property | 4.15 |
| 13 | Ainslie et al., "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints" (2023) | KV cache reduction vs quality | 4.15 |
| 14 | Shazeer, "GLU Variants Improve Transformer" (2020) | SwiGLU and why hidden size is 2/3 of 4d | 4.15 |
| 15 | Zhang and Sennrich, "Root Mean Square Layer Normalization" (2019) | RMSNorm derivation | 4.15 |
| 16 | The Qwen3 technical report (2025) and the Qwen3.5 model card on Hugging Face (check for a technical report) | Layer counts, heads, GQA ratios, training data, any hybrid layers | 4.15 |
| 17 | The `transformers` source: `models/qwen3/modeling_qwen3.py` | Read each class in the order given in 4.15 | 4.15 |
| 18 | Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (vLLM, 2023) | Why KV cache memory is the serving bottleneck; used in Phase 10 | 4.12 |
| 19 | Dettmers et al., "LLM.int8()" (2022); llama.cpp k-quants pull request and `ggml-quants.c` (check the PR number and file) | Outliers and block-wise scales; the k-quant layouts | 4.16 |
| 20 | 3Blue1Brown, "Deep Learning" series, the chapters on transformers and attention (YouTube) | Visual intuition if the formulas feel abstract | Primer 3 |
| 21 | Hoffmann et al., "Training Compute-Optimal Large Language Models" (Chinchilla, 2022) | The tokens-per-parameter rule used in 4.8's remark | 4.8 |

Week plan: read 1, 2, 3 before or during 4.2-4.5; 7 and 8 around 4.8-4.9; 10 and 11 before 4.14; 12-16 before 4.15; 19 before 4.16.

--------------------------------------------------------------------------------

## Interview prep

Answer with your own numbers. Each outline is a skeleton; fill in your measured values.

1. **Explain self-attention and draw a transformer block.**
   - Q, K, V from the same input; weights = softmax(QK^T / sqrt(d_k) + causal mask); output = weights x V; heads concatenated and projected.
   - Pre-LN block: x + attn(LN(x)); x + MLP(LN(x)); residual stream idea.
   - "I built it with tests: weights rows sum to 1 and changing future tokens leaves earlier outputs bit-identical."
2. **Why scale by sqrt(d_k)?**
   - Variance of dot product grows with d_k; softmax saturates; gradients vanish.
   - "My E4 run (no scaling) gave val loss X vs baseline Y."
3. **How does BPE work, and why byte-level?**
   - Counts pairs, merges most frequent, merges applied by rank at encode time, regex pre-tokenisation.
   - Byte-level means no unknown tokens; tokenizer trained on children's stories gave A tokens/char vs GPT-2's B on a paper page (my numbers).
4. **How many parameters does your model have and where are they?**
   - 12.3M: embeddings 13%, attention one third and MLP two thirds of each block; 12 L d^2 rule; tied output layer.
   - Cost estimate: 6N FLOPs per token; my run took H hours for 41M tokens at T tokens/s.
5. **What happens without the causal mask / residuals / layer norm?** (your break-it results)
   - No mask: train loss collapsed to X but generation was garbage; the model copies the future.
   - No residuals: val loss X vs Y (depth stopped helping); no LN: diverged at step S.
   - Method: one change at a time, seed spread Z, 2x rule.
6. **How does a KV cache work and what does it cost?**
   - Caches K and V per layer; prefill vs decode; per-token bytes formula; my measured speedup S at 200 tokens and cache size M MB.
   - GQA divides cache by group factor; Qwen's real per-token KV size from config is Q KB.
7. **Compare temperature, top-k and top-p. How do you choose for a RAG answer model?**
   - Reshape distribution vs truncate set vs truncate by mass.
   - For grounded QA: low temperature or 0 for reproducibility and judges; my grid showed repetition rate R at T=0.5 and nonsense at T=1.5.
8. **What does contrastive loss with in-batch negatives do, and what are its pitfalls?**
   - Cross-entropy over a BxB similarity matrix; temperature; larger B means more negatives; false negatives when duplicates occur; initial loss ln B.
   - "My toy grid: recall@1 vs B and tau" (numbers). Link to Phase 5 usage.
9. **How is Qwen different from the original transformer?**
   - RMSNorm, RoPE, GQA, SwiGLU, no biases, large vocab; what each buys; I implemented all four and tested the relative-position property; Qwen3.5 specifics from its config (state honestly what is hybrid).
10. **What does Q4_K_M mean and what does quantisation cost?**
    - Super-blocks of 256, 8 sub-blocks of 32, 6-bit scales and mins, fp16 super scales: 4.5 bits per weight; "M" mixes in higher precision tensors.
    - My quantisation grid: 4-bit/block-32 val loss changed by X% vs fp32; 2-bit by Y%; decoding is bandwidth-bound so smaller files are also faster.
11. **PyTorch vs MLX; CUDA vs MPS?**
    - Eager vs lazy, unified memory, function transforms; my measured numbers: MPS vs MLX ms per attention call, Mac vs Kaggle tokens/s ratio and why it is not the FLOPS ratio.
    - Why the project keeps PyTorch as the main stack (portability, PEFT/TRL, CI).
12. **How would you debug a model that is not learning?**
    - Check initial loss = ln V, overfit one batch, target shift, mask test, LR sweep, gradient norms, compare to a reference implementation (nanoGPT / F.scaled_dot_product_attention).

--------------------------------------------------------------------------------

## Phase report template (`reports/phase4.md`)

```markdown
# Phase 4 report: How the models work inside

Date: <date>    Total hours: <n>    Commit: <hash>

## 1. Setup
- Python / torch / mlx versions: ...
- Devices: MPS (Mac), CUDA (Kaggle: <GPU name>)
- `src/rag/device.py` (from Phase 3) verified and copied; tests: pass on Mac and Ubuntu CI: yes/no
- Problems installing on 3.12 and how they were solved: ...

## 2. Tokenizer
- Vocab 4096, merges 3,839, trained on <N> MB; training time <s>
- Round-trip tests: <n> passing
- Comparison table (held-out TinyStories, one paper page): tokens/char, tokens/word, speed for mine / HF tokenizers / tiktoken gpt2
- Merge overlap with HF: <x>%
- What I learned about tokenizers tied to data: ...

## 3. Model
- Config table; parameter count 12,297,984 (assert passes)
- Parameter breakdown (embeddings / attention / MLP / norms, percent)
- Diagram (attach: hand-drawn or ASCII block diagram with shapes)

## 4. Training (Mac, MPS)
- Hyperparameters, seed
- Wall time: <h>; tokens/s at step 100 / at end (throttling: <%>); peak memory <GB>
- Final train / val loss, perplexity; baselines: uniform 8.32, unigram <x>
- Loss curve (image path)
- Sample outputs (3)

## 5. Break-it experiments (table)
| ID | Change | Prediction | Result (val loss, spread) | Explanation |
...
- Seed spread: <x>; rule: counts if > 2x spread

## 6. Mac vs Kaggle
| | Mac M5 (MPS) | Kaggle <GPU> |
- dtype, tokens/s, 5k-step time, peak memory, final val loss
- Interpretation (two reasons the ratio is not the FLOPS ratio)

## 7. Sampling
- Grid table (temperature x top-p): repetition rate, notes
- Settings I will use for RAG answer generation and why

## 8. KV cache
- Equivalence test: pass
- Speedup at 200 tokens: <x>; cache size <MB>; plot path
- Qwen KV bytes per token (from config): <x>; with/without GQA at 8,192 tokens

## 9. MLX
- Output match: <max abs diff>
- ms per iteration table: torch-MPS / MLX / torch-CPU (fwd, fwd+bwd)
- Differences I hit: ...

## 10. InfoNCE
- Tests: pass; toy recall@1 grid (B x tau)
- What I will watch for in Phase 5 (false negatives, batch size, temperature)

## 11. Qwen mapping
- Table (your GPT vs Qwen, real config values)
- Modules written: RMSNorm, RoPE, GQA, SwiGLU; tests
- Optional ablation results
- Parts of Qwen3.5 I did not implement and why

## 12. Quantisation
- Grid (bits x block): val loss, bits per weight
- Which tensors are most sensitive
- Q4_K_M explained in my words (5 lines)
- Bandwidth estimate for Qwen3.5-4B Q4_K_M

## 13. What surprised me
## 14. What I would do differently
## 15. Quiz score and weak spots
## 16. Next phase prerequisites checklist (see Handoff)
```

--------------------------------------------------------------------------------

## Definition of done

- [ ] PyTorch and MLX import and run on the GPU under Python 3.12; versions recorded in `docs/setup-mac.md`.
- [ ] `src/rag/device.py` and `tests/test_device.py` (from Phase 3) verified, pass on Mac and Ubuntu CI, and RAG coverage is still at or above 80%; MLX installed and checked.
- [ ] `llm_from_scratch/` is an independent uv project; it imports nothing from `rag` and `rag` imports nothing from it (`grep -r "import rag" llm_from_scratch/src` and `grep -r llm_from_scratch src/` are both empty).
- [ ] BPE tokenizer: tests pass, 4096 vocab trained, comparison with tiktoken and HF tokenizers recorded.
- [ ] Attention, block and GPT tests pass, including the no-leak test and the exact parameter count 12,297,984.
- [ ] Sanity script passes (initial loss about ln V; one batch overfits).
- [ ] TinyStories run finished on MPS with a loss curve, measured tokens/s, memory and wall time; samples are readable.
- [ ] Sampling (greedy, temperature, top-k, top-p) written and tested; grid table recorded.
- [ ] Break-it experiments E0-E8 run with seed spread and recorded in MLflow and `notes/breakit.md`.
- [ ] Same script ran on Kaggle (device: cuda) with no code edits; speed comparison written.
- [ ] KV cache equivalence test passes; speedup and cache size measured.
- [ ] MLX attention matches PyTorch; benchmark table recorded.
- [ ] InfoNCE written by hand, tested against `F.cross_entropy`, toy grid recorded.
- [ ] Qwen mapping table with real config values; RMSNorm, RoPE, GQA, SwiGLU tested.
- [ ] Block-wise quantiser tested; Q4_K_M explanation with the 8-weight example; quantisation grid recorded.
- [ ] Checkpoint quiz done; `reports/phase4.md` written; you can draw a transformer from memory and explain it in 2 minutes.
- [ ] `uv run ruff check` and `uv run pytest` are green in both the repo root and `llm_from_scratch/`.

--------------------------------------------------------------------------------

## Handoff

What Phase 5 (train your own retrieval models) needs from this phase:
- **`src/rag/device.py` with `get_device()`**: Phase 5 training scripts call it. The RAG project's optional `ml` group (torch, sentence-transformers) has existed since Phase 3; Phase 5 may extend it with training libraries (for example `datasets`), and the lazy import in `device.py` keeps CI light.
- **The InfoNCE loss and your understanding of it**: Phase 5 uses sentence-transformers' `MultipleNegativesRankingLoss` (or an equivalent) and you can check it against your `info_nce` on a few pairs. Carry over: temperature/scale choice, batch size and memory trade-off, false-negative risk when two questions share a gold chunk, hard negatives.
- **Kaggle workflow**: a working notebook, dataset upload, session and quota knowledge, tokens/s numbers, and the lesson about fp16 on T4 (no bf16).
- **Mac training numbers**: your measured MPS throughput and memory headroom (so Phase 5 can decide whether `bge-small` fine-tuning runs on the Mac or on Kaggle).
- **Experiment discipline**: seed spread and the 2x rule, run-naming scheme, MLflow store.
- **Qwen mapping table and KV-cache sizes**: Phase 6 needs the list of linear layers LoRA can target (`q_proj`, `k_proj`, `v_proj`, `o_proj`, gate/up/down) and the memory arithmetic for QLoRA on a free T4.
- **Quantisation understanding**: Phase 6 exports to GGUF and picks a quantisation; you now know what that choice costs.
- **Files to leave in place:** `llm_from_scratch/` (tests green), `llm_from_scratch/notes/` (tokenizer comparison, breakit, mac-vs-kaggle, kv-bench, quantization, qwen-mapping), `reports/phase4.md`, and a committed `llm_from_scratch/data/tokenizer.json` (small; allowed through the large-file hook, but check its size).
- **Decisions to carry forward:** which Python/torch/mlx versions work; Kaggle GPU type you were given; whether fp32 on MPS or bf16 autocast was used; any MPS ops that needed CPU fallback.
