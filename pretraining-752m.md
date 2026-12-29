# TinyGPT 752M pretraining proposal

29 December 2026

**Test leading-space BPE before starting the next full run.** Compare two fresh 32,768-token vocabularies on identical text, one with the current tokenizer and one with leading-space merges. Keep the 8,192-token tokenizer as a baseline. This separates the benefit of a larger vocabulary from the benefit of changing how spaces are encoded.

## Why try leading-space merges?

In [bpe.py](bpe.py), `add_corpus` learns merges inside non-whitespace strings. With the default whitespace rules, `encode` emits each space as its own token. Even a larger vocabulary cannot learn a token like `" the"` under these rules.

The current English tokenizer uses 14 tokens for the six words in `The capital of Norway is Oslo.` Five are spaces. It also splits `Norway` into `Nor` and `way`, and `Oslo` into `Os` and `lo`.

Two local samples of 200 English Wikipedia files gave similar results with `artifacts-2026-12-09/tokenizer.json`. Both came from `datasets/wikipedia-0.25gb_fineweb-edu-translated@swe-0.01gb/corpus/wikipedia`. Each sample joined the documents with newlines and counted words using Python's `str.split()`.

| Selection | Tokens | Tokens per word | Standalone spaces | Approx. words per 1,024 tokens |
|---|---:|---:|---:|---:|
| First 200 files in filesystem traversal order | 415,120 | 2.68 | 36.1% | 382 |
| First 200 files sorted by path | 2,509,762 | 2.60 | 37.8% | 393 |

These samples may overlap and do not represent the entire training mix. The percentage of spaces is **not a predicted speedup**. Only common space-prefixed strings will earn vocabulary entries, and those entries compete with other merges.

## Using leading-space BPE

Add `--bpe-leading-space` to the 32,768-token run with new tokenizer and checkpoint paths. Leave it out for the control run. See [tokenizer options](details.md) for compatibility. The flag lets BPE learn tokens like `" the"`. It preserves extra spaces and line breaks and keeps document boundaries separate.

A small local check compared two 1,024-token vocabularies with a 256-character cap and case preserved. I sampled 120 paths from the sorted English Wikipedia files above using Python's `random.Random(42).sample`, used the first 100 for merges and counted the last 20 without document markers. Both tokenizers saw held-out character counts. The default produced 36,396 tokens, including 9,882 standalone spaces. Leading-space BPE produced 28,011 tokens, including 179 standalone spaces. Neither emitted an unknown token. The **23.0% reduction** applies to this sample and vocabulary size. Repeat the comparison at 32,768 before estimating the full training time.

## Observed pretraining performance

The December 28 English model had 520,710,400 parameters, 32 layers, width 1,152, 18 heads, QK normalization and a 1,024-token context. Its corpus included roughly 30 GB of FineWeb-Edu, 15 GB of English Wikipedia, Ballast T2 and Gutenberg. It completed 537,849 updates at batch size 32, or approximately 17.62 billion target tokens. Early steady-state logs showed about 2.66 seconds per update and 12,300 tokens/s.

| Step | Validation loss | Perplexity |
|---:|---:|---:|
| 100,000 | 1.6535 | 5.23 |
| 300,000 | 1.5276 | 4.61 |
| 500,000 | 1.4716 | 4.36 |
| 537,849 | 1.4683 | 4.34 |

Source: [December 28 pretraining progress](artifacts-2026-12-28/progress.csv). Validation loss continued falling, with smaller gains toward the end. Per-token perplexity depends on tokenization. Compare different tokenizers using negative log-likelihood per UTF-8 byte on identical held-out text, with consistent document boundaries and target coverage.

## Factual recall across pretrained checkpoints

All six models ran the same 689 expanded and 39 original completion prompts with greedy decoding, 30 generated tokens and KV caching. These results measure pretrained completion behaviour. Chat quality after SFT requires a separate evaluation.

| Checkpoint | Parameters | Step | Original 39 | Expanded strict | First-answer diagnostic |
|---|---:|---:|---:|---:|---:|
| Nov 2 | 92M | 960,344 | 69.2% | 11.9% | 19.3% |
| Nov 16 | 393M | 519,000 | 84.6% | 26.1% | 32.8% |
| Nov 25 multilingual | 402M | 844,000 | 71.8% | 17.1% | 27.9% |
| Dec 9 | 520M | 354,459 | 82.1% | 27.0% | 44.6% |
| Dec 26 | 520M | 470,000 | 87.2% | 36.1% | 55.6% |
| Dec 28 | 520M | 537,849 | 92.3% | 36.6% | 57.2% |

The strict scorer accepts a bare answer or a recognized sentence form. The separate diagnostic checks the beginning of the response or the first year mentioned for history. For example, a correct year embedded in a sentence can fail strict scoring. A correct opening followed by a false explanation can pass the diagnostic. Neither score measures every claim.

The final checkpoint's first-answer results were strongest on country-to-capital recall (140/151) and history (85/121). It struggled with astronomy (4/22), literature (7/50) and atomic numbers (5/92). The final 67,849 updates gained 11 first-answer matches and three net strict matches. The December 28 run included Wikipedia and ran longer than the December 9 run, so the comparison cannot isolate Wikipedia's contribution.

Local benchmark files: [summary](artifacts-factfulness-2026-12-29-ztypT1/summary.csv), [topic breakdown](artifacts-factfulness-2026-12-29-ztypT1/by-topic.csv) and [diagnostic script](artifacts-factfulness-2026-12-29-ztypT1/diagnostic.py). These artifacts are ignored by Git.

## Proposed next run

| Setting | Proposal |
|---|---|
| Dense model | 751,648,768 parameters, verified against TinyGPT |
| Transformer | 36 layers, width 1,280, 20 heads, head width 64, QK normalization |
| Tokenizer | Fresh 32,768 vocabulary, 512 base-character cap, 200,000 unique-word cap, case preserved, full BPE sample, end-of-document token |
| Training | Context 1,024, batch 16, one epoch, shuffled windows, curriculum disabled |
| Optimizer | AdamW, betas 0.9 and 0.95, peak LR 0.0001, 3,000 warmup updates, cosine decay to 0.00001 |
| Execution | Automatic precision, whole-model compilation, fused AdamW and compiled loss |

The larger vocabulary increases output projection and loss memory. Batch 16 is a starting point. FP32 weights, gradients and AdamW moments together require about 12 GB before activations, logits, compiler buffers and other overhead.

### Decide before committing to a full epoch

- Compare the three tokenizers on the same held-out files sampled across all four sources. Record tokens per UTF-8 byte, tokens per word, unknown-token rate, standalone-space share and examples of proper names. Check the original text survives decoding wherever characters are supported.
- Benchmark the candidate at batches 8 and 16 on the training device after compilation warms up. Record peak memory, tokens/s and source bytes/s. A smaller token count can improve text throughput even if tokens/s falls.
- Recount the new training cache. Estimate training days as `target tokens / sustained tokens per second / 86400`, then budget separately for tokenizer training, cache rebuilding, compilation, validation and checkpoint writes.
- At an **unmeasured** 7,000–9,000 tokens/s, the old 17.62B-token workload would take about **22.7–29.1 days** of optimizer steps. The earlier 18–27 day estimate assumed token savings that have yet to be measured. Use the actual count and sustained throughput for planning.
- Prefer leading-space merges if they improve compression and text throughput without degrading character coverage or held-out prediction quality. Keep the December 28 checkpoint as the baseline for the same factual prompts.
