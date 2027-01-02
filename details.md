# TinyGPT

TinyGPT is a single-device PyTorch project for training a decoder-only language model on your own text. You choose the corpus, train a byte-pair encoding (BPE) tokenizer, and pretrain a transformer to predict the next token. You can then use the checkpoint to complete text, or fine-tune it on instruction/response pairs and talk to it through a local chat server.

Two files travel together. **`tokenizer.json`** maps text to token IDs. **`model.pt`** holds the weights that give those particular IDs meaning. Keep the exact tokenizer with every model derived from it, including fine-tuned and minified copies. A matching vocabulary size alone cannot establish compatibility.

[First run](#first-run) · [Corpus preparation](#corpus-preparation) · [Tokenizer](#tokenizer) · [Model architecture](#model-architecture) · [Pretraining](#pretraining) · [Monitoring and validation](#monitoring-and-validation) · [Checkpoints and resume](#checkpoints-and-resume) · [Supervised fine-tuning](#supervised-fine-tuning) · [Inference and chat](#inference-and-chat)

## First run

From the repository root, create a Python environment and install the project dependencies. The examples below use Bash.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

To try the whole workflow without a download, use two documents from this checkout as a tiny corpus. This example uses the CPU, a small model, and eager execution so you can check that everything works before spending time on a real run. Keep the same shell for the inference command.

```bash
RUN=$(mktemp -d)
mkdir "$RUN/corpus"
cp README.md details.md "$RUN/corpus/"

python main.py --rawdata "$RUN/corpus" \
  --tokenizer "$RUN/tokenizer.json" --model "$RUN/model.pt" \
  --vocab_size 256 --bpe-part 1 --lower-case false \
  --d-model 64 --n-heads 4 --num-layers 2 --context-length 64 \
  --epochs 1 --device cpu --no-compile-loss \
  --validation-fraction 0.5 --log-progress "$RUN/progress.csv"

python other/inference.py --model "$RUN/model.pt" \
  --prompt "TinyGPT" --max-new-tokens 20 --device cpu
```

The first command learns a tokenizer, holds out one document, trains on the other, and saves the checkpoint. The inference script finds `tokenizer.json` beside it. Expect this small run to exercise the pipeline, with very little data from which to learn useful completions.

For the full option lists, run `python main.py --help`, `python main.py finetune --help`, or `python main.py minify --help`. Each script under `other/` has its own entry point.

## Corpus preparation

### Download a corpus

Run `python other/download_datasets.py` to select sources, limits, and an output directory. Use **Space** to select sources, **E** to edit a limit, **F** for the full source, and **Enter** to review and confirm. Highlight Wikipedia, translated FineWeb-Edu, or Gutenberg and press **L** to select its languages. Use `--plain` for a line-based wizard.

For a repeatable multilingual Wikipedia selection, put each language and its quota on the command line. Spanish uses `es` and Swedish uses `sv`.

```bash
python other/download_datasets.py \
  --wikipedia-language en=15 --wikipedia-language es=10 --wikipedia-language sv=10 \
  --output datasets/wiki-mix
```

Limits count saved UTF-8 text in decimal GB. A source can run out before reaching its quota. `full` consumes the available source after filtering and deduplication.

| Source | What goes into the corpus |
| --- | --- |
| Wikipedia | Article text from the pinned November 2023 snapshot, including short entries and lists. `--wikipedia 5` selects up to 5 GB of English. The interactive **L** field accepts lists such as `en=10,sv=2,es=full`. |
| FineWeb-Edu | Filtered web prose. Select it in the wizard to combine it with Wikipedia or books. |
| FineWeb-Edu translated | Automatically translated FineWeb-Edu documents, selected by language. Highlight the source, press **L**, and enter quotas such as `swe=10,spa=5`. Language codes follow the [dataset card](https://huggingface.co/datasets/Helsinki-NLP/fineweb-edu-translated), including `swe` for Swedish and `spa` for Spanish. |
| Project Gutenberg | Whole books with their notices. The wizard offers multiple catalog languages and one shared quota. The final book can take the download over that target. |
| OpenBallast T2 | OpenStax textbook passages, including short definitions and examples. Use `--ballast-t2 full` or give a GB limit. The manifest records passage IDs and source information. |
| Dolly and Alpaca variants | One formatted instruction/response example per file. These can be mixed or used individually for [supervised fine-tuning](#supervised-fine-tuning). |

The downloader writes training documents under `corpus/` and source revisions, hashes, URLs, and actual sizes under `metadata/`. It drops exact duplicates across selected sources. Keep the metadata for attribution and consult the recorded dataset cards for the terms of each source.

Select translations directly with `python other/download_datasets.py --fineweb-edu-translated-language swe=10 --fineweb-edu-translated-language spa=5 --output datasets/translated`. Each language has its own cap and corpus directory. The language-specific documents retain their original metadata and the Hub revision is recorded for resume. TUI source totals sum the selected language limits. A `full` language leaves that part of the total unbounded.

A completed download includes `training_data.json` and a `train.sh` launcher. To continue an interrupted download, run `python other/download_datasets.py --resume datasets/wiki-mix`. Resume verifies the saved manifest, file sizes, and hashes. Keep a downloader-managed corpus intact if you plan to resume it.

### Bring your own files

Point `--rawdata` at the root to scan. Both tokenizer training and pretraining use the same recursive file selection. The repository's [default corpus config](training_data.json) includes text, Markdown, and several source-code suffixes. For a cloned repository, a custom `--data-config` like this one selects prose and C sources.

```json
{
  "suffixes": [".txt", ".md", ".c", ".h"],
  "exclude_dirs": [".git", "venv", "build"],
  "exclude_files": ["drafts/unfinished.md"]
}
```

File exclusions are exact paths relative to the corpus root. `exclude_files_from` accepts a list of filenames containing one exclusion per line. Those list filenames resolve relative to the config. Blank lines and `#` comments are ignored. Readers skip symlinks, decode text as UTF-8 with replacement, reject NUL-containing data, and omit words longer than 4,096 characters. Use `--lower-case false` to preserve case in prose or code.

### Inspect and clean the data

Use the character audit to find files that may need review before training. The default `english` policy accepts Latin letters, combining marks, and common English typography. `--policy ascii` applies a narrower character set. Use the excerpts to judge whether the flagged characters belong in your corpus.

```bash
python other/audit_corpus.py datasets/wiki-mix --output audits/wiki-mix
python other/audit_corpus.py --from-report audits/wiki-mix --exclude-above 1
```

Review `files.csv` for per-file percentages, `flagged-files.jsonl` for excerpts, `characters.csv` for character counts, and `summary.json` for estimated whole-file removal sizes by source. The second command selects files with **more than 1%** outside-policy characters. Edit `exclusions-gt-1/excluded-files.txt` and pass the adjacent `training_data.json` to the trainer to apply that selection before the validation split and tokenizer scan.

To strip Gutenberg front and back matter, run `python other/trim_gutenberg.py --gutenberg-folder path/to/books --dry-run`. On a working copy, omit `--dry-run` to keep the text between the first start marker and its following end marker and remove leading blank lines. The tool skips missing markers and empty bodies. Keep the original notices and attribution with your source copy.

### Other dataset builders

| Script under `other/` | When to use it |
| --- | --- |
| `prepare_wikipedia_dataset.py` | Build a filtered English Wikipedia subset. Defaults to 256 MiB in `wikipedia-downloaded-data`. Use `--max-mib` or `--max-files` to change the size. This builder removes recognizable code, markup, short fragments, and duplicates. |
| `prepare_wikipedia_fineweb_dataset.py` | Combine the verified Wikipedia subset with up to 1 GiB of filtered FineWeb-Edu from `sample-10BT`. Set `--wikipedia-dir`, `--wikipedia-mib`, or `--fineweb-mib` as needed. The launcher in `wikipedia-fineweb-data` defaults to a 512-wide, eight-layer model. |
| `prepare_books_and_code_dataset.py` | Build a corpus of books, Rust and C/C++ repositories, and Linux. It records revisions and licenses and offers `--fresh-downloads`. Requires Git. |
| `gutenberg_top10.py` | Download a small collection from Gutenberg's popular titles. Use `--top50` for a larger collection. |

The Wikipedia/FineWeb builder has its own recovery options. `--resume` verifies the manifest and continues collection. `--finalize-existing` verifies the files and prepares a launcher from the text already collected, even if the download fell short of the target. For an older partial build, `--fineweb-revision COMMIT` supplies its known source revision.

## Tokenizer

BPE starts with individual characters and learns merges for frequent adjacent symbols. The resulting vocabulary determines which strings can be represented by a single token. New tokenizers preserve spaces, tabs, blank lines, and line endings. An existing `--tokenizer` file is loaded with its saved encoding rules. Choose fresh tokenizer **and model** paths when changing the vocabulary.

| Setting | Effect when training a new tokenizer |
| --- | --- |
| `--vocab_size` | Target number of vocabulary entries, including base characters, reserved symbols, and learned merges. |
| `--bpe-leading-space` | Allow one ASCII space before a word to merge with it, for example `" the"`. Off by default. Extra spaces, tabs, line breaks, and trailing spaces stay separate. The setting is saved in the tokenizer JSON and used automatically for pretraining, fine-tuning, and inference. |
| `--bpe-part` | Fraction of training text chunks used for merge statistics. Files are shuffled before traversal, then the first fraction of chunks is used. All selected text is scanned for character coverage, including held-out files when validation is enabled. |
| `--bpe-max-words` | Cap on distinct words retained for merge learning. The default is 100,000. This bounds the word table even when the corpus is much larger. |
| `--bpe-alphabet-policy` | `limit` (default) maps rare characters to `<unk>` when the base alphabet would fill the vocabulary. The automatic cap reserves roughly half the vocabulary for merges. `expand` grows the vocabulary on overflow and `error` stops training. |
| `--bpe-max-chars` and `--bpe-keep-chars` | Set a specific base-alphabet cap and guarantee characters within it. Reserved symbols also consume slots. Characters mapped to `<unk>` lose their original spelling. |

To try leading-space merges, add `--bpe-leading-space` to a new run with fresh `--tokenizer` and `--model` paths. The flag rejects an existing tokenizer without the setting. Older tokenizer files retain their original encoding. The token cache fingerprint includes the mode, so switching modes rebuilds the training cache. Each document is encoded independently, including when a space falls at a read boundary. The end-of-document ID stays separate.

For English, Swedish, and Spanish together, one example is `--vocab_size 16384 --lower-case false --bpe-max-chars 256 --bpe-keep-chars 'åäöÅÄÖáéíóúüñ¿¡ÁÉÍÓÚÜÑ'`. Character selection affects new tokenizers only. `--bpe-part` controls the tokenizer sample. The model trains on every complete training window.

## Model architecture

TinyGPT is a causal transformer. It adds learned position embeddings to token embeddings, passes them through a stack of attention and feed-forward blocks, and projects the result back into the vocabulary using the token embedding weights. During pretraining, the target at each position is the following token.

| Option | What it controls |
| --- | --- |
| `--context-length` | Maximum input window, measured in tokenizer tokens. |
| `--d-model`, `--num-layers`, `--n-heads` | Hidden width, depth, and number of attention heads. Width must be divisible by head count. |
| `--qk-norm` | Applies learned RMS normalization to queries and keys within each head. Statistics use FP32 and the result uses the attention dtype. |
| `--moe --num-experts 4 --moe-top-k 2 --moe-aux-loss-weight 0.01` | Replaces each dense feed-forward block with routed experts. Each token goes to its selected experts. The optimizer objective includes a load-balancing term. The reported loss measures token prediction. |

Dense blocks are the default. MoE adds expert parameters and optimizer state even though each token uses only a subset. Expert dispatch runs eagerly on one device. Q/K normalization and MoE are architecture choices for a **fresh model**. On resume and inference, saved checkpoint settings take precedence. The implementation is in [tinygpt.py](tinygpt.py).

## Pretraining

For a prepared dataset, use its launcher. It supplies the corpus root, config, tokenizer and checkpoint paths, and a baseline training configuration. Append options to override those defaults. This example uses the `datasets/wiki-mix` download from above and gives the run its own artifacts directory.

```bash
RUN=runs/wiki-mix
mkdir -p "$RUN"
bash datasets/wiki-mix/train.sh \
  --tokenizer "$RUN/tokenizer.json" --model "$RUN/model.pt" \
  --log-progress "$RUN/progress.csv" \
  --monitor-layer-norms "$RUN/layer-norms.csv" --monitor-layer-norms-every 100 \
  --vocab_size 16384 --lower-case false --bpe-max-chars 256 \
  --bpe-keep-chars 'åäöÅÄÖáéíóúüñ¿¡ÁÉÍÓÚÜÑ' \
  --d-model 768 --n-heads 12 --num-layers 16 --context-length 512 \
  --batch-size 16 --epochs 1 --qk-norm \
  --lr 0.0001 --beta1 0.9 --beta2 0.95 --lr-schedule cosine \
  --validation-fraction 0.05 --validation-every-steps 1000 \
  --validation-batches 50 --save-every-steps 1000
```

For a custom corpus, invoke `python main.py` with `--rawdata`, `--data-config`, and your chosen training options directly. A new tokenizer first counts chunks and learns merges. The reader then packs tokens into windows of `context_length + 1` and uses shifted inputs and targets. Each epoch shuffles all complete training windows and visits each once. At batch 16 and context 512, a full optimizer update has 8,192 target tokens.

New tokenizers trained by `main.py` reserve the final vocabulary ID for `<|endoftext|>`. Pretraining and validation append it once per file that produces tokens, after all text chunks. Ordinary text containing the marker stays ordinary text. The model learns the separator and can still attend across it within a packed window. Generation stops on the special ID. Fine-tuning uses its own response end marker.

Existing tokenizers retain their original packing. For a fresh run, you can reuse an existing tokenizer's merges by creating a separate copy with one additional ID.

```bash
python other/add_eod.py tokenizers/fineweb-wiki-english.json tokenizers/fineweb-wiki-english-eod.json
```

For an 8,192-token source, use the new path with `--vocab_size 8193` and a fresh model path. The reader rebuilds token caches when switching tokenizers. Keep the original tokenizer for existing checkpoints, including resumed runs.

### Curriculum learning

Add `--curriculum "$PWD/curriculum.example.json"` to a fresh pretraining command. Copy the example and edit it to match your corpus.

```json
[
  {"at": "0%",  "add": ["fineweb-edu", "ballast-t2"]},
  {"at": "30%", "add": ["wikipedia@en"]},
  {"at": "60%", "add": ["gutenberg"]}
]
```

Each `at` is a percentage of the first epoch's optimizer updates, rounded down, or an integer count of completed updates. For example, `"at": 10000` makes the group eligible for update 10,001. Start at zero and use strictly increasing release times. Startup prints the resolved schedule.

For datasets prepared by `other/download_datasets.py`, set `DATASET` to the directory containing `train.sh`. List the names you can use in `add` with

```bash
ls -1 "$DATASET/corpus/"
```

Use the exact names shown, including language suffixes. For example, `wikipedia@sv` and `fineweb-edu-translated@swe` can join at different stages. If the downloader created `wikipedia/`, use `"wikipedia"`. Omit the `corpus/` prefix and the download size.

Paths are relative to the corpus root. A directory includes its descendants. A more specific path such as `books/advanced.txt` overrides a broader directory. Every training file must be covered and every selector must match training files after exclusions and the validation split. Validation stays fixed across stages. Tokenizer preparation and caching still see all training groups up front.

At each release the trainer shuffles the new windows together with all unused eligible windows. A window crossing groups waits for the later group. Each complete window runs once per epoch. If a group would run out too soon, startup reports how early to open the next one. Later epochs shuffle the whole corpus together. Release times control eligibility, with no guaranteed proportion per batch.

Resume with the same schedule, batch size, tokenizer and unchanged training files in the same location. Curriculum checkpoints reconstruct the shuffle and skip completed updates within the epoch. The first curriculum run rebuilds the training cache in the usual location. Changing only release times for a fresh run reuses that cache.

### Token caches

The reader streams four-byte token IDs to disk and opens the cache as a read-only memory map. The OS can reclaim cached pages under memory pressure. Shuffle indices and gathered batches use RAM. Training and validation have separate caches when a split is enabled. Changes to file selection, paths, sizes, modification times, or tokenizer settings trigger a rebuild. Verbose startup reports scanning, tokenizer preparation, and cache progress.

### Count tokens from a previous run

```bash
python other/count_tokens.py datasets/wiki-mix --context-length 512
```

This reads the training cache's byte size and checks it against its metadata when available. The total is the saved snapshot, so the command takes the same fast path even if the corpus has since changed. With a held-out split it uses `corpus_train_tokens.bin` and excludes validation. For an unsplit run it uses `corpus_tokens.bin`. If both exist, pass the desired `.bin` path directly. The optional context length also reports complete windows and predicted target tokens per epoch.

For a fresh count, or if the cache is missing, pass the exact saved tokenizer and the original corpus options:

```bash
python other/count_tokens.py datasets/wiki-mix --tokenizer "$RUN/tokenizer.json" \
  --lower-case false --validation-fraction 0.05 --validation-seed 42 --context-length 512
```

Recounting streams the selected training files on CPU. It uses a prepared corpus's adjacent `training_data.json` when available. Supply `--data-config` if your run overrode it. The recount defaults to no validation split and lowercasing, matching direct `main.py` pretraining. Both modes leave the corpus, caches, and checkpoints untouched.

### Optimizer and learning rate

AdamW defaults to a constant learning rate of `0.0003` and betas of `0.9` and `0.999` on a new run. Set `--beta1` and `--beta2` independently. With `--lr-schedule cosine`, `--lr` is the peak. The rate rises linearly over `--warmup-steps` updates, then decays to `--min-lr-ratio` times the peak (default `0.1`).

The default warmup is 10% of planned updates, capped at 1,000. Set `--warmup-steps 0` to start at the peak. `--lr-decay-steps` sets the total schedule length **including warmup**. Otherwise the trainer derives it from epochs, windows, and batch size. Once reached, the floor holds for subsequent updates.

### Device, precision, and compilation

The trainer automatically selects CUDA, then MPS, then CPU according to availability. Use `--device` to choose explicitly. Pretraining `--precision auto` uses BF16 autocast on CUDA devices with native BF16 support and FP32 elsewhere. `--precision bfloat16` requires that support. `--precision float32` selects FP32 execution. Checkpoint weights and optimizer moments use FP32.

| Pretraining setting | Behavior |
| --- | --- |
| Fused AdamW | Enabled on CUDA. `--no-fused-adamw` selects standard AdamW, including when resuming. |
| Compiled training loss | The training forward pass and cross-entropy compile together by default. `--no-compile-loss` uses the eager loss. |
| `--compile-model` | Also compiles the model for validation. Combined with `--no-compile-loss`, the model compiles and cross-entropy runs eagerly. |
| `--compile-qk-norm` | Compiles Q/K normalization on a QK-normalized model. For Q/K-only pretraining compilation, add `--no-compile-loss` and omit `--compile-model`. |

For fully eager pretraining, use `--no-compile-loss` and omit both optional compilation flags. Compilation needs a working PyTorch/Inductor toolchain. Initial calls and new batch shapes can incur compilation time. Compare steady-state throughput after warmup. To measure Q/K normalization in isolation, run `python other/benchmark_qk_norm.py` on the training GPU.

## Monitoring and validation

Pretraining prints the step, percentage of the current epoch, cumulative mean training loss, and learning rate. The ten-step throughput figure includes transfers, forward pass, backward pass, and optimizer work. Batch preparation, validation, progress CSV writes, and checkpoint writes take additional wall time.

`--validation-fraction 0.05` holds out 5% of **files** before model training. With the default `--validation-seed 42`, each evaluation uses the same sample of held-out windows. Validation loss is the mean cross-entropy over target tokens. Perplexity is `exp(validation_loss)`. Compare checkpoints using the same tokenizer and evaluation sample. These measures track next-token prediction. Use task prompts to assess factual recall or instruction following.

| Output from the pretraining example | What to read |
| --- | --- |
| `progress.csv` | One row per update with batch loss, epoch mean loss, latest validation loss, learning rate used, and gradient norm before clipping. The validation value carries forward between evaluations. |
| `progress.csv.validation.csv` | One row per evaluation with global step, validation loss, perplexity, and token count. |
| `layer-norms.csv` | Per-block parameter and gradient L2 norms. `--monitor-layer-norms-every` controls sampling by global step (default 1 when monitoring is enabled). |
| `layer-norms.csv.parameters.csv` | At the same interval, norms for embeddings, final LayerNorm, and individual parameters in the first three blocks. Measurements precede clipping and the optimizer update. |

Direct `main.py` pretraining defaults to validation disabled. When enabled, it evaluates before the first update, every 1,000 steps, and at epoch end. `--validation-every-steps 0` keeps just the initial and epoch-end checks. `--validation-batches` bounds the cost per check. Enabling a split late can hold out files that a checkpoint has already seen.

```bash
tail -f "$RUN/progress.csv"
```

The plotting script accepts either progress CSV or a norms CSV. These commands save one image for each.

```bash
python other/plot_progress.py --input "$RUN/progress.csv" --output "$RUN/training.png"
python other/plot_progress.py --input "$RUN/progress.csv.validation.csv" --output "$RUN/validation.png"
python other/plot_progress.py --norms "$RUN/layer-norms.csv" \
  --series 0 --series 5 --log-gradients --output "$RUN/norms.png"
```

Omit `--output` for an interactive plot. For a named tensor, pass the `.parameters.csv` file to `--norms` and select, for example, `--series E`. Use separate log paths for separate runs. Compatible older progress headers are upgraded on append, leaving unknown historical values blank.

## Checkpoints and resume

Pretraining saves to `--model` every 1,000 optimizer updates and at each epoch end. `--save-every-steps N` changes the interval. Set it to `0` for epoch-end saves only. Each successful save atomically replaces the previous file. Copy a checkpoint to a separate path when you want to retain a particular step for evaluation.

To continue a run, launch pretraining with the same model, tokenizer, and corpus. A full checkpoint restores weights, architecture, optimizer moments, update counters, and any saved learning-rate schedule. Without a curriculum, a mid-epoch checkpoint restarts that epoch with a fresh shuffle. Some windows can be seen again. Checkpoint step counters and schedule position continue from the save.

On resume, omitted learning-rate and beta options retain their saved values. An explicit `--lr` overrides the constant rate or the peak of a cosine schedule. Launcher defaults count as explicit arguments. A saved cosine schedule retains its original length even if batch size or epochs change. `--lr-decay-steps` overrides the total from the original schedule start. Enabling cosine on a constant-rate checkpoint starts a schedule at its saved global step. Switching to `--lr-schedule constant` returns to the latest optimizer rate unless you also set `--lr`.

Use `minify` to export a smaller checkpoint for inference or fine-tuning. Choose a new output path.

```bash
python main.py minify --model "$RUN/model.pt" --output "$RUN/model-inference.pt"
```

The export keeps the original weight precision, model config, progress metadata, and saved response marker. It strips the AdamW state and learning-rate schedule. Keep the full checkpoint for continuing the original pretraining run, and the matching tokenizer for both files.

## Supervised fine-tuning

Pretraining learns continuations across the whole text. Supervised fine-tuning (SFT) starts from a pretrained checkpoint and teaches it to produce the response to a given instruction. **Only the answer and its end marker contribute to the loss.** The prompt supplies the context needed to predict them. Use the pretrained model's exact whitespace-preserving tokenizer.

The downloader normalizes Dolly and Alpaca records into one text file per example. Alpaca's `input` becomes optional context, `instruction` becomes the question or task, and `output` becomes the response. Here is a complete example with context.

```text
### Context
The library closes at six on Fridays.

### Instruction
When does the library close on Friday?

### Response
At six.
```

Omit the context section for a standalone instruction. The reader also accepts older instruction-first files and places their context first. Long responses are windowed so each answer token is trained once. The trainer appends `\n\n### End Response\n` and saves the marker in the checkpoint. `--response-end-marker` selects another nonempty string the tokenizer can represent exactly.

Download one of `--alpaca`, `--dolly-alpaca`, `--alpaca-gpt4`, `--alpaca-cleaned`, or `--gpt4-llm-cleaned`, or combine them. The wizard also offers the original Dolly 15k. This example fine-tunes the base model from the pretraining section using two sources.

```bash
python other/download_datasets.py --alpaca-gpt4 full --alpaca-cleaned full \
  --output datasets/instructions

python main.py finetune --data datasets/instructions/corpus \
  --base-model "$RUN/model.pt" --tokenizer "$RUN/tokenizer.json" \
  --output "$RUN/instruct.pt" --epochs 3 --batch-size 2 --lr 0.00002 \
  --validation-every-steps 500 --save-every-steps 500
```

`--data` is scanned recursively, so you can point it at one source subdirectory or a corpus containing only formatted examples. Use `main.py finetune` for response-only training. A dataset's `train.sh` performs ordinary next-token pretraining even when its files contain instructions.

Fine-tuning requires a new output path, creates a fresh AdamW optimizer, holds out 5% of examples by default, and counts training windows up front. Epoch completion and throughput appear every 100 steps and at epoch end. Throughput counts input positions, including prompt and padding. To compile fine-tuning, pass `--compile-model` or, on a QK-normalized checkpoint, `--compile-qk-norm`.

By default, fine-tuning validates and saves at epoch end. The interval flags in the example add checks and saves every 500 optimizer steps. Progress goes to `<output>.progress.csv` and evaluations to `<output>.progress.csv.validation.csv`. `--log-progress` chooses another base log path. Logs append, but step and epoch numbering start over for each new fine-tuning run. An intermediate checkpoint can serve as the base for another run with a fresh optimizer.

## Verifiable questions and SFT evaluation

Build the English RLVR dataset offline from the repository root with Python 3.

```bash
python other/generate_rlvr_dataset.py
```

The default output is `datasets/rlvr-expanded-knowledge-natural-v3/` with 13,831 training, 1,351 validation and 1,242 test questions. The bare command includes the expanded mix, the knowledge bank and conversational scoring. Generated datasets are ignored by Git. Run the same command on the training machine to recreate the splits. Running the same command again checks the seed, split sizes, task counts and answer keys, then reuses the files without rewriting them. For different settings or an incomplete dataset, choose a new destination.

```bash
python other/generate_rlvr_dataset.py --no-natural --output datasets/rlvr-small \
  --train 5000 --validation 500 --test 500 --seed 42
```

Use `--no-natural` alone to generate the synthetic mix in `datasets/rlvr-v2/`. Custom split counts also select this mode automatically. The counts specify synthetic questions. The generator adds 91 factual training questions and 29 each for validation and test. The original synthetic defaults produce 100,091 rows in `train.jsonl`, 1,029 in `validation.jsonl` and 1,029 in `test.jsonl`. See `manifest.json` for the seed and task counts. Keep the seed and validation and test sizes fixed when increasing the training size. Use validation for development and reserve test for final comparisons.

Synthetic tasks cover arithmetic, age ordering, reading comprehension with missing information, sorting into JSON, DNA complements and constant-speed distance calculations. The small factual set draws on [European capitals](https://www.nationsonline.org/oneworld/capitals_europe.htm), [US statehood dates](https://www.50states.com/statehood.htm) and [NIST atomic numbers](https://physics.nist.gov/PhysRefData/XrayMassCoef/tab1.html). Categories share templates across splits. The generator keeps each fact and each generated problem in one split. Pretraining and earlier SFT corpora may already contain the facts.

Each JSONL line contains one question. For example,

```json
{"id":"example","task":"geography","context":"","instruction":"What is the capital of Norway? Reply only with the city name.","answers":["Oslo"],"verifier":"exact"}
```

In `rlvr.py`, `prompt_for(row)` formats the optional context and instruction with the TinyGPT SFT headings. The verifier and answer key stay out of the prompt. After generation strips the stop marker, `reward(row, response)` returns 0 or 1 for the complete trimmed response. The verifiers check case-insensitive exact answers, case-sensitive literals, integers or ordered JSON arrays of integers. Exact and integer checks ignore trailing periods, exclamation marks and question marks. Internal punctuation remains significant. Literal and JSON checks retain their original rules. A correct answer embedded in an explanation fails a short-answer check. These files are for scoring generated answers. The existing `main.py finetune` loader expects its usual supervised text files.

### Factual recall

Use the offline facts-only collection to measure what an SFT model can recall without a supplied passage. It contains 414 questions spanning world capitals, historical events and statehood dates, authors and atomic numbers. The extra questions and source references live in [other/rlvr_facts.txt](other/rlvr_facts.txt). The collection does not require the original Wikipedia corpus. It cannot establish which facts the model saw during pretraining.

```bash
python other/generate_rlvr_dataset.py --facts-only --no-natural
python other/benchmark_rlvr.py --model "$SFT_MODEL" --tokenizer "$TOKENIZER" \
  --data datasets/rlvr-facts/validation.jsonl --attempts 8 --max-new-tokens 64 \
  --log fact-rollouts.jsonl
```

This creates a separate directory with 226 training, 107 validation and 81 test questions. Each split cycles through topics until each topic runs out. With the same seed, questions shared with the mixed dataset retain their split. Add `--task geography --task history` to benchmark those two topics alone. The fixed factual set does not use synthetic count options.

### Expanded RLVR training

Run this on the training machine to create a separate collection.

```bash
python other/generate_rlvr_dataset.py --expanded --no-natural
```

With the default seed 42, `datasets/rlvr-expanded-v2/` contains 2,399 training, 559 validation and 456 test questions. It retains the original facts in their existing splits. Each fact gets a correct and incorrect candidate to judge. Paired questions require both answers in order, separated by a semicolon. Geography adds reverse lookups. Chemistry adds element names and case-sensitive symbols from the [NIST element table](https://physics.nist.gov/PhysRefData/XrayMassCoef/tab1.html). Variations of the same fact stay together, so question counts exceed the number of independent facts.

The remaining tasks cover small integer calculations, unit conversions, reading with missing information and checking a question's premise against a race result. `Unknown` means the passage lacks the requested information. `None` means the passage explicitly establishes that the person won no medal. These tasks use the existing short-answer verifiers.

In the training example below, use `--data datasets/rlvr-expanded-v2/train.jsonl` and `--validation-data datasets/rlvr-expanded-v2/validation.jsonl`. A first pass with `--epochs 1 --validation-every-steps 0` validates at epoch end. At batch size 2 that is 1,200 rollout batches. Only batches with mixed rewards produce updates. Check per-task mixed rates in the rollout log before spending more compute. For comparisons with the December run, keep seed 42 and score both checkpoints on the original `datasets/rlvr-facts/test.jsonl` separately. The expanded test includes these same facts.

### Offline RLVR knowledge bank

[other/rlvr_knowledge.tsv](other/rlvr_knowledge.tsv) contains 7,347 additional subject–answer records. Each produces one question. Alternative spellings count as accepted answers to that same question. The generator needs only the repository files and Python.

To reproduce the original combination of the bank and expanded training mix with strict scoring, run

```bash
python other/generate_rlvr_dataset.py --expanded --knowledge --no-natural
DATA=datasets/rlvr-expanded-knowledge-v3
```

Use `--data "$DATA/train.jsonl" --validation-data "$DATA/validation.jsonl"` with `main.py rlvr`. With batch size 2, one epoch takes 4,512 rollout batches. For a first run, `--validation-every-steps 0` avoids evaluating 920 questions every 50 batches. To estimate the share of questions that yield a learning signal, sample the validation file with `other/benchmark_rlvr.py --data "$DATA/validation.jsonl" --limit 100 --attempts 8` and your model and tokenizer options. If all samples for a question are wrong, that group provides no relative reward signal. Reserve the test file for final evaluation.

| Generator flags with `--no-natural` | Directory under `datasets/` | Train | Validation | Test |
|---|---|---:|---:|---:|
| `--knowledge` | `rlvr-knowledge-v3` | 6,625 | 361 | 361 |
| `--facts-only --knowledge` | `rlvr-facts-knowledge-v3` | 6,851 | 468 | 442 |
| `--expanded --knowledge` | `rlvr-expanded-knowledge-v3` | 9,024 | 920 | 817 |

Keep the seed fixed across runs. With the default seed 42, all three modes assign the same bank records to the same splits. The bank uses approximately 90/5/5 by topic. The previous collections retain their original assignments. For a direct comparison with December, evaluate the original 81 facts separately. Avoid adding scores from overlapping collections. The manifest records a SHA-256 digest of the TSV. After changing the bank, generate into a new directory.

#### Science and everyday knowledge

The v3 knowledge bank adds 232 hand-written questions with local IDs such as `local:measurement:001`. These IDs identify rows in the TSV. The new questions have no external source links. Natural mode adds paired questions and accepts recorded aliases and sentence forms such as “A barometer measures air pressure.” Tool and occupation questions can have other reasonable answers that the verifier misses.

| Tasks | Facts |
|---|---:|
| `life_science`, `earth_science`, `physical_science`, `space` | 96 |
| `measurement`, `tools`, `kitchen` | 64 |
| `occupations`, `young_animals`, `everyday` | 72 |

Use repeated benchmark flags such as `--task physical_science --task earth_science` to select topics. At seed 42 each new topic has one validation and one test fact, so individual topic scores are too small for reliable comparisons. Existing bank facts keep their split assignments. Pairings can change when generating v3. Use the same evaluation file for both checkpoints.

#### Sources and limitations

The original 7,115 records were filtered automatically and spot-checked. The loader rejects repeated source IDs, repeated normalized subjects, and invalid answer keys. It leaves `source_id` and `relation` in the JSONL for inspection. Only the instruction and optional context enter the prompt.

| Task | Records | How to look up a record |
|---|---:|---|
| `cities` | 1,704 | [Natural Earth populated places](https://www.naturalearthdata.com/downloads/10m-cultural-vectors/10m-populated-places/), `ne:` followed by `ne_id`. City and country names use the populated places table. [World Cities](https://github.com/datasets/world-cities) helped filter names found in multiple countries. |
| `books` | 1,497 | [Project Gutenberg catalog](https://www.gutenberg.org/ebooks/offline_catalogs.html), `pg:` followed by the ebook number. English texts with one credited author, capped at 12 titles per author. |
| `art` | 1,376 | [MoMA collection data](https://github.com/MuseumofModernArt/collection), `moma:` followed by the artwork ObjectID. Painting titles and credited artists. |
| `battles` | 1,277 | Wikidata point in time (P585), using the year for a named battle. |
| `science` | 639 | Wikidata award received (P166), checked against the [Nobel Prize API](https://api.nobelprize.org/2.1/laureates?limit=1500) through 2024. Physics, chemistry and physiology or medicine. |
| `technology` | 247 | Wikidata developer (P178) for operating systems and designer (P287) for programming languages. |
| `general` | 243 | Wikidata directors (P57) for films and developers (P178) for games, with release year (P577) to distinguish titles. |
| `astronomy` | 132 | Wikidata constellation (P59) for names selected from the [HYG star catalog](https://github.com/astronexus/HYG-Database). |

IDs beginning with `Q` refer to [Wikidata](https://www.wikidata.org/wiki/Wikidata:Licensing). For example, `Q937` links to [Albert Einstein](https://www.wikidata.org/wiki/Q937). The data came from the [query service](https://query.wikidata.org/). The bank uses one selected relationship per subject. Records were filtered for ambiguous names, multiple values, unsupported characters and overlap with earlier questions. These checks cannot eliminate all ambiguity. Cities can share names, historical events can recur, and a single credited developer may represent a larger team. Strict scoring can reject valid aliases. Review unexpected answers against the source before treating a reward as evidence of factual error. Results are weighted toward cities, books, paintings and battles.

### Conversational RLVR prompts and paired answers

Use the following command for varied wording, sentence verification and more two-part instructions.

```bash
python other/generate_rlvr_dataset.py
DATA=datasets/rlvr-expanded-knowledge-natural-v3
```

Conversational wording, sentence scoring and extra paired questions are enabled by default for all fixed collections. For example, `--facts-only` writes to `datasets/rlvr-facts-natural/`. Use `--facts-only --no-natural` to recreate the original benchmark. The explicit `--natural` flag remains supported. When moving the generator to another machine, include `rlvr.py`, `chat_app/prompt.py`, `other/rlvr_dialogues.py`, `other/rlvr_natural.py`, both fact files and the generator. The files under `datasets/` are generated locally.

With seed 42 the full mix contains 13,831 training questions, 1,351 validation questions and 1,242 test questions. There are 1,921 two-part training instructions plus 500 chat follow-ups that ask for two details. Questions are phrased using seeded templates after the original facts have been assigned to splits. Paired questions combine facts from the same split or ask for two details from a single passage. Only 56 training prompts still say “Reply only”, for case-sensitive chemical symbols.

- The `sentence` verifier accepts a bare answer, an allowed alias or a complete statement matching a subject-specific form. For Norway, “Oslo”, “Oslo is the capital of Norway.” and “The capital of Norway is Oslo.” can all score 1. “Oslo or Bergen” and “Oslo. Actually, Bergen.” score 0. The scorer also checks alternative phrasings of the same claim, including “William Shakespeare wrote the book Hamlet.” and “The author of Hamlet is William Shakespeare.” These checks work on previously generated natural files. A year-only key can verify the event and year but cannot confirm a specific month or day, so the scorer rejects those extra details.
- The `pair` verifier requires both answers in the requested order. It accepts forms such as “Oslo and Paris”, “Oslo, Paris”, two recognized sentences or a numbered list. Missing, reversed or additional answers score 0. Existing semicolon exercises keep their explicit formatting requirement.
- The verifier uses whole-response matching. It can reject valid paraphrases outside its templates. No model judges free-form explanations. The `forms`, `parts`, answers and source IDs stay outside the prompt.

#### Multi-turn chat and reading comprehension

The default dataset includes 3,000 training conversations, 300 validation conversations and 300 test conversations. Each example supplies two to four previous exchanges in the chat app's `### Context` format. The final instruction uses the same friendly introduction as the server. GRPO scores only the new response. Six equally sized groups cover preferences, corrections, previous assistant suggestions, missing details, personal relationships and two-part recall. Each history has a companion example with the same final question and a different correct answer. The generator keeps both versions in one split. Use `--task conversation` to benchmark these questions separately. Each rollout records its `scenario`.

Reading questions pair an answerable scene with a second scene where the requested fact belongs to someone else. The question, word counts and target name frequency stay the same. In the race examples the order of the four results is shuffled. The versioned directories keep previous files intact. Choose a new `--output` path if a custom directory contains an older context version. The original factual benchmark remains available via `--facts-only --no-natural`.

Use `--data "$DATA/train.jsonl" --validation-data "$DATA/validation.jsonl"` for training. A 64-token budget fits the canonical short answers plus the December stop marker. Allow 128 tokens when testing longer two-sentence responses. Compare checkpoints on identical files and generation settings. Scores from the older strict benchmark and the conversational benchmark measure different behavior.

### Check an SFT model before RL

Set `SFT_MODEL` and `TOKENIZER` to the checkpoint and matching tokenizer paths. Try a short validation run first.

```bash
python other/benchmark_rlvr.py --model "$SFT_MODEL" --tokenizer "$TOKENIZER" \
  --data datasets/rlvr-expanded-knowledge-natural-v3/validation.jsonl \
  --limit 20 --attempts 4 --max-new-tokens 64 --log validation-rollouts.jsonl
```

Remove `--limit` to score the full validation file. Use `--task reading --task unanswerable` to focus on context use, or `--data datasets/rlvr-expanded-knowledge-natural-v3/test.jsonl` for final testing. Logs require a new path and record responses and rewards after each question. Sampling uses the KV cache by default. Keep the sampling settings fixed across checkpoints.

Pass@1 estimates single-sample accuracy across all draws. Pass@K measures the fraction of questions with at least one success in K attempts. Mixed groups contain both successes and failures and can provide a group-relative reward signal. Check per-task results because synthetic tasks dominate the overall average. Inspect the responses for truncation and format failures before interpreting a low score. This command evaluates a checkpoint without updating its weights.

### Train with GRPO

Run `python main.py rlvr --help` for all options. Start from an SFT checkpoint that stores its response end marker. The following example uses the facts-only questions generated above and writes into a fresh directory.

```bash
RUN=$(mktemp -d "$PWD/artifacts-rlvr-$(date +%F)-XXXXXX")
python main.py rlvr \
  --base-model "$SFT_MODEL" --tokenizer "$TOKENIZER" \
  --data datasets/rlvr-facts/train.jsonl \
  --validation-data datasets/rlvr-facts/validation.jsonl \
  --output "$RUN/model.pt" --log-progress "$RUN/progress.csv" \
  --log-rollouts "$RUN/rollouts.jsonl" \
  --group-size 8 --batch-size 2 --max-new-tokens 64 --temperature 0.8 \
  --lr 1e-6 --epochs 3 --save-every-steps 100 --validation-every-steps 50
```

Each batch contains two questions in this example. For each question, the trainer samples eight responses and standardizes their binary rewards using the group mean and population standard deviation. Only groups with both correct and incorrect answers contribute gradients. If the entire batch has uniform groups, AdamW skips the update. Watch **Updates** and **Mixed** early in training. If updates stay at zero, try easier questions or additional short-answer SFT before spending more compute.

Sampling uses the full vocabulary and the KV cache by default. The trainer records the probability of each sampled token under the temperature-scaled policy. It includes sampled stop tokens in training and removes them before verification. The prompt plus the generation budget must fit the context window. Each response is scored again with gradients enabled, one at a time to limit memory use. The clipped objective averages token losses within each response and gives each mixed group equal weight.

The default `--policy-epochs 1` makes one update on fresh samples. The initial probability ratio is approximately one, so the scalar loss can be near zero even with a nonzero gradient. Set `--policy-epochs 2` to reuse each mixed batch for a second update with the original sampling probabilities and `--clip-epsilon 0.2`. The default `--kl-beta 0` avoids a second model. Positive values add a sampled KL penalty against a frozen copy of the starting checkpoint on the same device.

Console steps, CSV steps and save and validation intervals count rollout batches, including skipped batches. CSV `optimizer_steps` and checkpoint `global_step` count actual updates. Each CSV row reports mean reward, pass@K, fraction of mixed groups, token entropy in nats and generation throughput. Loss and gradient norm come from the last policy update and are blank for skipped batches. Validation reports greedy exact accuracy over the held-out file. This differs from sampled pass@K. Both validation and saves run at epoch end even with interval zero.

The optional rollout log records each training question, responses, rewards and advantages. Logs append. Saves atomically replace the latest output checkpoint within a run. Use a fresh output path for each run. A saved model can be used for inference or as a new RLVR base with a fresh optimizer. Exact mid-run resumption is unsupported.

### Adaptive RLVR question selection

Add `--adaptive-questions` to `main.py rlvr` to prioritize questions whose latest response group contained both correct and incorrect answers. The first epoch samples every training question unless you set a cap or supply history. These samples train the model immediately. There is no separate benchmark pass.

```bash
DATA=datasets/rlvr-expanded-knowledge-natural-v3
RUN=$(mktemp -d "$PWD/artifacts-rlvr-adaptive-$(date +%F)-XXXXXX")
python main.py rlvr \
  --base-model "$SFT_MODEL" --tokenizer "$TOKENIZER" \
  --data "$DATA/train.jsonl" --validation-data "$DATA/validation.jsonl" \
  --output "$RUN/model.pt" --log-progress "$RUN/progress.csv" \
  --log-rollouts "$RUN/rollouts.jsonl" \
  --adaptive-questions --exploration-fraction 0.15 \
  --epochs 3 --batch-size 2 --group-size 8 --max-new-tokens 64 \
  --temperature 0.8 --lr 1e-6 --save-every-steps 100 --validation-every-steps 0
```

- Each later epoch selects the previously mixed groups, unseen prompts and a rotating 15% of the previously all-right or all-wrong pool, rounded up. Rechecks use the least recently seen questions first, with random ties. The latest group replaces the previous classification. A uniform group can return to the mixed pool. A single uniform sample is weak evidence of mastery or difficulty.
- Set `--questions-per-epoch 2000` to cap each epoch at 2,000 distinct prompts. A capped run reserves exploration slots even when mixed prompts fill the budget. Unseen questions take priority over uniform rechecks. Several epochs may be needed to see the entire training set. Set `--exploration-fraction 1` for full coverage within the budget.
- To start from an existing training rollout or benchmark, add `--question-history path/to/previous-rollouts.jsonl`. Use a log from a similar model and sampling setup. The selector matches the complete prompt, re-scores the latest matching responses with the current verifier, and ignores unrelated prompts. Only training prompts can be selected. Use a separate output log. Old tokens and gradients are never replayed.
- `$RUN/model.pt.selection.csv` records available, selected and observed counts per epoch, along with batches and optimizer steps. Rollout logs include `previous_group` and `observed_group`. The usual progress percentages use the selected epoch size. Validation still scores the entire held-out file. Compare held-out accuracy and elapsed time because training reward depends on which prompts were selected.

Without `--adaptive-questions`, the trainer retains the original full shuffled epochs. Question selection does not change GRPO normalization, the loss, or the optimizer.

## Inference and chat

For a pretrained checkpoint, give `other/inference.py` a text prefix. For an instruction-tuned checkpoint, use the same section headings it saw during fine-tuning. End the prompt immediately after the response heading and newline.

```bash
python other/inference.py --model "$RUN/instruct.pt" --tokenizer "$RUN/tokenizer.json" \
  --prompt $'### Instruction\nExplain gravity in one sentence.\n\n### Response\n' \
  --max-new-tokens 100 --temperature 0.7 --top-k 40 --seed 42 --tokens-per-second
```

`--temperature 0` selects the highest-scoring next token. The defaults (`--temperature 1` and `--top-k 0`) sample across the vocabulary. `--max-new-tokens` caps the continuation. The script stops at a generated checkpoint end marker and hides it by default. Use `--show-end-marker` to display it. `--tokens-per-second` writes elapsed generation time, actual generated token count, and throughput to stderr. Timing includes prompt processing and starts after checkpoint loading.

Both `main.py --prompt` and the standalone inference script support sampling controls. To run the software regression suite, use `python -m unittest discover -s tests -v`.

### Factual recall benchmark

Run the same selection in both formats to measure how prompt wording affects recall. Use the same tokenizer, seed, temperature and generation budget for comparable runs. The following example samples 100 questions in each mode and writes individual responses to a new file.

```bash
python tests/test_factfulness.py --model "$SFT_MODEL" --tokenizer "$TOKENIZER" \
  --mode both --limit 100 --log recall.jsonl
```

Omit `--limit` to run all 689 questions per mode. The default `--mode completion` uses text prefixes, including plain question/answer prefixes for history. `--mode chat` uses a fresh single-turn prompt with the chat server's instruction and response headings and honors the checkpoint stop marker. Defaults are 30 new tokens, temperature 0.01, seed 42 and KV caching. Use `--verbose` to print successes as well as failures.

The suite interleaves shuffled categories. Repeat `--category` to select from `capitals`, `countries`, `states`, `history`, `chemistry`, `literature`, `astronomy`, `units`, `general` and `opposites`. Some questions test the same relationship in both directions. The question bank shares facts with the RLVR dataset. For comparisons before and after GRPO, pass `--exclude-rlvr datasets/rlvr-facts/train.jsonl` on both runs. This skips matching source questions and their reverse forms. Other training data may still contain those facts.

Accuracy counts responses starting with an accepted answer or a recognized sentence form. The separate mention count checks for a whole answer anywhere in the generated text. Inspect the JSONL when the two differ. Correct paraphrases can miss the stricter check and a mention can appear in an incorrect answer. Neither metric checks every subsequent claim.

For comparison with the historical 39-prompt result, run `python tests/test_factfulness.py --model "$SFT_MODEL" --tokenizer "$TOKENIZER" --suite legacy`. This retains the original first-sentence substring rule. Its percentage is not directly comparable to expanded accuracy.

For follow-up questions, the chat server lists earlier exchanges under `### Context` in chronological order, with `Question:` and `Answer:` on consecutive lines. Under `### Instruction`, the chat server introduces the model as a friendly, helpful assistant and asks it to answer each part clearly. The latest user message follows verbatim. This introduction also applies to the factuality runner in chat mode. When the prompt is too long, the server drops the oldest complete question-and-answer pairs until it fits. The full conversation stays in SQLite. If the latest instruction alone exceeds the window, the model sees its final tokens. With `--log-io`, compare `prompt` with `initial_model_input` to see which turns reached the model.

The inference scripts and chat server use a key/value (KV) cache to store attention keys and values per generation by default. After the initial prompt, the model processes one new token per forward pass while the prefix fits. When the window slides, retained tokens shift absolute positions and their representations are recomputed. Pass `--no-kv-cache` to disable this optimization, including in the factuality runner.

### Local chat server

```bash
python chat_app/server.py --model-dir "$RUN" --model "$RUN/instruct.pt" \
  --tokenizer "$RUN/tokenizer.json"
```

Open `http://127.0.0.1:8000`. The browser streams the answer, shows the active checkpoint, and lets you switch between `.pt` files in the model directory that share the supplied tokenizer. Previous turns go under `### Context`, followed by the newest instruction. Older tokens fall outside the model's window as the conversation grows.

Conversations are stored in SQLite and can be deleted from the sidebar. For a separate record of the formatted input and generated output, start the server with `--log-io path/to/generations.jsonl`. That opt-in log retains its own copy when a conversation is deleted. See the [chat app guide](chat_app/details.md) for model selection, storage paths, and server options.
