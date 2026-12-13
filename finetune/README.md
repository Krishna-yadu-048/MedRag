# Embedding fine-tuning

Adapts the retrieval model (`BAAI/bge-small-en-v1.5`) to the clinical-guideline corpus
and measures the change with the same retrieval eval and paired significance test used
everywhere else in the repo.

## Method

1. **Corpus.** The indexed chunks, rebuilt from the LlamaParse cache and the seed
   summaries with the app's own chunk settings. Boilerplate chunks (licence text,
   contributor lists) are dropped.
2. **Synthetic questions.** gpt-4o-mini writes up to 3 questions per chunk in its own
   words and in varied styles, and returns none for boilerplate.
3. **Leakage filter.** Any synthetic question with cosine similarity ≥ 0.85 (base
   model) to a golden-set question or paraphrase is dropped. The golden set is the test
   set, so training on near-copies of it would inflate the result.
4. **Split by chunk.** 10% of chunks go to validation, so validation questions ask about
   passages the model never trained on.
5. **Hard negatives.** For each training question, the base model's highest-ranked
   wrong chunk from rank 3 onwards becomes a hard negative. Ranks 1–2 and
   near-duplicates of the positive are skipped, because they are often unlabelled
   correct answers.
6. **Training.** `MultipleNegativesRankingLoss` (in-batch negatives + the hard
   negative), 3 epochs, batch 32, lr 2e-5, 10% warm-up, fp16 on GPU, with no duplicate
   texts in a batch. Validation IR metrics are recorded before and after.
7. **Export.** ONNX (opset 17) plus tokenizer files. The app loads it through
   FastEmbed's custom-model support with CLS pooling and L2 normalisation, as for bge.
   The export step embeds test sentences through the app's loader and fails if cosine
   similarity to the PyTorch output is below 0.999.
8. **Evaluation.** The retrieval eval on the hand-written golden set, base vs
   fine-tuned, compared with `python -m eval compare`. Then refit the calibration:
   the score scale changes, and the app ignores a calibration fitted on another
   embedding model.

## Running it (Windows, RTX 50-series)

Training uses its own virtual environment, so PyTorch never enters the app's
environment or Docker image.

```powershell
uv venv .venv-finetune --python 3.12
uv pip install --python .venv-finetune torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv-finetune -e . -r finetune/requirements.txt
.\.venv-finetune\Scripts\python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Then, from the repo root (needs `OPENAI_API_KEY` and the parse cache from the eval run):

```powershell
.\.venv-finetune\Scripts\python -m finetune data
.\.venv-finetune\Scripts\python -m finetune train
.\.venv-finetune\Scripts\python -m finetune export
```

Outputs:

| Path | What | In git |
|---|---|---|
| `finetune/data/` | chunks, train/val pairs, `stats.json` | yes (small, makes the run reproducible) |
| `finetune/results/train_metrics.json` | settings, GPU, validation metrics before/after | yes |
| `finetune/results/export.json` | ONNX parity check | yes |
| `models/bge-small-medrag/` | PyTorch model | no (`.gitignore`) |
| `models/bge-small-medrag-onnx/` | model the app loads | no; attach to a GitHub release to share |

## Use it in the app and evaluate it

```powershell
$env:EMBEDDING_MODEL = "medrag/bge-small-finetuned"
$env:EMBEDDING_MODEL_PATH = "models/bge-small-medrag-onnx"
$env:PUBMED_ENABLED = "false"
uv run python -m src.cli index --project medrag
uv run python -m eval retrieval --label finetuned
uv run python -m eval compare eval/results/retrieval-latest.json eval/results/retrieval-finetuned.json --out eval/results/compare-finetuned-vs-base.json
```

In Docker, put the export in `./models` (mounted read-only at `/app/models`) and set
`EMBEDDING_MODEL_PATH=/app/models/bge-small-medrag-onnx` in `.env`.

## Limits

- The training questions are synthetic. They are filtered against the golden set, but
  the golden set and the training data still come from the same guideline, so this
  shows domain adaptation to this corpus, not better general retrieval.
- With 31 guideline questions the paired test can only detect fairly large changes;
  report the CI along with the point estimate.
