# DarijaNLI: Transformer encoder comparison

Moroccan Darija natural language inference research by Yasser Aboussikine, supervised by Dr. Asmae Mourhir.

**`src/train_nli.py` is the training implementation used for the final experiments.** It was executed on virtual machines, and the resulting metrics, predictions and training histories were exported. The repository contains the complete eight-encoder, five-seed experiment and its finalized analysis notebooks. Training configuration and saved metrics have been verified across all 40 runs. See [TRAINING_IMPLEMENTATION.md](TRAINING_IMPLEMENTATION.md) for implementation and verification details.

## Repository structure

```text
data/processed/exp01_pair_metadata.csv    Public benchmark metadata
notebooks/exp01_quantitative_analysis.ipynb  Finalized EDA and quantitative analysis
notebooks/exp01_results_validation.ipynb  Finalized results validation
src/train_nli.py                         Training and evaluation entry point
src/exp01_verify_checkpoints.py          Local checkpoint verification
results/exp01_baseline/<model>/seed_*/   Run metrics, predictions and histories
results/exp01_baseline/<model>/*.csv     Model and group summaries
results/exp01_baseline/figures/          Research figures
results/exp01_baseline/validation*/     Validation reports
results/                               Checkpoint audit reports
artifact_integrity.json                 Result-file checksums
notebook_provenance.json                Analysis notebook checksums
training_configuration_audit.json       Configuration comparison for 40 runs
requirements*.txt, pyproject.toml, uv.lock  Dependency specifications
```

## Experimental methodology

The task classifies premise/hypothesis pairs into entailment (0), contradiction (1), or neutral (2). The benchmark has 954 valid pairs after filtering one repeated header row. The original fixed splits contain 512 training, 161 development and 281 test pairs.

| Setting | Value |
|---|---|
| Encoders | Eight; model identifiers below |
| Seeds | 42, 43, 44, 45, 46 |
| Epochs | 10 |
| Batch size | 16 |
| Maximum token length | 128 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| Schedule | Linear decay with 10% warmup |
| Gradient norm clipping | 1.0 |
| Padding | Dynamic per batch |
| Checkpoint selection | Highest development macro-F1; first maximum retained |
| Test evaluation | Selected development checkpoint |
| Across-seed standard deviation | Sample standard deviation (`ddof=1`) |

AraBERT preprocessing is enabled only for AraBERT. Macro-F1 averages over all three classes, including rule/subset evaluations. Exact-premise overlap is zero; shared source-post counts are 12 for train/development, 23 for train/test and 7 for development/test. These counts describe the fixed benchmark splits used in the experiment. The encoders are discriminative sequence classifiers and use paired tokenization rather than generative prompts.

## Results

Test scores are percentages. Macro-F1 is reported as mean ± sample standard deviation across five seeds.

| Encoder | Accuracy | Macro-F1 ± SD |
|---|---:|---:|
| MARBERT | 72.10 | 72.13 ± 2.28 |
| MARBERTv2 | 67.97 | 67.73 ± 2.70 |
| DarijaBERT | 64.98 | 65.08 ± 1.32 |
| CAMeLBERT-DA | 63.77 | 63.42 ± 3.36 |
| ArabicBERT | 57.37 | 57.71 ± 2.59 |
| AraBERT | 55.80 | 56.63 ± 1.79 |
| XLM-R base | 56.58 | 56.25 ± 6.85 |
| mDeBERTa-v3 base | 34.52 | 17.11 ± 0.00 |

MARBERT achieved the highest mean test macro-F1. The five mDeBERTa runs recorded non-finite losses and constant predictions; their scores and diagnostic records are retained as failed runs. Rule-level macro-F1 uses all three classes even for rules with a single reference class.

![Test macro-F1 across encoders](results/exp01_baseline/figures/exp01_test_macro_f1.png)

## Reproduce the analysis

Use Python 3.11 with the committed analysis environment:

```bash
uv sync --locked --python 3.11
uv run --locked jupyter lab
```

Alternatively, install the analysis dependencies with `pip install -r requirements.txt` in a Python 3.11 environment.

Open `notebooks/exp01_quantitative_analysis.ipynb` for dataset analysis and `notebooks/exp01_results_validation.ipynb` for validation of 11,240 predictions, classification reports, confusion matrices, group metrics, checkpoint selection and seed aggregation. Run from the repository root or `notebooks/`. The validation notebook writes derived validation CSVs; run it in a copy when preserving every archived file byte-for-byte. Existing validation reports and integrity manifests preserve the completed checks.

## Dataset access

`data/processed/exp01_pair_metadata.csv` provides the 954 pair IDs, labels, rules, subsets and original split assignments. Narrative text, source-post IDs, the original workbook and full-text predictions remain in authorized local storage and are excluded from Git.

The public metadata and public result files are sufficient to run both notebooks in public-data mode. For full-data validation, obtain authorized original data from the research maintainer or supervisor and place the files manually:

1. Place the original workbook at `data/processed/data.xlsx`.
2. Copy the original eight model result directories into `results/local/exp01_baseline/`, preserving `<model>/seed_<seed>/` paths for seeds 42–46. Each seed directory must contain `metrics.json`, `test_predictions.csv`, `training_history.csv`, `classification_report.csv`, `confusion_matrix.csv`, `test_by_rule.csv` and `test_by_subset.csv`.
3. Preserve each model directory's `seed_results.csv`, `mean_std.csv`, `rule_mean_std.csv` and `subset_mean_std.csv`. Omit `best_model/` directories; weights are not required for notebook validation.
4. Open the validation notebook and confirm that its first output selects full local validation. All 40 original full-text prediction files and the workbook must be present for that mode.

The authorized university OneDrive backup contains the workbook and model result directories under `DarijaNLI_Backup/`. Copy the files into the locations above without changing the original backup or replacing public result files.

Original workbook SHA-256: `90506bb7343b0ffbb33e21a9147cbcee8cf69b07e1df58fea82540e924d066d3`. The workbook and `results/local/` remain ignored by Git; keep private narratives and full-text predictions out of the public repository.

## Train the encoders

Install a PyTorch build compatible with the training hardware, then install the additional training dependencies into `.venv`:

```bash
uv pip install -r requirements-training.txt
```

The recorded training environment is Python 3.14.4, PyTorch 2.14.1+cu130, Transformers 5.20.1, NumPy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, CUDA 13.0 and NVIDIA A10. The lockfile specifies the separate CPU analysis environment; each run records its training environment in `metrics.json`.

| `--model` | Base model identifier | Original checkpoints by seed |
|---|---|---|
| `marbert` | `UBC-NLP/MARBERT` | [42](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbert/seed_42) · [43](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbert/seed_43) · [44](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbert/seed_44) · [45](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbert/seed_45) · [46](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbert/seed_46) |
| `marbertv2` | `UBC-NLP/MARBERTv2` | [42](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbertv2/seed_42) · [43](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbertv2/seed_43) · [44](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbertv2/seed_44) · [45](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbertv2/seed_45) · [46](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/marbertv2/seed_46) |
| `darijabert` | `SI2M-Lab/DarijaBERT` | [42](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/darijabert/seed_42) · [43](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/darijabert/seed_43) · [44](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/darijabert/seed_44) · [45](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/darijabert/seed_45) · [46](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/darijabert/seed_46) |
| `camelbert_da` | `CAMeL-Lab/bert-base-arabic-camelbert-da` | [42](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/camelbert_da/seed_42) · [43](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/camelbert_da/seed_43) · [44](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/camelbert_da/seed_44) · [45](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/camelbert_da/seed_45) · [46](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/camelbert_da/seed_46) |
| `arabicbert` | `asafaya/bert-base-arabic` | [42](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabicbert/seed_42) · [43](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabicbert/seed_43) · [44](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabicbert/seed_44) · [45](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabicbert/seed_45) · [46](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabicbert/seed_46) |
| `arabert` | `aubmindlab/bert-base-arabertv02` | [42](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabert/seed_42) · [43](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabert/seed_43) · [44](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabert/seed_44) · [45](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabert/seed_45) · [46](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/arabert/seed_46) |
| `xlm_roberta_base` | `FacebookAI/xlm-roberta-base` | [42](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/xlm_roberta_base/seed_42) · [43](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/xlm_roberta_base/seed_43) · [44](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/xlm_roberta_base/seed_44) · [45](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/xlm_roberta_base/seed_45) · [46](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/valid/xlm_roberta_base/seed_46) |
| `mdeberta_v3` | `microsoft/mdeberta-v3-base` | [42](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/invalid/mdeberta_v3/seed_42) · [43](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/invalid/mdeberta_v3/seed_43) · [44](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/invalid/mdeberta_v3/seed_44) · [45](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/invalid/mdeberta_v3/seed_45) · [46](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints/tree/main/invalid/mdeberta_v3/seed_46) |

Run an encoder with the experiment configuration:

```bash
uv run --no-sync python src/train_nli.py --model marbert --seeds 42 43 44 45 46 --epochs 10 --batch-size 16 --lr 2e-5 --max-length 128
```

Use the corresponding model flag for each other encoder. AraBERT requires its preprocessing flag:

```bash
uv run --no-sync python src/train_nli.py --model arabert --seeds 42 43 44 45 46 --epochs 10 --batch-size 16 --lr 2e-5 --max-length 128 --arabert-preprocess
```

`--no-sync` retains the separately installed training packages. The default input is `data/processed/data.xlsx`; new outputs go to `results/local/retraining/`. Use `--data` and `--output` for explicit locations, and select a fresh output directory for each attempt.

## Checkpoints and file integrity

Original checkpoints are stored in the private [DarijaNLI-Checkpoints repository](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints). It contains 35 finite checkpoints under `valid/` and five original mDeBERTa-v3 checkpoints under `invalid/`. Access requires an authorized Hugging Face account. The repository remains private until redistribution permissions are verified and publication is approved.

The five mDeBERTa checkpoints contain NaNs in all 202 tensors (278,811,651 parameters per checkpoint). They are retained unchanged for audit and must not be used for inference or further training. All 40 weight hashes match the existing checkpoint-validation records; numerical validity is recorded separately from structural file validation. The complete file and checksum inventory is in `checkpoint_manifest.json` and the Hugging Face repository.

Download one finite checkpoint using your authenticated Hugging Face session:

```bash
hf auth login
hf download Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints --include "valid/marbert/seed_42/*" --local-dir ./checkpoints
```

Use the training environment's PyTorch and Transformers dependencies for inference:

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

repo_id = "Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints"
subfolder = "valid/marbert/seed_42"
tokenizer = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder, token=True)
model = AutoModelForSequenceClassification.from_pretrained(
    repo_id, subfolder=subfolder, token=True, dtype=torch.float32
)
model.eval()

# Synthetic demonstration inputs.
inputs = tokenizer("الطالب كيقرا فالمكتبة.", "كاين واحد كيقرا.",
                   return_tensors="pt", truncation=True, max_length=128)
with torch.inference_mode():
    probabilities = model(**inputs).logits.softmax(dim=-1)[0]
print({model.config.id2label[i]: float(p) for i, p in enumerate(probabilities)})
```

For AraBERT inference, preprocess both texts with `ArabertPreprocessor(model_name="aubmindlab/bert-base-arabertv02")` before tokenization. Select other model/seed directories from the table above. Checkpoint directories and weight files are ignored by Git; no model weights are included in the GitHub repository.

All 320 result files are covered by `artifact_integrity.json`. Completed configuration comparisons are recorded in `training_configuration_audit.json`; the existing CSV reports under `results/exp01_baseline/validation/` and `validation_original/` preserve per-run, aggregate and checkpoint checks. The results-validation notebook reproduces the metric, checkpoint-selection and summary comparisons. CSV/JSON integrity hashes normalize CRLF to LF for cross-platform verification. Historical non-finite values in metrics files are preserved as JSON `NaN` and require a tolerant parser.

To rerun the retained checkpoint audit, use a separate working copy and manually place the four original files (`model.safetensors`, `config.json`, `tokenizer.json`, `tokenizer_config.json`) at `results/exp01_baseline/<model>/seed_<seed>/best_model/` for all eight models and seeds 42–46. Both valid and invalid checkpoint groups must be mapped from their Hugging Face folders to those paths. The `best_model/` directories are ignored by Git.

```bash
uv run --locked python src/exp01_verify_checkpoints.py
```

This script checks file presence, JSON readability, safetensors structure, tensor counts and SHA-256 values. It writes `results/exp01_baseline/validation/checkpoint_validation.csv`, so use the working copy to preserve the submission's existing report. A structural `PASSED` result does not imply finite weights; the five mDeBERTa NaN checkpoints remain classified as invalid in `checkpoint_manifest.json`.
