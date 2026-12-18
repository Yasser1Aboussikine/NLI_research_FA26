# DarijaNLI research submission

Moroccan Darija natural language inference: an archived comparison of eight Transformer encoders. Researcher: Yasser Aboussikine. Supervisor: Dr. Asmae Mourhir.

The final experiments were run with **[`src/train_nli.py`](src/train_nli.py)** on virtual machines, and the results were exported. The researcher confirmed this execution workflow; training notebooks were not used. Its training/evaluation logic matches the archived script; only its header and default data/output paths are adapted. All 40 saved configurations have been checked against it. See the [implementation comparison](TRAINING_IMPLEMENTATION.md), [submission verification](SUBMISSION_VERIFICATION.md), and [notebook recovery record](NOTEBOOK_RECOVERY.md).

## Structure

```text
data/processed/exp01_pair_metadata.csv  Public IDs, labels, rules, subsets, splits
data/processed/README.md               Private workbook provenance/access
data/raw/README.md                     Raw-source availability
notebooks/00_eda.ipynb                 Finalized quantitative dataset analysis
notebooks/exp01_results_validation.ipynb  Finalized validation and summaries
src/train_nli.py                      Main training/evaluation implementation
src/verify_submission.py              Read-only configuration/integrity checks
src/import_exp01_local.py             Restore private workbook/full predictions
src/export_exp01_public.py            Export label-only public artifacts
src/exp01_verify_checkpoints.py       Optional local checkpoint inspection
results/exp01_baseline/<model>/seed_*/ Saved metrics, predictions, histories
results/exp01_baseline/<model>/*.csv   Across-seed and group summaries
results/exp01_baseline/figures/        Finalized figure
results/exp01_baseline/validation*/   Public and original validation reports
results/                             Existing checkpoint audit artifacts
prompts/exp01_baseline.md             Why generative prompts do not apply
artifact_integrity.json              SHA-256 manifest of all result files
notebook_provenance.json              Notebook hashes and sources
requirements*.txt, pyproject.toml, uv.lock  Environment declarations
```

The private workbook, full-text predictions, checkpoints, `.venv/` and `results/local/` are ignored by Git. Model checkpoints will be hosted separately on Hugging Face; GitHub retains numerical results and checkpoint audit reports.

## Methodology

- Classify premise/hypothesis pairs as entailment (0), contradiction (1), or neutral (2).
- Preserve the original fixed splits: 512 training, 161 development, 281 test pairs; 954 valid pairs after excluding one repeated header row.
- Compare MARBERT, MARBERTv2, DarijaBERT, CAMeLBERT-DA, ArabicBERT, AraBERT v0.2, XLM-R base and mDeBERTa-v3 base. Exact model identifiers appear in the script and each `metrics.json`.
- Five seeds (42–46) per encoder: 40 runs. Full fine-tuning for 10 epochs; batch size 16; maximum length 128; AdamW learning rate 2e-5; linear schedule with 10% warmup; gradient norm clipping 1.0; dynamic padding. AraBERT alone uses its optional preprocessor.
- Select the first checkpoint achieving the highest development macro-F1, then load it for test evaluation. Test metrics do not select the checkpoint. Macro-F1 includes all three labels, including group-level scores. Across-seed standard deviation uses `ddof=1`.

Saved configurations, predictions, reports, histories and summaries support the artifact checks. Optimizer/scheduler details come from the archived implementation, not separate per-run metadata. The researcher confirms that the final experiments used the Python script on VMs. The exact historical command lines were not recovered from the archive.

## Main findings

Existing test results, in percent. Macro-F1 includes sample standard deviation across five seeds. No models were retrained for submission.

| Encoder | Accuracy | Macro-F1 ± SD | Status |
|---|---:|---:|---|
| MARBERT | 72.10 | 72.13 ± 2.28 | Highest mean on this fixed benchmark |
| MARBERTv2 | 67.97 | 67.73 ± 2.70 | Completed |
| DarijaBERT | 64.98 | 65.08 ± 1.32 | Completed |
| CAMeLBERT-DA | 63.77 | 63.42 ± 3.36 | Completed |
| ArabicBERT | 57.37 | 57.71 ± 2.59 | Completed |
| AraBERT | 55.80 | 56.63 ± 1.79 | Preprocessor enabled |
| XLM-R base | 56.58 | 56.25 ± 6.85 | Larger seed variation |
| mDeBERTa-v3 base | 34.52 | 17.11 ± 0.00 | **Five failed runs:** non-finite losses and constant predictions |

![Archived test macro-F1](results/exp01_baseline/figures/exp01_test_macro_f1.png)

Failed runs remain for transparency and are not evidence of stable performance. Exact-premise overlap is zero, but shared source-post IDs occur across train/dev (12), train/test (23) and dev/test (7). Independence at the source-post level is therefore not established. Rule macro-F1 averages over three labels even when a rule contains only one reference class. Saved-artifact agreement does not validate semantic labels, explain failures, establish significance or guarantee reproduction from the original weights. These results concern this benchmark and fixed splits.

## Reproduce analysis without training

Use Python 3.11 and the committed uv lockfile:

```bash
uv sync --locked --python 3.11
uv run --locked python src/verify_submission.py
uv run --locked jupyter lab
```

Alternatively, create a Python 3.11 environment and run `pip install -r requirements.txt`. uv fixes transitive analysis dependencies; the requirements file supplies direct analysis pins.

Open `notebooks/00_eda.ipynb` and `notebooks/exp01_results_validation.ipynb` from the root or `notebooks/`. Public mode checks 11,240 label-level predictions, per-class/group scores, checkpoint selection and summary aggregation. The validation notebook writes derived CSVs when executed; use a separate copy to preserve archived files byte-for-byte. The read-only verifier never writes results.

Full local validation requires the exact private workbook and original full-text predictions:

```bash
uv run --locked python src/import_exp01_local.py /path/to/original-backup.zip
```

The university OneDrive `archive.zip`, containing `DarijaNLI_Backup/`, is an available local source. The importer requires exactly one workbook and 40 prediction files. See [data access](data/processed/README.md). Private artifacts are excluded from GitHub.

## Training reproduction (optional)

Training was **not performed during finalization**. Install a hardware-compatible PyTorch build, then `uv pip install -r requirements-training.txt`. Training dependencies are separate from the locked CPU analysis environment. Each historical metrics file records Python 3.14.4, PyTorch 2.14.1+cu130, Transformers 5.20.1, NumPy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, CUDA 13.0 and NVIDIA A10. These are archived environment records; the analysis lock does not reproduce that GPU environment. Model revisions and tokenizer/preprocessor availability also affect reproduction.

`src/train_nli.py` is the sole training entry point and is self-contained apart from its third-party Python dependencies. Select an encoder with `--model`:

| Model flag | Hugging Face model identifier |
|---|---|
| `marbert` | `UBC-NLP/MARBERT` |
| `marbertv2` | `UBC-NLP/MARBERTv2` |
| `darijabert` | `SI2M-Lab/DarijaBERT` |
| `camelbert_da` | `CAMeL-Lab/bert-base-arabic-camelbert-da` |
| `arabicbert` | `asafaya/bert-base-arabic` |
| `arabert` | `aubmindlab/bert-base-arabertv02` |
| `xlm_roberta_base` | `FacebookAI/xlm-roberta-base` |
| `mdeberta_v3` | `microsoft/mdeberta-v3-base` |

After restoring the private input and installing the training dependencies into `.venv`, run the archived protocol for one encoder. `--no-sync` uses that environment without removing the separately installed training packages:

```bash
uv run --no-sync python src/train_nli.py --model marbert --seeds 42 43 44 45 46 --epochs 10 --batch-size 16 --lr 2e-5 --max-length 128
```

Run separately for `marbertv2`, `darijabert`, `camelbert_da`, `arabicbert`, `xlm_roberta_base` and `mdeberta_v3` to attempt their historical configurations. AraBERT requires:

```bash
uv run --no-sync python src/train_nli.py --model arabert --seeds 42 43 44 45 46 --epochs 10 --batch-size 16 --lr 2e-5 --max-length 128 --arabert-preprocess
```

New training defaults to ignored `results/local/retraining/`, separate from public archives and imported private results. Use a fresh output directory per attempt; the selected directory can be overwritten by the training script. No independent external evaluation dataset was used in the 40 archived runs (`drug_test` is null).

## Provenance and publication limits

Final training used `src/train_nli.py` on VMs, and results were exported. The submission retains the finalized EDA/quantitative analysis and results-validation notebooks, with their calculations and saved outputs preserved. Historical inspections, intermediate training notebooks, reconstructed wrappers and training HTML exports are excluded. Original private backups remain intact; the [recovery record](NOTEBOOK_RECOVERY.md) documents their provenance.

No verified redistribution license or public dataset URL was supplied for the social-media narratives. Public files contain label-level metadata and numerical results. Narratives, source-post IDs, the workbook, full-text predictions and private manuscripts remain outside Git. Credential and private-output checks passed within the limits of pattern-based inspection. Historical metrics contain nonstandard JSON `NaN` values, deliberately preserved; use a tolerant parser. No new license is assigned to third-party materials.

Existing Git history and all experimental result files are preserved. The SHA-256 integrity manifest normalizes CRLF to LF for CSV/JSON text so checks work across platforms. Hash agreement establishes file integrity, not scientific authenticity.
