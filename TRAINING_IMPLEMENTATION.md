# Training implementation and archived configuration comparison

`src/train_nli.py` is the sole training entry point. It has no local module dependencies; its third-party dependencies are declared in `requirements-training.txt`. It was compared to the recovered `DarijaNLI_Backup/train_nli.py`, also present in the university OneDrive `archive.zip`.

## Source comparison

The archived source SHA-256 is `8d3282e3e8d9a05dcb2de73205677d4d9417280230b8b3cd663543831869f25b`. Abstract syntax trees are identical after ignoring the module documentation and the defaults of `--data` and `--output`. No optimizer, tokenization, training, checkpoint-selection, metric or aggregation logic was changed. Data defaults to `data/processed/data.xlsx`; new training defaults to ignored `results/local/retraining/`, separate from archived and imported results. These are path adaptations, not claims of byte-identical original source. The original archived source remains available outside the submission.

## Comparison against all 40 metrics files

| Configuration | Archived evidence | Comparison |
|---|---|---|
| Model identifiers | Eight encoder keys and Hugging Face identifiers | All 40 match the script mapping |
| Seeds | 42, 43, 44, 45, 46 for each model | Complete 8 × 5 matrix |
| Epochs / batch size / max length | 10 / 16 / 128 | All 40 match defaults |
| Learning rate | 0.00002 | All 40 match default |
| AraBERT preprocessing | Enabled for five AraBERT runs; disabled otherwise | Requires `--arabert-preprocess` for AraBERT; the flag default alone is insufficient |
| Split sizes | 512 train / 161 dev / 281 test | All 40 match public metadata |
| External evaluation | `drug_test: null` | No external evaluation is evidenced |
| Best epoch and development macro-F1 | Stored metrics and ten-row training histories | First maximum development macro-F1 matches every selected epoch and score |
| Test accuracy and macro-F1 | 281 predictions per run | Independently recomputed for all 11,240 predictions |
| Historical environment | Per-run versions, GPU and CUDA | All 40 record the same environment; see README |

`training_configuration_audit.json` records each run's comparison. `python src/verify_submission.py` repeats the read-only checks and verifies the result manifest.

## Implementation details and limits

Source inspection confirms paired tokenization with dynamic padding, three labels, train-only DataLoader shuffling, AdamW, linear learning-rate decay with 10% warmup, gradient clipping at 1.0, and checkpoint saving only on strict development macro-F1 improvement. The best checkpoint is reloaded for test evaluation. Group macro-F1 fixes all three labels; seed summaries use sample standard deviation. These details are present in the recovered implementation but are not all independently recorded in metrics.json.

Zero exact-premise overlaps and nonzero source-post overlap are recorded in every metrics file. The public metadata cannot independently recheck text or source-post overlap. Five mDeBERTa runs contain non-finite losses and constant predictions; the code and artifacts are preserved rather than adjusted to conceal failures. No cause of failure is established by these checks.

The researcher confirmed on 2026-12-18 that `train_nli.py` was executed on the VMs and the results were exported; training notebooks were not used. There are no missing final training notebooks. Source/configuration and saved-prediction agreement supports artifact consistency, while the execution workflow is established by the researcher's confirmation. The exact historical command lines, model revisions, software installation and checkpoint weights are not independently established by this comparison. No training was run during repository finalization.
