# Training implementation

**`src/train_nli.py` is the training and evaluation implementation used for the final 40 experimental runs on virtual machines.** Metrics, predictions, training histories and summaries were exported after execution. The script is the sole training entry point and has no local Python module dependencies. Third-party dependencies are declared in `requirements-training.txt`.

## Data and model configuration

The script reads paired premise/hypothesis examples, normalizes label and split fields, filters the repeated header row, and checks required columns, unique pair IDs and nonempty text. It preserves the fixed training/development/test assignments and records cross-split overlap counts.

The label mapping is entailment = 0, contradiction = 1 and neutral = 2. `--model` selects one of eight encoder identifiers listed in the README. Each encoder is evaluated across seeds 42–46. Python, NumPy and PyTorch random seeds are set for each run. AraBERT's preprocessor is enabled with `--arabert-preprocess`.

## Training and evaluation

The implementation uses paired tokenization, a maximum sequence length of 128 and dynamic padding. Only the training DataLoader shuffles examples. Full fine-tuning uses AdamW, batch size 16, 10 epochs, learning rate 2e-5, a linear schedule with 10% warmup and gradient norm clipping at 1.0.

Development metrics are computed after each epoch. A checkpoint is saved when development macro-F1 strictly improves, retaining the first maximum. The selected checkpoint is reloaded for test evaluation. Test scores are not used for checkpoint selection.

The script exports test predictions, accuracy, three-class macro-F1, classification reports, confusion matrices, subset/rule scores and training histories. Across-seed summaries use sample standard deviation (`ddof=1`). Group macro-F1 always includes all three labels.

## Configuration verification

The implementation has been checked against every archived `metrics.json` file and corresponding predictions and training history.

| Check | Verified result |
|---|---|
| Model mapping | All eight encoder identifiers match the script |
| Run matrix | Eight encoders × seeds 42, 43, 44, 45, 46 = 40 runs |
| Epochs / batch size / maximum length | 10 / 16 / 128 for all runs |
| Learning rate | 0.00002 for all runs |
| AraBERT preprocessing | Enabled for all five AraBERT runs; disabled for other encoders |
| Split sizes | 512 training / 161 development / 281 test |
| Best checkpoint | Selected epoch and development score match the first maximum in each history |
| Test metrics | Accuracy and macro-F1 independently recomputed from all 11,240 predictions |
| External evaluation | `drug_test` is null in all 40 run records |
| Result integrity | All 320 result files match the integrity manifest |

Per-run comparison records are preserved in `training_configuration_audit.json`, with result checksums in `artifact_integrity.json` and completed CSV reports under `results/exp01_baseline/validation/` and `validation_original/`.

Reproduce the evaluation checks with `notebooks/exp01_results_validation.ipynb` in the locked analysis environment. The notebook runs directly from the public metadata and results, and also supports authorized full-data validation using the manual file-placement instructions in the README. Execute it in a separate working copy to preserve existing reports.

The saved run records and validation notebook retain the five mDeBERTa non-finite-loss warnings, constant-prediction diagnostics and failed-run status. `src/exp01_verify_checkpoints.py` remains available for local structural and checksum checks of original checkpoints; the README documents its expected paths and report output.

## Repository paths and checkpoint storage

Default input: `data/processed/data.xlsx`. New training output: `results/local/retraining/<model>/seed_<seed>/`. Both private input and local output are ignored by Git. Original checkpoints are hosted in the private [DarijaNLI-Checkpoints repository](https://huggingface.co/Yasserpkuyfdxfcghjnklm/DarijaNLI-Checkpoints). The README links every model and seed and provides download/inference instructions. GitHub stores numerical results, reports and the checksum inventory, without model weights.

The training/evaluation logic matches the archived `DarijaNLI_Backup/train_nli.py`. Source comparison confirms identical abstract syntax trees after accounting for the module description and repository input/output paths. Archived source SHA-256: `8d3282e3e8d9a05dcb2de73205677d4d9417280230b8b3cd663543831869f25b`.

The recorded GPU environment is stored in every run's `metrics.json`. The committed uv lockfile supplies the CPU environment used to execute the finalized EDA and results-validation notebooks. Training commands, encoder identifiers, hyperparameters and seeds are documented in the README.
