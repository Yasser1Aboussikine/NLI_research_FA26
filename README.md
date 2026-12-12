# NLI_research_FA26

Moroccan Darija Natural Language Inference — encoder comparison and reproducible analysis.

Researcher: Yasser Aboussikine. Supervisor: Dr. Asmae Mourhir.

## Experiment index

The existing draft contains one training experiment and two analyses of those same runs. They are kept under `exp01_`; future experiment numbers are reserved until the paper's experimental order is finalized.

| Experiment | Data | Prompts | Notebooks | Source | Results | Status |
|---|---|---|---|---|---|---|
| 00 — EDA | [Processed data](data/processed/) | N/A | [00_eda](notebooks/00_eda.ipynb) | — | Notebook outputs | Recovered/adapted |
| exp01 — Shared-protocol fine-tuning | [Pair metadata and access instructions](data/processed/) | [Not applicable](prompts/exp01_baseline.md) | [Baseline](notebooks/exp01_baseline.ipynb) | [Training script](src/exp01_train_nli.py) | [40 runs and aggregates](results/exp01_baseline/) | Original training completed |
| exp01 — Existing results validation (Phase 1, Task 1.1) | Same benchmark | N/A | [Validation](notebooks/exp01_results_validation.ipynb) | Notebook | [Validation](results/exp01_baseline/validation/) | Public and full local checks executed |

## Layout

```text
data/
  raw/                       # original crawl not supplied
  processed/                 # public metadata; ignored local workbook
prompts/                     # experiment-specific prompt records
notebooks/                   # EDA, baseline, validation
src/                         # training, local import and export scripts
results/
  exp01_baseline/            # eight encoders, five seeds, predictions and metrics
  local/                     # ignored original full-text outputs and retraining
paper/                       # reserved; no manuscript added yet
```

## Original experimental protocol

- 954 valid pairs: 512 train, 161 dev, 281 test.
- Eight encoders, seeds 42–46; 40 runs.
- Full fine-tuning, 10 epochs, batch size 16, AdamW (learning rate 2e-5), maximum length 128, best development macro-F1 checkpoint. Exact per-run versions/configurations are in `metrics.json`.
- Five mDeBERTa-v3 runs failed with non-finite losses and constant predictions; retained for transparency, not treated as successful training.
- Historical metrics JSON preserves the original Python `NaN` values; these are nonstandard JSON and may need tolerant parsers.

## Run the CPU analysis

From the repository root, create a Python 3.11 environment and run:

```bash
pip install -r requirements.txt
jupyter lab
```

Open `notebooks/00_eda.ipynb` and `notebooks/exp01_results_validation.ipynb`. Public mode independently recomputes metrics from 11,240 label-level predictions and checks checkpoint selection/aggregation. It cannot recheck exact text or source-post overlap.

For the full local checks, restore the original workbook and full prediction files using the validated archive (if not already included in your local starter bundle):

```bash
python src/import_exp01_local.py /path/to/DarijaNLI_Phase1_Validation.zip
```

Both local paths are excluded by `.gitignore`. Run validation again in full mode. To train, see the opt-in cell of `notebooks/exp01_baseline.ipynb`; install a hardware-compatible PyTorch build and the training dependencies first. The training wrapper is newly created and was not used for the historical runs. Retraining was not performed during repository setup.

## Data and publication

Original text is derived from social-media narratives. No verified redistribution license or public dataset URL was supplied. Public exports contain only pair IDs, labels, subset/rule/split metadata and numerical predictions. The original workbook and complete predictions remain local until redistribution is confirmed. The input SHA-256 and access instructions are in [data/processed/README.md](data/processed/README.md). Original validation reports are preserved under `validation_original/`; newly executed public checks are under `validation/`.

Checkpoints, private draft papers, supervisor annotations, and original raw crawl are not published. No license is assigned to third-party materials. Do not force-add ignored files.

## Results

![Test macro-F1 across encoders](results/exp01_baseline/figures/exp01_test_macro_f1.png)

The newly generated figure summarizes archived metrics, not new training. Next: complete class/subset analysis, learning curves and manual error analysis.
