# Notebook provenance and private recovery record

The researcher confirmed on 2026-12-18 that final training used `train_nli.py` on VMs and the results were exported. Training notebooks were not used. The recovered implementation is retained at `src/train_nli.py`; there are no missing final training notebooks.

The submission includes only the finalized quantitative EDA and results-validation notebooks. Their calculation cells and saved outputs are preserved. The EDA introduction was simplified to describe the current workflow. Historical inspections and intermediate training artifacts remain in private backups, outside the submission.

## Recovery table

Private source locations below are relative to `C:/Users/Yasser`. They are provenance records, not notebook paths to run from the submission.

| Notebook/artifact | Original location | Purpose | Status |
|---|---|---|---|
| `00_eda.ipynb` | Git `2a1ff17`, `notebooks/00_eda.ipynb` | Finalized split/label/subset quantitative analysis | Retained; calculation cells and saved outputs preserved |
| `exp01_results_validation.ipynb` | Git `4fc0bf3`, `notebooks/exp01_results_validation.ipynb` | Finalized validation and quantitative summaries for 40 runs | Retained byte-for-byte from the original Git content |
| `train_nli.py` | University OneDrive `archive.zip` :: `DarijaNLI_Backup/train_nli.py`; extracted OneDrive backup | Final training and evaluation | Recovered; retained at `src/train_nli.py` with documented path adaptations; matches all 40 run configurations |
| `train_arabert.ipynb` | `Documents/Research/Everything/Notebooks`; identical in `Everything.zip` and OneDrive `DarijaNLI_Backup` | Intermediate AraBERT training | Private backup retained; excluded from submission |
| `train_darijabert.ipynb` | Same research-folder/archive/OneDrive sources | Intermediate DarijaBERT training | Private backup retained; excluded from submission |
| `train_marbert.ipynb` | Same research-folder/archive/OneDrive sources | Intermediate MARBERT training | Private backup retained; excluded from submission |
| `train_xlm_roberta_base.ipynb` | Same research-folder/archive/OneDrive sources | Intermediate XLM-R training | Private backup retained; excluded from submission |
| `train_nli.ipynb` | `Documents/Research/Everything/Notebooks`; `Everything.zip` | Earlier multi-model training | Private backup retained; excluded from submission |
| `read_data_executed.ipynb` | OneDrive `DarijaNLI_Backup/darja-nli-important.zip` :: `darja-nli/notebooks/html_results/read_data_executed.ipynb`; identical nested member in `archive.zip` | Historical workbook inspection | Exact original retained privately; its superseded publication derivative also archived privately and removed from submission |
| `read_data.ipynb` and checkpoint | `Documents/Research/Everything/Notebooks`; `Everything.zip`; OneDrive important ZIP | Earlier workbook inspection | Duplicate inspection copies excluded; private sources retained |
| Reconstructed baseline wrapper | Git `2a1ff17`, formerly `notebooks/exp01_baseline.ipynb` | Repository-era training wrapper | Removed; private pre-change copy retained |
| Empty learning notebooks | `Documents/Research/Learning` | Learning placeholders | Excluded; private sources retained |

## Evidence and search limits

File and code hashes were compared across the research folder, Git history, OneDrive backup, `Everything.zip`, the submission ZIP and the mirrored research workspace. The model-specific notebooks are identical across copies, specify three epochs and seed 42, and contain no saved execution evidence. They were not used for the final ten-epoch, five-seed experiment, as clarified by the researcher.

The executed workbook inspection matches the unexecuted inspection's code and contains saved outputs. Its exact SHA-256 is `2e39d7821813b90972d6c12008bfac473f2dafca4cf693d2d542ea21dbe963ac`. It contains social-media text samples and remains private. The recovered script's source comparison is documented in `TRAINING_IMPLEMENTATION.md`.

Some original archives are truncated: `darija_nli_full.tar`, `darija_nli_results.tar.gz` and `darja-nli.tar` yielded no notebook entries before their unreadable tails. The damaged outer `DarijaNLI_Backup.zip` yielded a complete embedded important ZIP with the known inspection notebooks. The intact university OneDrive `archive.zip` contains the same notebook candidates, the training script and the 40 final run metrics. Original archives were not modified.

Read-only searches of `/home`, `/root`, `/opt`, `/srv` and `/tmp` on the available Slave 1, Ubuntu 24.04.4 and Kali VDI files found no notebooks. Deleted data, filesystem free space and other system directories were not carved. Cloud-only OneDrive version history was not inspected. These search limits do not imply a missing final training notebook: final training used the recovered Python script.

## Private preservation and submission scope

Exact recovered originals, intermediate candidates, the removed inspection publication copy, pre-change provenance records and detailed audit logs remain at `C:/Users/Yasser/notebook_recovery_audit` or in their original backup locations. No original private backup was deleted or modified. The previously published inspection derivative was removed as redundant with finalized EDA; its original source samples remain private.

The current submission contains no intermediate training notebooks, reconstructed wrappers or exported training HTML. Model checkpoints are excluded from GitHub and will be hosted separately on Hugging Face. Experimental results, figures and validation reports are unchanged. `notebook_provenance.json` records the two retained notebooks and confirmed VM training workflow; `SUBMISSION_VERIFICATION.md` documents the read-only checks.
