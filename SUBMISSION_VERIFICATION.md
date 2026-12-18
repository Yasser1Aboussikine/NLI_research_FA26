# Submission verification — 2026-12-18

The submission was finalized from Git commit `94d99a1`, preserving its ancestry. No models were trained and no experimental result files were modified.

| Check | Result |
|---|---|
| Archived training source | AST comparison passes after excluding only module documentation and default input/output paths |
| Main implementation | `src/train_nli.py`; the old filename and reconstructed notebook wrapper are removed |
| Configuration comparison | All 40 run records match eight model IDs, five seeds, epochs, batch size, learning rate, length, preprocessing flags and split sizes |
| Saved predictions | All 11,240 public predictions checked against reference IDs/labels; accuracy and fixed-three-label macro-F1 independently recomputed |
| Checkpoint selection | Best epoch and development macro-F1 agree with the first maximum in each ten-epoch history |
| Experimental artifact preservation | All 320 pre-existing result files match their pre-finalization hashes; no figures or reports regenerated in the repository |
| CPU environment | `uv sync --locked --python 3.11` succeeded (CPython 3.11.17); `uv pip check` reports 113 compatible packages |
| Notebook execution | Quantitative EDA and full public results-validation notebook executed successfully in a separate temporary copy using the locked environment |
| Original notebook preservation | Submission notebook calculation/output cells were not overwritten by smoke-test execution; validation matches the original Git content |
| Retained notebook set | Finalized quantitative EDA and results validation only; historical inspection preserved privately |
| Privacy | Public metadata/prediction columns contain no source narratives or source-post IDs; notebook outputs contain no detected Arabic text samples or email addresses; recognized credential patterns were checked |
| Archive identity | All 40 published metrics files match the OneDrive archive; private workbook SHA-256 matches its documented original |
| Submission file scan | Submission files checked with no credential-like values, private corpus columns or excluded binary artifacts detected; private-data and checkpoint ignore rules verified |
| Integrity manifest | `artifact_integrity.json` covers every public result file; text hashes normalize CRLF to LF |
| Recovery exclusions | Historical inspection duplicate, intermediate training notebooks, reconstructed wrappers, exported training HTML and private recovery originals excluded |
| Checkpoint hosting | No model weights tracked; separate Hugging Face hosting planned, with checkpoint directories and weight files ignored |

Repeat the read-only checks:

```bash
uv sync --locked --python 3.11
uv run --locked python src/verify_submission.py
```

Detailed configuration matches are in `training_configuration_audit.json`. The five non-finite-loss warnings for mDeBERTa are expected historical failures, not repaired or discarded results. Full notebook validation also verifies per-class, confusion-matrix, subset/rule and across-seed summaries.

GPU training packages and the historical CUDA environment were not installed or exercised. Exact historical versions remain recorded in the metrics files; the analysis lock provides a separately verified CPU environment. Missing model revisions and development predictions, together with private-data access requirements, limit independent reproduction. Final training notebooks are not a missing artifact: the researcher confirms that the Python script was executed on VMs and the results were exported. Pattern checks do not guarantee absence of every kind of personal information. Refer to the recovery report for inaccessible/corrupt sources and the distinction between recovered originals and publication derivatives.

The legacy checkpoint inspection and public-export scripts write reports/exports when run; they were preserved but not executed during finalization. The read-only verifier and the isolated notebook smoke tests do not modify archived results. Original notebooks, full-text data and local audit logs remain outside the submission repository.
