# Processed data

- `exp01_pair_metadata.csv`: 954 benchmark records with pair ID, label, generation rule, subset and original split; no premise/hypothesis text or source-post IDs.
- `data.xlsx`: original local spreadsheet (955 rows including one repeated header; 512 train, 161 dev, 281 test after filtering). Excluded from Git until redistribution permission is confirmed.
- Restore the exact input and full predictions from your existing `DarijaNLI_Phase1_Validation.zip`: `python src/import_exp01_local.py PATH_TO_ZIP` from the repository root.
- SHA-256 of original `data.xlsx`: `90506bb7343b0ffbb33e21a9147cbcee8cf69b07e1df58fea82540e924d066d3`.

Source: *DarijaNLI: Constructing and Auditing a Natural Language Inference Benchmark for Moroccan Darija from Social-Media Narratives with Foundation-Model Collaboration*, supplied draft. The source describes a research release, but no verified redistribution license or public download URL was supplied.
