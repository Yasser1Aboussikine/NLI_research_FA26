import csv
import json
import hashlib
from pathlib import Path
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "exp01_baseline"

MODELS = [
    "arabert",
    "arabicbert",
    "camelbert_da",
    "darijabert",
    "marbert",
    "marbertv2",
    "mdeberta_v3",
    "xlm_roberta_base",
]

SEEDS = [42, 43, 44, 45, 46]

REQUIRED_FILES = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
]

records = []

for model in MODELS:
    for seed in SEEDS:
        checkpoint = RESULTS / model / f"seed_{seed}" / "best_model"

        record = {
            "model": model,
            "seed": seed,
            "size_bytes": 0,
            "tensor_count": 0,
            "sha256": "",
            "status": "FAILED",
            "error": "",
        }

        try:
            for filename in REQUIRED_FILES:
                path = checkpoint / filename

                if not path.is_file():
                    raise FileNotFoundError(path)

                if filename.endswith(".json"):
                    with path.open(encoding="utf-8") as f:
                        json.load(f)

            weights = checkpoint / "model.safetensors"
            record["size_bytes"] = weights.stat().st_size

            with safe_open(weights, framework="numpy") as f:
                record["tensor_count"] = len(list(f.keys()))

            checksum = hashlib.sha256()

            with weights.open("rb") as f:
                while chunk := f.read(8 * 1024 * 1024):
                    checksum.update(chunk)

            record["sha256"] = checksum.hexdigest()
            record["status"] = "PASSED"

        except Exception as e:
            record["error"] = str(e)

        records.append(record)

        print(
            f"[{record['status']}] {model} | seed {seed} "
            f"| {record['tensor_count']} tensors "
            f"| {record['error']}",
            flush=True,
        )

output = RESULTS / "validation" / "checkpoint_validation.csv"
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

passed = sum(r["status"] == "PASSED" for r in records)

print(f"\nPassed: {passed}/{len(records)}")
print(f"Failed: {len(records) - passed}/{len(records)}")
print(f"Report: {output}")

raise SystemExit(0 if passed == len(records) else 1)
