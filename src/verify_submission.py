"""Read-only configuration, result-integrity and public-data checks. Never trains."""
import argparse
import ast
import csv
import hashlib
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    data = path.read_bytes()
    if path.suffix in {".csv", ".json"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def verify():
    audit = json.loads((ROOT / "training_configuration_audit.json").read_text(encoding="utf-8"))
    training_bytes = (ROOT / "src/train_nli.py").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(training_bytes).hexdigest() == audit["submission_script_sha256"], "Training implementation changed"
    # Parse the training implementation; importing it would require GPU dependencies.
    tree = ast.parse((ROOT / "src/train_nli.py").read_text(encoding="utf-8"))
    assignments = {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in {"MODELS", "LABEL2ID"}
    }
    models = assignments["MODELS"]
    defaults = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
            for keyword in node.keywords:
                if keyword.arg == "default" and isinstance(keyword.value, (ast.Constant, ast.List)):
                    defaults[ast.literal_eval(node.args[0])] = ast.literal_eval(keyword.value)
    expected = {(model, seed) for model in models for seed in defaults["--seeds"]}
    runs = list((ROOT / "results/exp01_baseline").glob("*/seed_*/metrics.json"))
    assert len(runs) == 40 and len(expected) == 40
    fields = {"epochs": "--epochs", "batch_size": "--batch-size", "learning_rate": "--lr", "max_length": "--max-length"}
    found = set()
    prediction_count = 0
    warnings = []
    label2id = assignments["LABEL2ID"]
    references = read_csv(ROOT / "data/processed/exp01_pair_metadata.csv")
    assert len(references) == 954
    assert set(references[0]) == {"pair_id", "label", "rule", "subset", "split"}
    reference = {row["pair_id"]: row for row in references if row["split"] == "test"}
    assert len(reference) == 281
    counts = {split: sum(row["split"] == split for row in references) for split in ("train", "dev", "test")}
    assert counts == {"train": 512, "dev": 161, "test": 281}
    for path in runs:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        model, seed = metadata["model"], metadata["seed"]
        assert path.parent.parent.name == model and path.parent.name == f"seed_{seed}"
        assert metadata["model_id"] == models[model]
        assert all(metadata[field] == defaults[flag] for field, flag in fields.items()), path
        assert metadata["arabert_preprocess"] == (model == "arabert"), path
        assert metadata["drug_test"] is None
        assert all(metadata[f"{split}_examples"] == count for split, count in counts.items())
        found.add((model, seed))
        predictions = read_csv(path.parent / "test_predictions.csv")
        assert len(predictions) == 281
        assert set(predictions[0]) == {"pair_id", "label", "rule", "subset", "split", "gold_id", "pred_id", "prediction"}
        assert len({p["pair_id"] for p in predictions}) == len(reference)
        assert {p["pair_id"] for p in predictions} == set(reference)
        matrix = [[0] * 3 for _ in range(3)]
        for row in predictions:
            ref = reference[row["pair_id"]]
            assert all(row[key] == ref[key] for key in ("label", "rule", "subset", "split"))
            gold, pred = int(row["gold_id"]), int(row["pred_id"])
            assert gold == label2id[row["label"]] and pred == label2id[row["prediction"]]
            matrix[gold][pred] += 1
        accuracy = sum(matrix[i][i] for i in range(3)) / len(predictions)
        f1 = 0
        for i in range(3):
            denominator = sum(matrix[i]) + sum(row[i] for row in matrix)
            f1 += 2 * matrix[i][i] / denominator if denominator else 0
        f1 /= 3
        assert math.isclose(accuracy, metadata["test"]["accuracy"], abs_tol=1e-10)
        assert math.isclose(f1, metadata["test"]["macro_f1"], abs_tol=1e-10)
        history = read_csv(path.parent / "training_history.csv")
        assert [int(row["epoch"]) for row in history] == list(range(1, metadata["epochs"] + 1))
        best = max(history, key=lambda row: float(row["dev_macro_f1"]))
        assert int(best["epoch"]) == metadata["best_epoch"]
        assert math.isclose(float(best["dev_macro_f1"]), metadata["best_dev_macro_f1"], abs_tol=1e-10)
        if any(not math.isfinite(float(row[key] or "nan")) for row in history for key in ("train_loss", "dev_loss")):
            warnings.append(f"{model}/seed_{seed}: non-finite historical loss")
        prediction_count += len(predictions)
    assert found == expected
    manifest = json.loads((ROOT / "artifact_integrity.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(ROOT).as_posix() for p in (ROOT / "results").rglob("*") if p.is_file() and "local" not in p.relative_to(ROOT).parts}
    assert actual == set(manifest["results"]), "Result files added or missing"
    for name, sha256 in manifest["results"].items():
        assert digest(ROOT / name) == sha256, f"Changed result: {name}"
    provenance = json.loads((ROOT / "notebook_provenance.json").read_text(encoding="utf-8"))
    expected_notebooks = {"notebooks/exp01_quantitative_analysis.ipynb", "notebooks/exp01_results_validation.ipynb"}
    assert {entry["path"] for entry in provenance["publication_notebooks"]} == expected_notebooks
    assert {p.relative_to(ROOT).as_posix() for p in (ROOT / "notebooks").glob("*.ipynb")} == expected_notebooks, "Unexpected submission notebook"
    for notebook in provenance["publication_notebooks"]:
        path = ROOT / notebook["path"]
        assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == notebook["sha256"], path
        content = json.loads(path.read_text(encoding="utf-8"))
        for cell in content["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")
        outputs = json.dumps([cell.get("outputs", []) for cell in content["cells"]], ensure_ascii=False)
        assert not re.search(r"[\u0600-\u06ff]{3,}|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", outputs), path
        assert not re.search(r"hf_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----", json.dumps(content)), path
    return {"runs": len(runs), "predictions": prediction_count, "unchanged_result_files": len(actual), "warnings": warnings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(verify(), indent=2))
