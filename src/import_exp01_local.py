"""Restore the exact local data and result artifacts from the validation ZIP."""
import argparse
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument('archive', type=Path)
a = p.parse_args()
with ZipFile(a.archive) as z:
    names = z.namelist()
    datasets = [n for n in names if PurePosixPath(n).name == 'data.xlsx']
    if len(datasets) != 1:
        raise ValueError('Expected exactly one data.xlsx in the validation ZIP')
    prefix = datasets[0][:-len('data.xlsx')]
    files = {datasets[0]: ROOT / 'data/processed/data.xlsx'}
    allowed = {'metrics.json', 'classification_report.csv', 'confusion_matrix.csv', 'training_history.csv', 'test_by_rule.csv', 'test_by_subset.csv', 'test_predictions.csv', 'mean_std.csv', 'seed_results.csv', 'rule_mean_std.csv', 'subset_mean_std.csv'}
    for name in names:
        if name.startswith(prefix + 'results/'):
            rel = PurePosixPath(name[len(prefix+'results/'):])
            if '..' not in rel.parts and not rel.is_absolute() and rel.name in allowed:
                files[name] = ROOT / 'results/local/exp01_baseline' / Path(*rel.parts)
    if sum(PurePosixPath(n).name == 'test_predictions.csv' for n in files) != 40:
        raise ValueError('Expected 40 original prediction files')
    for name, dest in files.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = z.read(name)
        if dest.exists() and dest.read_bytes() != content:
            raise FileExistsError(f'Refusing to replace different file: {dest}')
        dest.write_bytes(content)
print(f'Restored {len(files)} local files; these paths are excluded by Git.')
