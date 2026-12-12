"""Export label-only artifacts from original local runs for public sharing."""
from pathlib import Path
import pandas as pd
import shutil
ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / 'results/local/exp01_baseline'
PUBLIC = ROOT / 'results/exp01_baseline'
raw = pd.read_excel(ROOT / 'data/processed/data.xlsx')
valid = raw.label.astype(str).str.strip().str.lower().isin(['entailment','contradiction','neutral']) & raw.split.astype(str).str.strip().str.lower().isin(['train','dev','test'])
assert valid.sum() == 954 and len(list(LOCAL.glob('*/seed_*/test_predictions.csv'))) == 40
raw.loc[valid, ['pair_id','label','rule','subset','split']].to_csv(ROOT/'data/processed/exp01_pair_metadata.csv', index=False)
allowed = {'metrics.json', 'classification_report.csv', 'confusion_matrix.csv', 'training_history.csv', 'test_by_rule.csv', 'test_by_subset.csv', 'test_predictions.csv', 'mean_std.csv', 'seed_results.csv', 'rule_mean_std.csv', 'subset_mean_std.csv'}
for path in LOCAL.rglob('*'):
    if not path.is_file() or path.name not in allowed: continue
    dest = PUBLIC / path.relative_to(LOCAL)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if path.name == 'test_predictions.csv':
        pd.read_csv(path)[['pair_id','label','rule','subset','split','gold_id','pred_id','prediction']].to_csv(dest,index=False)
    else:
        shutil.copy2(path,dest)
print('Export complete. Review git diff before committing.')
