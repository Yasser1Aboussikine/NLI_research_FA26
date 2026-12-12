#!/usr/bin/env python3
"""Reproducible DarijaNLI fine-tuning. Run from any working directory.

Requires <project_root>/data/processed/data.xlsx (local input). Output defaults to an ignored local directory.
Optional external evaluation: --drug-test <csv|xlsx> with premise,hypothesis,label.
"""
import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)

MODELS = {
    "xlm_roberta_base": "FacebookAI/xlm-roberta-base",
    "darijabert": "SI2M-Lab/DarijaBERT",
    "marbert": "UBC-NLP/MARBERT",
    "arabert": "aubmindlab/bert-base-arabertv02",

    "marbertv2": "UBC-NLP/MARBERTv2",
    "camelbert_da": "CAMeL-Lab/bert-base-arabic-camelbert-da",
    "mdeberta_v3": "microsoft/mdeberta-v3-base",
    "arabicbert": "asafaya/bert-base-arabic",
}
LABEL2ID = {'entailment': 0, 'contradiction': 1, 'neutral': 2}
ID2LABEL = {v:k for k,v in LABEL2ID.items()}
LABEL_NAMES = [ID2LABEL[i] for i in range(len(ID2LABEL))]
SPLITS = ('train', 'dev', 'test')


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices = MODELS, required = True)
    p.add_argument('--seeds', type = int, nargs = '+', default = [42, 43, 44, 45, 46])
    p.add_argument('--epochs', type = int, default = 10)
    p.add_argument('--batch-size', type = int, default = 16)
    p.add_argument('--lr', type = float, default = 2e-5)
    p.add_argument('--max-length', type = int, default = 128)
    p.add_argument('--gpu', type = int, default = 0)
    p.add_argument('--data', type = Path, default = Path(__file__).resolve().parents[1] / 'data' / 'processed' / 'data.xlsx')
    p.add_argument('--output', type = Path, default = Path(__file__).resolve().parents[1] / 'results' / 'local' / 'exp01_baseline')
    p.add_argument('--drug-test', type = Path, default = None, help = 'Optional independent labeled drug test file (CSV or XLSX)')
    p.add_argument('--arabert-preprocess', action = 'store_true', help = 'Apply original arabert preprocessor (installed via pip install arabert)')
    return p.parse_args()


def load_table(path, require_splits):

    if not path.exists():
        raise FileNotFoundError(f'Missing dataset: {path}')
    data = pd.read_csv(path) if path.suffix.lower() == '.csv' else pd.read_excel(path)
    mandatory = ['premise', 'hypothesis', 'label'] + (['pair_id', 'split', 'rule', 'subset', 'post_id'] if require_splits else [])
    missing = set(mandatory).difference(data.columns)

    if missing:
        raise ValueError(f'{path} missing required columns: {sorted(missing)}')
    label = data['label'].astype(str).str.strip().str.lower()
    valid = label.isin(LABEL2ID)

    if require_splits:
        split = data['split'].astype(str).str.strip().str.lower()
        valid &= split.isin(SPLITS)
    print(f'{path}: {len(data)} rows; excluded {int((~valid).sum())} invalid label/split rows')

    if (~valid).sum() > 1:
        raise ValueError('More than one invalid row detected; inspect before proceeding')
    data = data.loc[valid].copy()
    data['label'] = label.loc[valid]

    if require_splits:
        data['split'] = split.loc[valid]

        if data['pair_id'].duplicated().any():
            raise ValueError('Duplicate pair IDs detected')

        if set(data['split'].unique()) != set(SPLITS):
            raise ValueError('Expected train/dev/test splits')
    for col in ('premise', 'hypothesis'):

        if data[col].isna().any() or (data[col].astype(str).str.strip() == '').any():
            raise ValueError(f'Blank or missing {col}')
        data[col] = data[col].astype(str).str.strip()
    return data.reset_index(drop = True)


def leakage_check(df):
    report = {}
    for field in ('premise', 'post_id'):
        sets = {s:set(df.loc[df.split == s, field].dropna().astype(str)) for s in SPLITS}
        report[field] = {f'{a}_{b}': len(sets[a] & sets[b]) for a,b in [('train','dev'),('train','test'),('dev','test')]}
    print('Cross-split overlap (investigate any nonzero values):', json.dumps(report, indent = 2))
    return report


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PairDataset(Dataset):

    def __init__(self, data, tokenizer, max_length):
        self.encoded = tokenizer(data.premise.tolist(), data.hypothesis.tolist(), truncation = True, max_length = max_length)
        self.labels = [LABEL2ID[x] for x in data.label]

    def __len__(self): return len(self.labels)

    def __getitem__(self, i):
        return {**{k:v[i] for k,v in self.encoded.items()}, 'labels':self.labels[i]}


def evaluate(model, loader, device):
    model.eval()
    actual = []
    predicted = []
    losses = []
    with torch.inference_mode():
        for batch in loader:
            batch = {k:v.to(device) for k,v in batch.items()}
            output = model(**batch)
            losses.append(output.loss.item())
            actual.extend(batch['labels'].cpu().tolist())
            predicted.extend(output.logits.argmax(dim = -1).cpu().tolist())
    return {'accuracy':accuracy_score(actual,predicted), 'macro_f1':f1_score(actual,predicted,labels = list(ID2LABEL),average = 'macro',zero_division = 0), 'loss':float(np.mean(losses))}, actual, predicted


def metrics_by_group(frame, group_col):
    rows = []
    for key, subset in frame.groupby(group_col, dropna = False):
        rows.append({group_col:str(key),'n':len(subset), 'accuracy':accuracy_score(subset.gold_id,subset.pred_id),
                     'macro_f1':f1_score(subset.gold_id,subset.pred_id,labels = list(ID2LABEL),average = 'macro',zero_division = 0)})
    return pd.DataFrame(rows)


def preprocess_text(df, processor):
    df = df.copy()
    for field in ('premise','hypothesis'):
        df[field] = df[field].map(processor.preprocess)
    return df


def main():
    a = get_args()

    if a.epochs < 1 or a.batch_size < 1:
        raise ValueError('epochs and batch-size must be positive')

    if len(set(a.seeds)) != len(a.seeds):
        raise ValueError('Seeds must be unique')

    if a.arabert_preprocess and a.model != 'arabert':
        raise ValueError('AraBERT preprocessing is only for arabert')
    device = torch.device(f'cuda:{a.gpu}' if torch.cuda.is_available() else 'cpu')

    if device.type == 'cuda' and a.gpu >= torch.cuda.device_count():
        raise ValueError(f'GPU {a.gpu} unavailable')
    df = load_table(a.data, True)
    overlap = leakage_check(df)
    external = load_table(a.drug_test, False) if a.drug_test else None
    preproc = None

    if a.model == 'arabert' and a.arabert_preprocess:
        from arabert.preprocess import ArabertPreprocessor
        preproc = ArabertPreprocessor(model_name = MODELS[a.model])
        df = preprocess_text(df,preproc)

        if external is not None:
            external = preprocess_text(external,preproc)
    version_info = {'python':platform.python_version(), 'torch':torch.__version__, 'transformers':transformers.__version__,
                  'numpy':np.__version__, 'pandas':pd.__version__, 'sklearn':sklearn.__version__,
                  'cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(device) if device.type == 'cuda' else None}
    for seed in a.seeds:
        seed_everything(seed)
        output = a.output/a.model/f'seed_{seed}'
        output.mkdir(parents = True,exist_ok = True)
        print(f'\n=== {a.model} seed {seed}, device {device}, output {output} ===',flush = True)
        start = time.time()
        tokenizer = AutoTokenizer.from_pretrained(MODELS[a.model])
        model = AutoModelForSequenceClassification.from_pretrained(MODELS[a.model],num_labels = 3,id2label = ID2LABEL,label2id = LABEL2ID).to(device)
        collator = DataCollatorWithPadding(tokenizer)
        loader = {s: DataLoader(PairDataset(df.loc[df.split == s].reset_index(drop = True),tokenizer,a.max_length),
                              batch_size = a.batch_size,shuffle = (s=='train'),collate_fn = collator) for s in SPLITS}
        opt = torch.optim.AdamW(model.parameters(),lr = a.lr)
        total_steps = len(loader['train'])*a.epochs
        scheduler = get_linear_schedule_with_warmup(opt,num_warmup_steps = max(1,int(.1*total_steps)),num_training_steps = total_steps)
        best = -1.0
        history = []
        best_epoch = None

        if device.type=='cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1,a.epochs+1):
            model.train()
            total_loss = 0
            for batch in loader['train']:
                batch = {k:v.to(device) for k,v in batch.items()}
                opt.zero_grad(set_to_none = True)
                loss = model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step()
                scheduler.step()
                total_loss+=float(loss.item())
            dev_score,_,_ = evaluate(model,loader['dev'],device)
            hist = {'epoch':epoch,'train_loss':total_loss/len(loader['train']), **{f'dev_{k}':v for k,v in dev_score.items()}}
            history.append(hist)
            print(hist,flush = True)

            if dev_score['macro_f1'] > best:
                best = dev_score['macro_f1']
                best_epoch = epoch
                model.save_pretrained(output/'best_model',safe_serialization = True)
                tokenizer.save_pretrained(output/'best_model')
        pd.DataFrame(history).to_csv(output/'training_history.csv',index = False)
        # Evaluate ONLY the best checkpoint rather than last epoch.
        del model
        torch.cuda.empty_cache() if device.type=='cuda' else None
        model = AutoModelForSequenceClassification.from_pretrained(output/'best_model').to(device)
        test_scores,truth,preds = evaluate(model,loader['test'],device)
        prediction_df = df.loc[df.split=='test'].reset_index(drop = True).copy()
        prediction_df['gold_id'] = truth
        prediction_df['pred_id'] = preds
        prediction_df['prediction'] = [ID2LABEL[p] for p in preds]
        prediction_df.to_csv(output/'test_predictions.csv',index = False)
        pd.DataFrame(classification_report(truth,preds,labels = list(ID2LABEL),target_names = LABEL_NAMES,zero_division = 0,output_dict = True)).T.to_csv(output/'classification_report.csv')
        pd.DataFrame(confusion_matrix(truth,preds,labels = list(ID2LABEL)),index = LABEL_NAMES,columns = LABEL_NAMES).to_csv(output/'confusion_matrix.csv')
        for col in ['subset','rule']:
            metrics_by_group(prediction_df,col).to_csv(output/f'test_by_{col}.csv',index = False)
        external_scores = None

        if external is not None:
            extloader = DataLoader(PairDataset(external,tokenizer,a.max_length),batch_size = a.batch_size,shuffle = False,collate_fn = collator)
            external_scores,ext_truth,ext_pred = evaluate(model,extloader,device)
            ext_results = external.copy()
            ext_results['gold_id'] = ext_truth
            ext_results['pred_id'] = ext_pred
            ext_results['prediction'] = [ID2LABEL[p] for p in ext_pred]
            ext_results.to_csv(output/'drug_test_predictions.csv',index = False)
        config = {'model':a.model,'model_id':MODELS[a.model],'seed':seed,'epochs':a.epochs,'batch_size':a.batch_size,
                'learning_rate':a.lr,'max_length':a.max_length,'best_epoch':best_epoch,
                'best_dev_macro_f1':best, 'test':test_scores,'drug_test':external_scores,
                'seconds':time.time()-start,'train_examples':int((df.split=='train').sum()),
                'dev_examples':int((df.split=='dev').sum()),'test_examples':int((df.split=='test').sum()),
                'split_overlap':overlap,'arabert_preprocess':bool(preproc),'versions':version_info,
                'peak_cuda_memory_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None}
        (output/'metrics.json').write_text(json.dumps(config,indent = 2,ensure_ascii = False),encoding = 'utf-8')
        print(f'Seed {seed} TEST accuracy={test_scores["accuracy"]:.4f}, macro-F1={test_scores["macro_f1"]:.4f}',flush = True)
        del model

        if device.type=='cuda':
            torch.cuda.empty_cache()
    # Aggregate existing completed requested seed runs.
    records = []
    for seed in a.seeds:
        file = a.output/a.model/f'seed_{seed}'/'metrics.json'

        if file.exists():
            row = json.loads(file.read_text())
            records.append({'model':a.model,'seed':seed,'test_accuracy':row['test']['accuracy'],
                            'test_macro_f1':row['test']['macro_f1'],'best_dev_macro_f1':row['best_dev_macro_f1'],'best_epoch':row['best_epoch']})

    if records:
        summary = pd.DataFrame(records)
        summary.to_csv(a.output/a.model/'seed_results.csv',index = False)
        summary[['test_accuracy','test_macro_f1','best_dev_macro_f1']].agg(['mean','std']).to_csv(a.output/a.model/'mean_std.csv')
        print('\n',summary.to_string(index = False),'\nMean/std:\n',summary[['test_accuracy','test_macro_f1','best_dev_macro_f1']].agg(['mean','std']))
        for grouping in ('subset', 'rule'):
            all_groups = []
            for seed in a.seeds:
                path = a.output/a.model/f'seed_{seed}'/f'test_by_{grouping}.csv'

                if path.exists():
                    scores = pd.read_csv(path)
                    scores['seed'] = seed
                    all_groups.append(scores)

            if all_groups:
                pd.concat(all_groups,ignore_index = True).groupby(grouping,dropna = False).agg(
                    n = ('n','first'),runs = ('seed','nunique'),
                    accuracy_mean = ('accuracy','mean'),accuracy_std = ('accuracy','std'),
                    macro_f1_mean = ('macro_f1','mean'),macro_f1_std = ('macro_f1','std')
                ).reset_index().to_csv(a.output/a.model/f'{grouping}_mean_std.csv',index = False)

if __name__=='__main__':
    main()
