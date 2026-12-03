import json
import numpy as np
import pandas as pd
from src import config as C


def speaker_folds(df, k=5, seed=C.SEED):
    rng = np.random.RandomState(seed)
    order = []
    
    genders = sorted(df.gender.unique())
    if len(genders) > 1 and 'Unknown' not in genders:
        for g in genders:
            spk = sorted(df[df.gender == g].speaker.unique())
            order += [str(s) for s in rng.permutation(spk)]
    else:
        spk = sorted(df.speaker.unique())
        order = [str(s) for s in rng.permutation(spk)]
        
    folds = [[] for _ in range(k)]
    for i, s in enumerate(order):
        folds[i % k].append(s)
        
    res = {'folds': []}
    for fold in range(k):
        test_spk = folds[fold]
        val_spk = folds[(fold + 1) % k]
        train_spk = [s for f in range(k) if f not in (fold, (fold + 1) % k) for s in folds[f]]
        
        res['folds'].append({
            'fold': fold,
            'train': df[df.speaker.isin(train_spk)].path.tolist(),
            'val': df[df.speaker.isin(val_spk)].path.tolist(),
            'test': df[df.speaker.isin(test_spk)].path.tolist(),
            'test_speakers': test_spk
        })
    return res


def random_splits(df, k=5, seed=C.SEED):
    res = {'folds': []}
    for fold in range(k):
        rng = np.random.RandomState(seed + fold)
        train_idx, val_idx, test_idx = [], [], []
        
        for emo in sorted(df.emotion.unique()):
            idx = df[df.emotion == emo].index.tolist()
            shuf = rng.permutation(idx).tolist()
            n = len(shuf)
            n_te = int(round(0.20 * n))
            n_va = int(round(0.20 * n))
            
            test_idx += shuf[:n_te]
            val_idx += shuf[n_te:n_te + n_va]
            train_idx += shuf[n_te + n_va:]
            
        res['folds'].append({
            'fold': fold,
            'train': df.loc[train_idx, 'path'].tolist(),
            'val': df.loc[val_idx, 'path'].tolist(),
            'test': df.loc[test_idx, 'path'].tolist(),
            'test_speakers': sorted(df.loc[test_idx, 'speaker'].unique().tolist())
        })
    return res


def audit(df, split_dict, corpus, split_type):
    for f in split_dict['folds']:
        tr, va, te = set(f['train']), set(f['val']), set(f['test'])
        assert not (tr & va), f"Train/Val overlap in fold {f['fold']}"
        assert not (tr & te), f"Train/Test overlap in fold {f['fold']}"
        assert not (va & te), f"Val/Test overlap in fold {f['fold']}"
        
        if 'speaker' in split_type:
            def spks(paths):
                return set(df[df.path.isin(paths)].speaker)
            str_s, sva_s, ste_s = spks(tr), spks(va), spks(te)
            assert not (str_s & sva_s), f"Speaker Train/Val overlap in fold {f['fold']}"
            assert not (str_s & ste_s), f"Speaker Train/Test overlap in fold {f['fold']}"
            assert not (sva_s & ste_s), f"Speaker Val/Test overlap in fold {f['fold']}"


def build_and_save(df, corpus):
    spk = speaker_folds(df)
    audit(df, spk, corpus, 'speaker_5fold')
    (C.SPLITS_DIR / f'speaker_5fold_{corpus}.json').write_text(json.dumps(spk, indent=2))
    
    rnd = random_splits(df)
    audit(df, rnd, corpus, 'random_5x')
    (C.SPLITS_DIR / f'random_5x_{corpus}.json').write_text(json.dumps(rnd, indent=2))
    print(f"Audited and saved speaker_5fold and random_5x splits for {corpus}!")
