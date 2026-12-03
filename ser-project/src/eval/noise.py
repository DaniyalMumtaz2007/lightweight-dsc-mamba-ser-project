import json
import math
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from src import config as C
from src.data.dataset import EmotionDataset, LABELS, preload
from src.data.features import LogMelDelta
from src.eval import metrics
from src.train.trainer import build_model


# ── Noise Synthesizers ───
def add_awgn(w, snr_db):
    if snr_db is None:
        return w
    sig_power = w.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8)
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = torch.randn_like(w) * noise_power.sqrt()
    return w + noise


def add_babble(w, snr_db, n_speakers=4):
    if snr_db is None:
        return w
    B, N = w.shape
    perm = torch.stack([torch.randperm(B) for _ in range(n_speakers)], dim=0)
    babble = sum(w[perm[k]] for k in range(n_speakers)) / math.sqrt(n_speakers)
    babble_power = babble.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8)
    sig_power = w.pow(2).mean(dim=-1, keepdim=True).clamp(min=1e-8)
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    babble_scaled = babble * (target_noise_power / babble_power).sqrt()
    return w + babble_scaled


# ── Evaluation Under Noise ───
@torch.no_grad()
def eval_noise(model_name, run_name, noise_type='clean', snr_db=None, split='speaker_5fold', fold=0):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckdir = C.EXPERIMENTS_DIR / run_name / 'checkpoints'
    best_path = ckdir / 'best.pt'
    if not best_path.exists():
        return None

    model = build_model(model_name).to(dev)
    ck = torch.load(best_path, map_location=dev)
    model.load_state_dict(ck['model'])
    model.eval()

    feats = LogMelDelta().to(dev)
    df = pd.read_csv(C.META_DIR / 'ravdess.csv')
    split_info = json.loads((C.SPLITS_DIR / f'{split}_ravdess.json').read_text())['folds'][fold]
    preload(split_info['test'])

    ds = EmotionDataset(df, split_info['test'], train=False)
    dl = DataLoader(ds, batch_size=32, shuffle=False)

    ys, ps = [], []
    for w, y in dl:
        w = w.to(dev)
        if noise_type == 'awgn':
            w = add_awgn(w, snr_db)
        elif noise_type == 'babble':
            w = add_babble(w, snr_db)
        
        x = feats(w)
        with torch.autocast('cuda', dtype=torch.float16, enabled=(dev == 'cuda')):
            out = model(x)
        
        ys += y.tolist()
        ps += out.argmax(1).cpu().tolist()

    res = metrics.compute(ys, ps, len(LABELS))
    return dict(model=model_name, run=run_name, split=split, fold=fold,
                noise=noise_type, snr=snr_db if snr_db is not None else 999,
                uar=res['uar'], wa=res['wa'], macro_f1=res['macro_f1'])


# ── Multi-SNR Benchmark Runner ───
def benchmark_noise(models, split='speaker_5fold', folds=range(5), tag=''):
    conditions = [('clean', None)] + [(n, snr) for n in ['awgn', 'babble'] for snr in [20, 10, 0]]
    rows = []
    for model in models:
        for f in folds:
            name = f'v1{tag}_{model}_ravdess_{split}-f{f}_s{C.SEED}'
            for noise_type, snr in conditions:
                r = eval_noise(model, name, noise_type=noise_type, snr_db=snr, split=split, fold=f)
                if r is not None:
                    rows.append(r)
    return pd.DataFrame(rows)
