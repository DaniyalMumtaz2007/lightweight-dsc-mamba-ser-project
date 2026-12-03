import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader

from src import config as C
from src.data.dataset import EmotionDataset, preload
from src.data.features import LogMelDelta
from src.eval import metrics
from src.models.dsc_cnn import DSCNet
from src.train.losses import get_loss_fn

MODELS = {
    'dsc_pool': dict(head='pool', tpool=(2, 2, 2, 2)),
    'dsc_bilstm': dict(head='bilstm', tpool=(2, 2, 2, 2)),
    'dsc_mamba': dict(head='mamba', tpool=(2, 2, 2, 2)),
    'dsc_bilstm_t4': dict(head='bilstm', tpool=(1, 1, 2, 2)),
    'dsc_mamba_t4': dict(head='mamba', tpool=(1, 1, 2, 2)),
}


def set_seed(seed=C.SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_name, n_classes=8):
    if model_name not in MODELS:
        raise ValueError(f"Unknown model architecture: {model_name}")
    return DSCNet(n_classes=n_classes, **MODELS[model_name])


class SpecAug(nn.Module):
    """SpecAugment frequency and time masking module."""

    def __init__(self, freq_mask=8, time_mask=20):
        super().__init__()
        self.freq = torchaudio.transforms.FrequencyMasking(freq_mask, iid_masks=True)
        self.time = torchaudio.transforms.TimeMasking(time_mask, iid_masks=True)

    def forward(self, x):
        return self.time(self.freq(x))


def _make_amp(device):
    """Create AMP autocast helper and GradScaler compatible across PyTorch versions."""
    use_amp = device.type == 'cuda'
    if hasattr(torch, 'amp') and hasattr(torch.amp, 'GradScaler'):
        scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        autocast_fn = lambda: torch.amp.autocast('cuda', dtype=torch.float16, enabled=use_amp)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
        autocast_fn = lambda: torch.cuda.amp.autocast(enabled=use_amp)
    return scaler, autocast_fn


def fit(model_name='dsc_pool', split='speaker_5fold', fold=0, corpus='ravdess',
        epochs=60, lr=1e-3, weight_decay=1e-2, batch_size=32,
        name=None, tag='', loss_type='ce', seed=None, who='hassan',
        resume=False, **kwargs):
    # Support legacy keyword aliases ('model', 'loss', 'batch', 'wd')
    model_name = kwargs.get('model', model_name)
    loss_type = kwargs.get('loss', loss_type)
    batch_size = kwargs.get('batch', batch_size)
    weight_decay = kwargs.get('wd', weight_decay)

    run_seed = C.SEED + fold if seed is None else seed
    set_seed(run_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Load Metadata and Splits
    df = pd.read_csv(C.META_DIR / f'{corpus}.csv')
    with open(C.SPLITS_DIR / f'{split}_{corpus}.json') as f:
        split_data = json.load(f)

    fold_info = split_data['folds'][fold]
    train_paths = fold_info['train']
    val_paths = fold_info['val']
    test_paths = fold_info['test']

    # 2. Preload audio into RAM
    preload(train_paths + val_paths + test_paths)

    # 3. Create Datasets and Loaders
    train_ds = EmotionDataset(df, train_paths, train=True)
    val_ds = EmotionDataset(df, val_paths, train=False)
    test_ds = EmotionDataset(df, test_paths, train=False)

    n_classes = len(set(train_ds.y + val_ds.y + test_ds.y))
    n_workers = 0 if os.name == 'nt' else 2
    pin_mem = device.type == 'cuda'

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=n_workers, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=n_workers, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=n_workers, pin_memory=pin_mem)

    # 4. Initialize Architecture, Optimizer, Loss, and AMP
    model = build_model(model_name, n_classes=n_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    featext = LogMelDelta().to(device)
    specaug = SpecAug().to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = get_loss_fn(loss_type, train_ds.y, n_classes, device)
    scaler, autocast_ctx = _make_amp(device)

    run_name = name or f"v1_{model_name}_{corpus}_{split}-f{fold}{('_' + tag) if tag else ''}"
    exp_dir = C.EXPERIMENTS_DIR / run_name
    ckpt_dir = exp_dir / 'checkpoints'
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_uar = -1.0
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for wav, target in train_loader:
            wav = wav.to(device, non_blocking=pin_mem)
            target = target.to(device, non_blocking=pin_mem)
            optimizer.zero_grad(set_to_none=True)

            with autocast_ctx():
                feats = specaug(featext(wav))
                logits = model(feats)
                loss = loss_fn(logits, target)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * len(target)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == target).sum().item()
            total += len(target)

        scheduler.step()
        train_loss = total_loss / total
        train_wa = correct / total

        # Validation Evaluation
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for wav, target in val_loader:
                wav = wav.to(device, non_blocking=pin_mem)
                with autocast_ctx():
                    feats = featext(wav)
                    logits = model(feats)
                val_preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
                val_targets.extend(target.tolist())

        val_scores = metrics.compute(val_targets, val_preds, n_classes)
        val_uar = val_scores['uar']

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'train_wa': train_wa,
            'val_wa': val_scores['wa'],
            'val_uar': val_uar,
            'val_macro_f1': val_scores['macro_f1'],
        })

        if val_uar > best_val_uar:
            best_val_uar = val_uar
            torch.save(
                {'model': model.state_dict(), 'epoch': epoch, 'val_uar': val_uar},
                ckpt_dir / 'best.pt',
            )

    # Test Evaluation with best checkpoint
    best_ckpt = torch.load(ckpt_dir / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt['model'])
    model.eval()

    test_preds, test_targets = [], []
    with torch.no_grad():
        for wav, target in test_loader:
            wav = wav.to(device, non_blocking=pin_mem)
            with autocast_ctx():
                feats = featext(wav)
                logits = model(feats)
            test_preds.extend(torch.argmax(logits, dim=1).cpu().tolist())
            test_targets.extend(target.tolist())

    test_scores = metrics.compute(test_targets, test_preds, n_classes)

    # Save log & metrics
    pd.DataFrame(history).to_csv(exp_dir / 'log.csv', index=False)
    metrics_summary = {
        'run': run_name,
        'who': who,
        'model': model_name,
        'corpus': corpus,
        'split': split,
        'fold': fold,
        'seed': run_seed,
        'loss': loss_type,
        'mixup': 0.0,
        'best_epoch': best_ckpt['epoch'],
        'val_uar': best_val_uar,
        'test_wa': test_scores['wa'],
        'test_uar': test_scores['uar'],
        'test_macro_f1': test_scores['macro_f1'],
        'params': n_params,
        'confusion': test_scores['confusion'],
    }
    with open(exp_dir / 'metrics.json', 'w') as f:
        json.dump(metrics_summary, f, indent=2)

    print(f"[{run_name}] Finished! Val UAR: {best_val_uar:.3f} | Test UAR: {test_scores['uar']:.3f}")
    return metrics_summary
