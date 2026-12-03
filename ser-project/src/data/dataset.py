import librosa
import numpy as np
import torch
from torch.utils.data import Dataset

from src import config as C
from src.data.features import CLIP_LEN

# Default 8-class RAVDESS labels
LABELS = ['neutral', 'calm', 'happy', 'sad', 'angry', 'fearful', 'disgust', 'surprised']

# Canonical aliases across corpora (bidirectional-safe fallback)
EMOTION_NORM = {
    'fear': 'fearful',
    'fearful': 'fear',
    'anger': 'angry',
    'angry': 'anger',
    'joy': 'happy',
    'happy': 'joy',
    'sadness': 'sad',
    'sad': 'sadness',
    'disgust': 'disgust',
    'neutral': 'neutral',
    'calm': 'calm',
    'surprised': 'surprise',
    'surprise': 'surprised',
}

_WAVE_CACHE = {}


def _load_trimmed(rel_path):
    """Load and silence-trim a single audio clip up to 4.0s at C.SAMPLE_RATE."""
    audio_path = C.LOCAL_DIR / rel_path
    y, _ = librosa.load(audio_path, sr=C.SAMPLE_RATE)
    y_trim, _ = librosa.effects.trim(y, top_db=30)
    if len(y_trim) > 0:
        y = y_trim
    max_len = int(C.SAMPLE_RATE * 4.0)
    if len(y) > max_len:
        y = y[:max_len]
    return np.asarray(y, dtype=np.float32)


def preload(paths):
    """Preload and cache trimmed audio waveforms in module-level _WAVE_CACHE."""
    for p in paths:
        if p not in _WAVE_CACHE:
            _WAVE_CACHE[p] = _load_trimmed(p)


class EmotionDataset(Dataset):
    """PyTorch Dataset supporting 8-class RAVDESS and 6-class SER corpora."""

    def __init__(self, df, paths, train=False):
        self.paths = list(paths)
        self.train = train

        df_indexed = df.drop_duplicates('path').set_index('path')
        df_sub = df_indexed.loc[self.paths].reset_index()
        raw_emotions = [str(e).strip().lower() for e in df_sub['emotion'].tolist()]

        unique_emotions = sorted({str(e).strip().lower() for e in df['emotion'].unique()})
        if set(unique_emotions).issubset(set(LABELS)):
            self.label2id = {e: i for i, e in enumerate(LABELS)}
        else:
            self.label2id = {e: i for i, e in enumerate(unique_emotions)}

        self.id2label = {i: e for e, i in self.label2id.items()}
        self.n_classes = len(self.label2id)

        self.y = []
        for e in raw_emotions:
            if e in self.label2id:
                self.y.append(self.label2id[e])
            else:
                alt = EMOTION_NORM.get(e)
                if alt in self.label2id:
                    self.y.append(self.label2id[alt])
                else:
                    raise KeyError(f"Emotion label '{e}' not recognized in label mapping: {list(self.label2id)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        y = _WAVE_CACHE.get(p)
        if y is None:
            y = _load_trimmed(p)
            _WAVE_CACHE[p] = y

        target_len = CLIP_LEN
        if len(y) == 0:
            y = np.zeros(target_len, dtype=np.float32)
        elif len(y) < target_len:
            pad = target_len - len(y)
            left = np.random.randint(0, pad + 1) if self.train else 0
            y = np.pad(y, (left, pad - left), mode='constant')
        elif len(y) > target_len:
            start = np.random.randint(0, len(y) - target_len + 1) if self.train else (len(y) - target_len) // 2
            y = y[start:start + target_len]

        return torch.from_numpy(np.ascontiguousarray(y)).float(), self.y[idx]


# Backward-compatibility alias
SERDataset = EmotionDataset
