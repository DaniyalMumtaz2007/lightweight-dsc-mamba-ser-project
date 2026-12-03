import torch
import torch.nn as nn
import torchaudio
from src import config as C


# ── Constants ───
CLIP_SEC = 3.0
CLIP_LEN = int(C.SAMPLE_RATE * CLIP_SEC)
N_MELS = 64


# ── Log-mel + deltas ───
class LogMelDelta(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=C.SAMPLE_RATE, n_fft=1024, win_length=400, hop_length=256,
            n_mels=N_MELS, f_min=20, f_max=8000)
        self.db = torchaudio.transforms.AmplitudeToDB(stype='power', top_db=80)

    @torch.no_grad()
    def forward(self, wav):
        with torch.autocast(device_type='cuda', enabled=False):
            x = self.db(self.mel(wav.float()))
            x = (x - x.mean(dim=(1, 2), keepdim=True)) / (x.std(dim=(1, 2), keepdim=True) + 1e-5)
            d1 = torchaudio.functional.compute_deltas(x)
            d2 = torchaudio.functional.compute_deltas(d1)
        return torch.stack([x, d1, d2], dim=1)
