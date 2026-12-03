import torch.nn as nn

from src.models.ssm import BiMamba


class SE(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, c, r=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(c, c // r),
            nn.ReLU(),
            nn.Linear(c // r, c),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x.mean(dim=(2, 3)))[:, :, None, None]


class DSCBlock(nn.Module):
    """Depthwise-separable 2D conv block with SE attention and configurable time pooling."""

    def __init__(self, cin, cout, tpool=2):
        super().__init__()
        self.dw = nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU()
        self.se = SE(cout)
        self.pool = nn.MaxPool2d((2, tpool))

    def forward(self, x):
        return self.pool(self.se(self.act(self.bn(self.pw(self.dw(x))))))


class DSCNet(nn.Module):
    """DSC-CNN backbone with configurable sequence head ('pool', 'bilstm', 'mamba')."""

    def __init__(self, n_classes=8, head='pool', widths=(32, 64, 128, 256), hidden=128,
                 drop=0.3, tpool=(2, 2, 2, 2)):
        super().__init__()
        self.head = head
        self.n_classes = n_classes
        chans = (3,) + tuple(widths)
        self.encoder = nn.Sequential(
            *[DSCBlock(a, b, tpool=t) for a, b, t in zip(chans[:-1], chans[1:], tpool)]
        )
        c = widths[-1]
        if head == 'bilstm':
            self.rnn = nn.LSTM(
                c, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=drop
            )
            c = hidden * 2
        elif head == 'mamba':
            self.rnn = BiMamba(c)
        elif head != 'pool':
            raise ValueError(f"Unknown head type: {head}")

        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(c, n_classes)

    def forward(self, x):
        z = self.encoder(x).mean(dim=2).transpose(1, 2)  # [B, T, C]
        if self.head == 'bilstm':
            z, _ = self.rnn(z)
        elif self.head == 'mamba':
            z = self.rnn(z)
        return self.fc(self.drop(z.mean(dim=1)))
