"""PyTorch version of the autoencoder, used for training only."""
import torch
from torch import nn

from .ae import NumpyAE
from .sim import F


class LSTMAE(nn.Module):
    def __init__(self, f=F, h=32):
        super().__init__()
        self.enc = nn.LSTM(f, h, batch_first=True)
        self.dec = nn.LSTM(h, h, batch_first=True)
        self.out = nn.Linear(h, f)

    def forward(self, x):
        _, (z, _) = self.enc(x)
        z = z[-1].unsqueeze(1).expand(-1, x.size(1), -1)
        y, _ = self.dec(z)
        return self.out(y)

    def to_numpy(self):
        return NumpyAE({k: v.detach().cpu().numpy() for k, v in self.state_dict().items()})
