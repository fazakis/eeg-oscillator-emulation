"""Ordinary one-dimensional convolutional regressor, without TCN dilations."""
import torch
from torch import nn
from torch.nn import functional as F

class WaveCNN(nn.Module):
    # Shared chunk burn-in with the TCN; actual receptive field is 165 samples.
    context=1024

    def __init__(self):
        super().__init__()
        self.convs=nn.ModuleList([nn.Conv1d(1,16,25),nn.Conv1d(16,16,13),nn.Conv1d(16,16,9)])
        self.head=nn.Sequential(nn.Conv1d(32,32,1),nn.SiLU(),nn.Conv1d(32,2,1))

    def forward(self,x):
        for conv in self.convs:
            x=F.silu(conv(F.pad(x,(conv.kernel_size[0]-1,0))))
        # A trailing one-second average adds context while preserving 120 Hz output.
        cumulative=F.pad(torch.cumsum(x,dim=2),(1,0))
        trailing=(cumulative[:,:,1:]-F.pad(cumulative,(120,0))[:,:,:x.shape[2]])/121
        return self.head(torch.cat([x,trailing],dim=1))
