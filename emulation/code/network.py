import torch
from torch import nn
import torch.nn.functional as F

class WaveTCN(nn.Module):
    """Dilated causal waveform encoder, multiscale trailing pooling and two heads."""
    context=1024
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList([nn.Conv1d(1,16,7),nn.Conv1d(16,16,5,dilation=3),nn.Conv1d(16,16,5,dilation=9)])
        self.head=nn.Sequential(nn.Conv1d(16*5,40,1),nn.SiLU(),nn.Conv1d(40,2,1))
    def forward(self,x):
        for i,layer in enumerate(self.blocks):
            h=F.silu(layer(F.pad(x,((layer.kernel_size[0]-1)*layer.dilation[0],0))))
            x=h if i==0 else x+h
        sums=F.pad(torch.cumsum(x,dim=2),(1,0))
        parts=[x]
        for length in (15,61,241,961):
            prev=F.pad(sums,(length-1,0))[:,:,:x.shape[-1]]
            parts.append((sums[:,:,1:]-prev)/length)
        return self.head(torch.cat(parts,dim=1))

@torch.inference_mode()
def predict_wave(model,x,mean,sd,device):
    """x is channel x time; context overlaps, output samples never overlap."""
    n=x.shape[-1]
    result=torch.empty((x.shape[0],2,n),device=device)
    for start in range(0,n,4096):
        left=max(start-model.context,0)
        end=min(start+4096,n)
        pred=model(x[:,None,left:end])[:,:,start-left:]
        result[:,:,start:end]=pred*sd+mean
    return result
