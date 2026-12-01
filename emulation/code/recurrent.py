"""Waveform LSTM: previous complete blocks provide causal memory at every sample."""
import torch
from torch import nn
from torch.nn import functional as F

class WaveLSTM(nn.Module):
    block=12
    lag=12
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(self.block,48,batch_first=True)
        self.history=nn.Linear(48,32)
        self.local=nn.Linear(self.lag,32)
        self.output=nn.Sequential(nn.SiLU(),nn.Linear(32,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,x,state=None,tail=None):
        n=x.shape[1]
        if tail is None:
            tail=x.new_zeros(len(x),self.lag-1)
        local=torch.cat([tail,x],dim=1).unfold(1,self.lag,1)
        padded=F.pad(x,(0,(-n)%self.block))
        blocks=padded.reshape(len(x),-1,self.block)
        hidden,new_state=self.lstm(blocks,state)
        first=torch.zeros_like(hidden[:,:1]) if state is None else state[0].transpose(0,1)
        prior=torch.cat([first,hidden[:,:-1]],dim=1)
        context=self.history(prior).repeat_interleave(self.block,dim=1)[:,:n]
        return self.output(context+self.local(local)).transpose(1,2),new_state

@torch.inference_mode()
def predict_recurrent(net,x,mean,sd):
    state=None
    length=1200
    out=[]
    for start in range(0,x.shape[1],length):
        tail=x[:,start-net.lag+1:start] if start else None
        pred,state=net(x[:,start:start+length],state,tail)
        out.append(pred*sd+mean)
    return torch.cat(out,dim=2)
