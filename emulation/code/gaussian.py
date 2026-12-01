"""Posterior mean for independent outputs of a finite-feature Gaussian process."""
import math
import torch

class FeatureGP(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        for name,tensor in state.items():
            self.register_buffer(name,tensor)

    def basis(self,x):
        z=(x-self.xmean)/self.xsd
        nonlinear=math.sqrt(2/self.phase.numel())*torch.cos(z @ self.omega+self.phase)
        # Independent unit Normal priors for bias, linear and Fourier weights.
        return torch.cat([torch.ones_like(z[:,:1]),z/math.sqrt(z.shape[1]),nonlinear],dim=1)

    def forward(self,x):
        return (self.basis(x) @ self.coef)*self.ysd+self.ymean

    @torch.inference_mode()
    def predict_features(self,array):
        device=self.coef.device
        chunks=[]
        for first in range(0,len(array),16384):
            x=torch.as_tensor(array[first:first+16384],device=device,dtype=self.coef.dtype)
            chunks.append(self(x).cpu())
        return torch.cat(chunks).numpy()
