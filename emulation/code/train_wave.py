from pathlib import Path
import numpy as np
import torch
from network import WaveTCN,predict_wave
WORK=Path(__file__).resolve().parent
DATA=WORK.parent/'data'
OUT=WORK.parent/'pred'
OUT.mkdir(exist_ok=True)

def run(name='TCN'):
    from cnn import WaveCNN
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    torch.backends.cudnn.allow_tf32=True
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x=torch.tensor(np.stack([np.load(DATA/f'x{i}.npy') for i in range(100)]),device=device)
    y=torch.tensor(np.stack([np.load(DATA/f'y{i}.npy') for i in range(100)]),device=device)
    for test in list(range(100))+[None]:
        ids=[i for i in range(100) if i!=test]
        torch.manual_seed(805)
        # Fitted only on training recordings, on the same subsample as the other models.
        stats=np.concatenate([np.load(DATA/f'train{i}.npz')['y'] for i in ids])
        mean=torch.tensor(stats.mean(0,dtype='d'),device=device,dtype=torch.float32)[None,:,None]
        sd=torch.tensor(stats.std(0,dtype='d'),device=device,dtype=torch.float32)[None,:,None]
        ids=torch.tensor(ids,device=device)
        model=(WaveCNN() if name=='CNN' else WaveTCN()).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        steps=320
        sched=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=.003,total_steps=steps,pct_start=.12)
        length=1536
        offsets=torch.arange(length,device=device)
        for _ in range(steps):
            batch=24
            ds=ids[torch.randint(len(ids),(batch,),device=device)]
            ch=torch.randint(38,(batch,),device=device)
            start=torch.randint(x.shape[-1]-length+1,(batch,),device=device)
            ts=start[:,None]+offsets
            inp=x[ds[:,None],ch[:,None],ts]
            idx=ts[:,model.context:]
            targets=torch.stack([y[ds[:,None],ch[:,None],k,idx] for k in range(2)],dim=1)
            pred=model(inp[:,None])[:,:,model.context:]
            loss=(pred-(targets-mean)/sd).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step(); sched.step()
        model.eval()
        if test is None:
            torch.save(dict(weights=model.cpu().state_dict(),mean=mean.cpu(),sd=sd.cpu()),WORK/f'{name.lower()}.pt')
        else:
            pred=predict_wave(model,x[test],mean,sd,device).cpu().numpy()
            np.save(OUT/f'{name}-{test}.part.npy',pred)
            (OUT/f'{name}-{test}.part.npy').rename(OUT/f'{name}-{test}.npy')
        print(name,'completed',test,flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('model',nargs='?',default='TCN',choices=['TCN','CNN'])
    run(parser.parse_args().model)
