from pathlib import Path
import numpy as np
import torch
from recurrent import WaveLSTM,predict_recurrent

WORK=Path(__file__).resolve().parent
DATA=WORK.parent/'data'
OUT=WORK.parent/'pred'

def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    x=torch.tensor(np.stack([np.load(DATA/f'x{i}.npy') for i in range(100)]),device=device)
    y=torch.tensor(np.stack([np.load(DATA/f'y{i}.npy') for i in range(100)]),device=device)
    for test in [*range(100),None]:
        torch.manual_seed(1805)
        ids=[d for d in range(100) if d!=test]
        target=np.concatenate([np.load(DATA/f'train{d}.npz')['y'] for d in ids])
        def tensor(v):
            return torch.tensor(v,dtype=torch.float32,device=device)[None,:,None]
        mean=tensor(target.mean(0,dtype='d')); sd=tensor(target.std(0,dtype='d'))
        ids=torch.tensor(ids,device=device)
        net=WaveLSTM().to(device)
        steps=400
        opt=torch.optim.AdamW(net.parameters(),lr=.002)
        schedule=torch.optim.lr_scheduler.OneCycleLR(opt,.003,steps,pct_start=.12)
        offset=torch.arange(1536,device=device)
        for _ in range(steps):
            ds=ids[torch.randint(len(ids),(24,),device=device)]
            ch=torch.randint(38,(24,),device=device)
            start=torch.randint((x.shape[-1]-1536)//12+1,(24,),device=device)*12
            index=start[:,None]+offset
            pred,_=net(x[ds[:,None],ch[:,None],index])
            ti=index[:,1024:]
            truth=torch.stack([y[ds[:,None],ch[:,None],k,ti] for k in range(2)],dim=1)
            loss=(pred[:,:,1024:]-(truth-mean)/sd).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step();schedule.step()
        net.eval()
        if test is None:
            torch.save(dict(weights=net.cpu().state_dict(),mean=mean.cpu(),sd=sd.cpu()),WORK/'lstm.pt')
        else:
            pred=predict_recurrent(net,x[test],mean,sd).cpu().numpy()
            np.save(OUT/f'LSTM-{test}.partial.npy',pred)
            (OUT/f'LSTM-{test}.partial.npy').rename(OUT/f'LSTM-{test}.npy')
        print('LSTM completed',test,flush=True)

if __name__=='__main__': run()
