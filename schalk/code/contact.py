from common import *
from PIL import Image,ImageDraw
from matplotlib import colormaps
import argparse
def sheet(lo,hi):
    elc=(REPO/'simulation/standard_1005.elc').read_text().splitlines()
    idx=elc.index('Labels');coords=dict(zip([s.upper() for s in elc[idx+1:]],np.array([s.split() for s in elc[elc.index('Positions')+1:idx]],float)))
    entries=[]
    for s in range(lo,hi+1):
        d=dict(np.load(ROOT/f'ica/{s:03d}.npz'))
        for j,c in enumerate(d['cand']):entries.append((s,j,c,d))
    if not entries:return
    img=Image.new('RGB',(960,((len(entries)+2)//3)*117),'white'); pen=ImageDraw.Draw(img)
    for i,(s,j,c,d) in enumerate(entries):
        x=i%3*320; y=i//3*117
        a=d['mix'][:,c]; a=a/max(abs(a)); col=colormaps['RdBu_r']((a+1)/2)
        p=np.array([coords[n] for n in d['lab']])[:,:2]; p=(p-p.min(0))/np.ptp(p,axis=0)
        for (px,py),cc in zip(p,col):
            xx=x+7+int(px*63);yy=y+21+int((1-py)*72)
            pen.ellipse((xx-2,yy-2,xx+2,yy+2), fill=tuple((cc[:3]*255).astype(int)))
        f=d['fs'].item();src=d['source'][j]; pos=np.argmax(abs(src[f:-f]))+f;start=np.clip(pos-2*f,0,len(src)-4*f)
        v=src[start:start+4*f];inds=np.linspace(0,len(v)-1,225).astype(int); vals=v[inds]/max(np.max(abs(v)),1e-9)
        pen.line([(x+82+k,y+56-int(27*z)) for k,z in enumerate(vals)],fill='#172f4a',width=1)
        pen.text((x+4,y+2),f"S{s:03} ic{c}   V/H {d['corr'][c,0]:.2f}/{d['corr'][c,1]:.2f}   slow {d['low'][c]:.2f}",fill='black')
        pen.line((x,y+111,x+318,y+111),fill='#cccccc')
    img.save(WORK/f'qc-{lo:03}.png')
if __name__=='__main__':
    import sys
    lo=int(sys.argv[1]);sheet(lo,min(lo+9,109))
