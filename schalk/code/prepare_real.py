from concurrent.futures import ProcessPoolExecutor
import time,json
from common import *
from features import preprocess
from simulation import calibrate,track
DATA=ROOT/'prepared'
DATA.mkdir(exist_ok=True)
def prepare(s):
    out=DATA/f'meta{s}.json'
    if out.exists():return
    while True:
        rows=[list(map(int,line.split())) for line in (WORK/'reviewed.txt').read_text().splitlines() if line.strip()]
        choices={row[0]:row[1:] for row in rows}
        if s in choices and (ROOT/f'edf/S{s:03d}/S{s:03d}R14.edf').exists():break
        time.sleep(2)
    d=dict(np.load(ROOT/f'ica/{s:03d}.npz')); sel=choices[s]
    assert set(sel)<=set(d['cand'])
    segments=[];lengths=[];native=[]
    for r in range(3,15):
        raw,lab,fs=read_run(s,r)
        assert list(d['lab'])==lab
        native.append(fs)
        if sel:
            raw-=d['mix'][:,sel]@(d['unmix'][sel]@(raw-d['mu'][:,None]))
        # Calibrate and score on disjoint segments; no filtering across test boundaries.
        if r==3:
            cal=preprocess(raw[:,:60*fs],fs)
            assert cal.shape==(64,7200)
            raw=raw[:,60*fs:]
        segment=preprocess(raw,fs)
        segments.append(segment);lengths.append(segment.shape[1])
    rms=float(np.sqrt(np.mean(cal.astype('d')**2)));gain=float((WORK/'synth-rms.txt').read_text())/rms
    p=calibrate(cal.astype('d')*gain,120,42000+s)
    test=np.concatenate(segments,axis=1);test*=gain
    # Reset both teacher and models for each independent run / scored R03 segment.
    target=np.empty((64,2,test.shape[1]),dtype='f4')
    start=0
    for length in lengths:
        end=start+length
        for c,row in enumerate(test[:,start:end]):target[c,:,start:end]=track(row,120,p,True)
        start=end
    assert np.isfinite(target).all() and np.isfinite(test).all()
    np.save(DATA/f'x{s}.npy',test);np.save(DATA/f'y{s}.npy',target)
    out.write_text(json.dumps(dict(subject=s,lengths=lengths,gain=gain,raw_rms=rms,params=p.tolist(),selected=sel,labels=lab,native=native)))
    print('Prepared',s,flush=True)
if __name__=='__main__':
    vals=[]
    for i in range(100):
        a=np.load(MODELS.parent/f'data/x{i}.npy',mmap_mode='r')[:,:7200]
        vals.append(np.mean(a.astype('d')**2))
    (WORK/'synth-rms.txt').write_text(str(np.sqrt(np.mean(vals))))
    with ProcessPoolExecutor(8) as pool:list(pool.map(prepare,range(1,110)))
