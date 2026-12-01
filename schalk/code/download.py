from pathlib import Path
import hashlib,urllib.request,time
from concurrent.futures import ThreadPoolExecutor
work=Path(__file__).resolve().parent
root=work.parent/'edf'
root.mkdir(exist_ok=True)
checks={name.lstrip('*').strip():h for h,name in (line.split(maxsplit=1) for line in (work/'checksums.txt').read_text().splitlines())}
def get(job):
    s,r=job
    name=f'S{s:03d}/S{s:03d}R{r:02d}.edf'
    dest=root/name;dest.parent.mkdir(exist_ok=True)
    for i in range(6):
        try:
            data=dest.read_bytes() if dest.exists() else urllib.request.urlopen('https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/'+name,timeout=45).read()
            assert hashlib.sha256(data).hexdigest()==checks[name]
            if not dest.exists():
                tmp=dest.with_suffix('.part');tmp.write_bytes(data);tmp.replace(dest)
            return
        except Exception:
            if i==5: raise
            time.sleep(i+1)
if __name__ == "__main__":
 with ThreadPoolExecutor(20) as p:
    for i,_ in enumerate(p.map(get,[(s,r) for s in range(1,110) for r in range(3,15)])):
        if i%120==119:print('verified',i+1,flush=True)
