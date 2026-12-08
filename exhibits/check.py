"""Check the displayed table cells and figure pixels, independently of PDF creation dates."""
from pathlib import Path
import tempfile
import hashlib
import json
import re
import subprocess
from common import OUT
manifest=json.loads(Path(__file__).with_name('exhibit-hashes.json').read_text())
def digest(data):
    return hashlib.sha256(data).hexdigest()
for name,expected in manifest.items():
    path=OUT/name
    if path.suffix=='.pdf':
        with tempfile.TemporaryDirectory() as folder:
            stem=Path(folder)/'figure'
            subprocess.run(['pdftoppm','-singlefile','-r','144',path,stem],check=True)
            data=stem.with_suffix('.ppm').read_bytes()
    elif path.suffix=='.tex':
        data=re.sub(r'\s','',path.read_text()).encode()
    else:
        data=path.read_bytes()
    if digest(data)!=expected:
        raise ValueError(f'{name} differs from manuscript/supplement reference')
    print(name,'OK')
