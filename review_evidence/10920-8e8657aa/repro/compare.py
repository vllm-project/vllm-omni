import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def diff(a, b):
    pair = [np.asarray(Image.open(p).convert('RGB')).astype(np.int32) for p in (a,b)]
    assert pair[0].shape == pair[1].shape
    delta = np.abs(pair[0] - pair[1])
    return dict(bit_exact=not bool(delta.any()), rgb_mae=float(delta.mean()), rgb_max_abs=int(delta.max()), differing_pixels=int(delta.any(axis=-1).sum()))


out = Path(sys.argv[1]).resolve()
pairs = {}
def record(name, a, b):
    if a.is_file() and b.is_file():
        pairs[name] = diff(a, b)

base = out / 'upstream-default'
opt = out / 'candidate-opt-in'
native = out / 'candidate-default'
for which, arm in [('upstream',base),('candidate',opt)]:
    for a,b in [('baseline','adapted'),('baseline','restored'),('adapted','repeated'),('baseline','zero_scale')]:
        record(f'{which}: {a}/{b}',arm/f'{a}.png',arm/f'{b}.png')
for label in ['baseline','adapted','restored','repeated','zero_scale']:
    record(f'upstream vs candidate opt-in: {label}', base/f'{label}.png',opt/f'{label}.png')
for label in ['baseline','adapted','restored','repeated','zero_scale']:
    record(f'upstream initial vs independent upstream repeat: {label}', base/f'{label}.png',out/'upstream-repeat'/f'{label}.png')
    record(f'upstream repeat vs candidate opt-in: {label}', out/'upstream-repeat'/f'{label}.png',opt/f'{label}.png')
record('candidate default vs upstream: base image',native/'baseline.png',base/'baseline.png')
record('candidate native before vs after rejected expert adapter',native/'baseline.png',native/'restored.png')
files = sorted([p for p in out.rglob('*') if p.suffix in ['.png','.yaml','.txt'] and p.is_file()]+list(out.glob('*/adapter/adapter_model.safetensors')))
manifest = {str(p.relative_to(out)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in files}
(out/'comparisons.json').write_text(json.dumps(pairs,indent=2)+'\n')
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(pairs,indent=2))
