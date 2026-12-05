"""How fragile are the thresholds? Move each by +/-10% and count decisions matching the visual labels."""
import contextlib, io, sys, tempfile
sys.path.insert(0, 'code')
import detect as D
from evaluate import ABSENT

def count():
    good = total = 0
    for case, absent in ABSENT.items():
        tc, img = case.split('_', 1)
        with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as out:
            res = D.run(f'data/{tc}/CAD.png', f'data/{tc}/standin_mask.png', f'data/{tc}/standin_parts.json',
                        f'data/{tc}/{img}.png', out)
        for p in res:
            if p['status'] != 'NOT_VISIBLE':
                total += 1
                good += p['status'] == ('ABSENT' if p['name'] in absent else 'PRESENT')
    return f'{good}/{total}'

for name in ('T_PRESENT', 'T_ABSENT', 'T_ANCHOR', 'MIN_DETAIL', 'MAX_COLOR_DIFF'):
    base = getattr(D, name)
    for k in (0.9, 1.1):
        setattr(D, name, base * k)
        print(f'{name} x{k}: {count()}', flush=True)
    setattr(D, name, base)
