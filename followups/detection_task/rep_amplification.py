"""Exploratory: Mooney minus greyscale representational FIE in the detection task, at every stage.

Uses make_rep_table's positions and the frozen bootstrap (same resampled source images for both versions, so the
difference is paired within source image). Writes outputs/rep_amplification.csv.
Usage (from this folder):  python rep_amplification.py
"""
import numpy as np
import pandas as pd

from det_config import MANIFEST, N_BOOT, OUT
import measures as SM
from make_rep_table import SITES, positions, stat_fn, COLS, STIMS


def main():
    sources = pd.read_csv(MANIFEST, dtype={'stem': str})
    df = pd.read_csv(OUT / 'behaviour.csv', dtype={'stem': str})
    f = stat_fn(positions(df))
    shape = (len(STIMS), len(COLS), len(SITES))
    fie = COLS.index('fie')
    def amp(idx):
        v = f(idx).reshape(shape)
        return v[STIMS.index('mooney'), fie] - v[STIMS.index('gray'), fie]
    ana = sources[sources.split == 'ana']
    full = {k: g.stem.to_numpy() for k, g in ana.groupby('category')}
    est, d = amp(full), SM.bootstrap(ana, amp, n=N_BOOT)
    out = pd.DataFrame(dict(site=SITES, est=est, lo=np.quantile(d, .025, 0), hi=np.quantile(d, .975, 0),
                            p=[SM.boot_p(d[:, i]) for i in range(len(SITES))]))
    out['p_bonf'] = np.minimum(1, out.p * len(SITES))
    out.to_csv(OUT / 'rep_amplification.csv', index=False)
    print(out.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
