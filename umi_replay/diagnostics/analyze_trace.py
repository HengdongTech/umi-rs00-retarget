"""Estimate effective command-to-feedback lag offline. No controller access."""
from pathlib import Path
import csv
import sys

import numpy as np


def lag_ms(sent, q, read, measured):
    # Keep the same samples for all candidates, with no extrapolation.
    valid = (read >= sent[0] + .25) & (read <= sent[-1])
    y = measured[valid]
    if len(y) < 100 or np.ptp(y) < 1.0:
        return np.nan, np.nan, np.nan
    t = read[valid]
    rms = []
    for ms in range(251):
        e = y - np.interp(t - ms * .001, sent, q)
        rms.append(np.sqrt(np.mean(e*e)))
    best = int(np.argmin(rms))
    return (best if 0 < best < 250 else np.nan), rms[0], rms[best]


def rows(data):
    for a, side in enumerate(('L', 'R')):
        good = np.isfinite(data['sent_s'][:, a])
        sent = data['sent_s'][good, a]
        if len(sent) < 2:
            continue
        read = data['read_s']
        if not np.all(np.diff(sent) > 0) or not np.all(np.diff(read) > 0):
            raise ValueError('Non-monotonic host timestamps')
        for j in range(7):
            pos = data['fb_pos'][:, a, j]
            q = data['target'][good, a, j]
            echo = data['cmd_pos'][:, a, j]
            previous = np.searchsorted(sent, read, side='right') - 1
            ok = previous >= 0
            last_peak = np.max(np.abs(q[previous[ok]] - pos[ok]))
            yield [f'{side}{j+1}', *lag_ms(sent, q, read, pos), last_peak,
                   np.max(np.abs(echo - pos)), np.ptp(q)]


if __name__ == '__main__':
    path = Path(sys.argv[1])
    with np.load(path, allow_pickle=False) as data:
        print('Frames', len(data['serial']), 'successful submissions per arm',
              np.isfinite(data['sent_s']).sum(axis=0))
        result = list(rows(data))
    header = ['joint', 'effective_lag_ms', 'raw_rms_deg', 'aligned_rms_deg',
              'last_sent_peak_deg', 'same_frame_cmd_peak_deg', 'range_deg']
    with path.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        print(*header)
        for row in result:
            writer.writerow(row)
            print(row[0], *np.round(row[1:], 5))
