"""Offline low-speed checks for the remaining fixed-base paths. No links to a robot."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import numpy as np
from umi_replay.kinematics.fixed_base import require_fixed

from umi_replay.planning.plan_034 import OUT, ROOT, SCALE, DT, HOLD, timed_path, validate_path

ORDER = [34, 68, 102, 170, 204, 238, 272]
CAP = np.array([8., 2., 2.] + [3.5]*14)


def run(ep):
    prev = ORDER[ORDER.index(ep)-1]
    with np.load(OUT/f'ep_{ep:03}.npz', allow_pickle=False) as fp:
        require_fixed(fp)
        plan = dict(fp)
    with np.load(OUT/f'ep_{prev:03}.npz', allow_pickle=False) as fp:
        previous = require_fixed(fp)[-1]
    with np.load(OUT/f'bridges/{prev:03}_to_{ep:03}.npz', allow_pickle=False) as fp:
        bridge = require_fixed(fp)
        np.testing.assert_array_equal(bridge, [previous, plan['q_si'][0]])
    with np.load(ROOT/f'gento-neck-replay-10/ep_{ep:03}.npz', allow_pickle=False) as raw:
        np.testing.assert_array_equal(plan['poses_m'], np.concatenate(
            (raw['base_T_tcp_state_m'][:1], raw['base_T_tcp_action_m'])))
        np.testing.assert_array_equal(plan['recorded_opening_lr'], np.vstack(
            (raw['state20'][:1], raw['action20']))[:, [9, 19]])
        np.testing.assert_array_equal(plan['source_s'], np.r_[raw['state_time_s'][0], raw['action_target_time_s']])
    result = timed_path(bridge*SCALE, plan, CAP)
    validate_path(*result, OUT/f'timed_{ep:03}.npz')


def stage(ep):
    log = OUT/f'check_{ep:03}.log'
    with log.open('w') as f:
        rc = subprocess.run([sys.executable, '-u', '-m', 'umi_replay.planning.time_sequence', str(ep)], stdout=f, stderr=subprocess.STDOUT)
    print(f'{ep:03}', 'PASS' if rc.returncode == 0 else 'FAIL', log, flush=True)
    return rc.returncode


def table():
    rows = []
    for previous, ep in zip([0]+ORDER, ORDER):
        with np.load(OUT/f'timed_{ep:03}.npz', allow_pickle=False) as f:
            cmd, ix = f['command_mm_deg'], f['knot_indices']
        with np.load(OUT/f'ep_{ep:03}.npz', allow_pickle=False) as f:
            np.testing.assert_array_equal(cmd[ix], require_fixed(f)*SCALE)
        with np.load(OUT/f'bridges/{previous:03}_to_{ep:03}.npz', allow_pickle=False) as f:
            np.testing.assert_array_equal(cmd[0], require_fixed(f)[0]*SCALE)
        times = [ix[0]-HOLD, HOLD, ix[-1]-ix[0], len(cmd)-1-ix[-1], len(cmd)-1]
        speed = abs(np.diff(cmd,axis=0)/DT).max(0)
        rows.append([f'{previous:03}', f'{ep:03}', len(cmd), len(ix),
                     *[round(n*DT, 2) for n in times],
                     *np.round([speed[0], max(speed[1:3]), max(speed[3:])], 4)])
    with (OUT/'timing.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['from','episode','ticks','targets','approach_s','hold_s','episode_s',
                    'final_hold_s','total_s','lift_mm_per_s','waist_deg_per_s','arm_deg_per_s'])
        w.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=int, nargs='?', choices=ORDER[1:])
    args = parser.parse_args()
    if args.episode is not None:
        run(args.episode)
    else:
        with ThreadPoolExecutor(max_workers=5) as pool:
            codes = list(pool.map(stage, reversed(ORDER[1:])))
        if any(codes):
            raise SystemExit(1)
        table()
