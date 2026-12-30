"""Offline verification of the seven exact fixed-base Skye IK paths and bridges."""
import csv
import subprocess
import sys

import numpy as np
from umi_replay.kinematics.fixed_base import require_fixed

from umi_replay.kinematics.whole_body import Kinematics, OUT, load_episode
from umi_replay.validation.verify_whole_body_mesh import MeshChecker

ORDER = (34, 68, 102, 170, 204, 238, 272)
# The end of the successful ep_000 replay. Lift in m, angular joints in radians.
END_000 = np.r_[.65989801, np.radians([
    -.00045276, -.00000579,
    84.09436035, -61.53571701, -32.32563782, -108.42541504, -111.29367065, -17.0139637, -3.91717529,
    -161.38494873, -64.23626709, 128.41493225, -101.70611572, 136.16169739, 26.08302689, 33.93470001])]


def main():
    # This historical bridge starts at the measured 000 endpoint. Check
    # the active model before exporting any bridges or running SDK checks.
    Kinematics().layout.check_positions(END_000[None, :])
    paths = [OUT / f'ep_{ep:03}.npz' for ep in ORDER]
    folder = OUT / 'bridges'
    folder.mkdir(parents=True, exist_ok=True)
    prev, start = 0, END_000
    stats = []
    bridges = []
    for ep, path in zip(ORDER, paths):
        with np.load(path, allow_pickle=False) as plan:
            for name, expected in zip(('source_s', 'poses_m', 'recorded_opening_lr'), load_episode(ep)):
                np.testing.assert_array_equal(plan[name], expected)
            q = require_fixed(plan)
            if q.shape != (len(plan['source_s']), 17):
                raise ValueError(f'Invalid joint sequence in {path}')
        bridge = folder / f'{prev:03}_to_{ep:03}.npz'
        np.savez_compressed(bridge, q_si=np.stack((start, q[0])))
        bridges.append(bridge)
        start, prev = q[-1], ep
        body = np.column_stack((q[:, 0]*1000., np.degrees(q[:, 1:3])))
        stats.append([f'{ep:03}', len(q), *np.round(np.stack((body.min(0), body.max(0))).T.ravel(), 3)])
    # The SDK uses different native dependencies than the URDF checker.
    subprocess.run([sys.executable, '-m', 'umi_replay.validation.verify_whole_body_sdk',
                    *map(str, paths)], check=True)
    checker = MeshChecker()
    for bridge, path in zip(bridges, paths):
        checker.verify(bridge, dense=True, transition=True)
        checker.verify(path, dense=True, transition=False)
    with (OUT / 'verified.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['episode', 'targets', 'lift_min_mm', 'lift_max_mm',
                         'waist2_min_deg', 'waist2_max_deg', 'waist3_min_deg', 'waist3_max_deg'])
        writer.writerows(stats)
    print('Offline verification passed for all listed poses and linear transitions.')


if __name__ == '__main__':
    main()
