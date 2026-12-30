"""Offline 034 rigid-body estimates. Does not set or identify hardware loads."""
import argparse
import csv

import numpy as np

from umi_replay.validation.check_model import JointLayout, MOVING, pin, URDF
from umi_replay.planning import snapshot_034 as snapshot
from umi_replay.planning import corrected_034 as corrected
from umi_replay.planning import repeat_034 as repeat
from umi_replay import ROOT

OUT = ROOT / 'prepared' / 'whole_body'


def calculate(from_snapshot=False, mirrored=False, from_end=False):
    profile = repeat if from_end else corrected if mirrored else snapshot
    from_snapshot = from_snapshot or mirrored or from_end
    path = profile.PATH if from_snapshot else OUT/'timed_034.npz'
    with np.load(path, allow_pickle=False) as plan:
        commands = plan['command_mm_deg']
        if from_snapshot:
            commands.setflags(write=False)
            profile.assert_path(commands)
            np.testing.assert_array_equal(plan['head_deg'], snapshot.HEAD_DEG)
            commands = commands.astype(np.float32).astype(float)
        q17 = commands / np.r_[1000., np.full(16, 180./np.pi)]
        t = plan['time_s']
    if q17.shape != (len(t), 17) or not np.isfinite(q17).all():
        raise ValueError('Invalid 17-axis path')
    np.testing.assert_allclose(np.diff(t), .010, rtol=0, atol=1.e-10)
    model = pin.buildModelFromUrdf(str(URDF))
    layout = JointLayout(model)
    layout.check_positions(q17)
    data = model.createData()
    q = np.tile(layout.open_q(), (len(t), 1))
    if from_snapshot:
        q[:,layout.head] = np.deg2rad(snapshot.HEAD_DEG)
    q[:, layout.moving] = q17
    v = np.zeros((len(t), model.nv))
    v[:, layout.velocity] = np.gradient(q17, .010, axis=0)
    a = np.gradient(v, .010, axis=0)
    tau = np.array([pin.rnea(model, data, *row).copy() for row in zip(q,v,a)])[:, layout.velocity]
    if not np.isfinite(tau).all() or np.any(abs(v) > model.velocityLimit):
        raise ValueError('Invalid effort or velocity')
    effort = model.effortLimit[layout.velocity]
    peak = abs(tau).max(axis=0)
    valid = (effort > 0) & np.isfinite(effort)
    with (path.parent/'skye_gripper_efforts_034.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['joint','unit','modeled_abs_peak','peak_time_s','urdf_limit_if_positive','fraction'])
        for i, name in enumerate(MOVING):
            w.writerow([name, 'N' if i == 0 else 'Nm', peak[i],
                        t[abs(tau[:, i]).argmax()], effort[i] if valid[i] else '',
                        peak[i]/effort[i] if valid[i] else ''])
    print('Peak modeled effort', peak.round(3))
    print('Missing positive limits', [name for name,ok in zip(MOVING, valid) if not ok])
    if np.any(peak[valid] > effort[valid]):
        raise ValueError('Modeled effort exceeds a URDF limit')
    print('Model only. No hardware payload, brake, lift rating or external contact verification.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument('--from-snapshot', action='store_true')
    select.add_argument('--mirrored', action='store_true')
    select.add_argument('--from-end', action='store_true')
    calculate(**vars(parser.parse_args()))
