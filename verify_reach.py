"""Conservative fixed-base geometric exclusion for two original RS00 pose pairs."""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / 'gento-neck-replay-10'
LOW = np.array([0., 0., -.4363])
HIGH = np.array([.86, np.pi / 2, .4363])
SHOULDERS = np.array([[0., .2305, .4335], [0., -.2305, .4335]])
UPPER = np.hypot(.287, .018)
FOREARM = np.hypot(.314, .018)
# J2 is limited to +/-98 degrees by the SDK. The elbow offset widens
# the permitted spherical cap. All angles within the cap are admitted.
BETA = np.deg2rad(98.) + np.arctan2(.018, .287)
SLACK = .001  # metres, for rounded geometry and transforms


def wrist_targets(ep, index):
    with np.load(DATA / f'ep_{ep:03d}.npz', allow_pickle=False) as data:
        poses = data['base_T_tcp_action_m'][index-1]
        np.testing.assert_allclose(poses, data['base_T_tcp_state_m'][index], atol=1e-10)
    wrists = poses[:, :3, 3] - poses[:, :3, :3] @ [.03485, 0., .316257751567]
    if not np.isfinite(wrists).all():
        raise ValueError('Invalid target')
    return wrists - [.18048, 0., .36213]


def violations(wrists, center):
    lift, bend, yaw = center.T
    # Express both wrists in torso axes using Ry(bend) @ Rz(yaw).
    x, y, z = wrists.T
    z = z - lift[:, None]
    cb, sb = np.cos(bend[:, None]), np.sin(bend[:, None])
    cy, sy = np.cos(yaw[:, None]), np.sin(yaw[:, None])
    xb, zb = cb*x - sb*z, sb*x + cb*z
    relative = np.stack([cy*xb + sy*y, cy*y - sy*xb, zb], axis=-1) - SHOULDERS
    d = np.linalg.norm(relative, axis=-1)
    # Nearest point on the left elbow cap is radial inside the cone,
    # or at its rim outside the cone.
    x, y, z = relative[:, 0].T
    rim = np.hypot(y - UPPER*np.cos(BETA), np.hypot(x, z) - UPPER*np.sin(BETA))
    cap = np.where(y >= d[:, 0]*np.cos(BETA), abs(d[:, 0] - UPPER), rim)
    return np.maximum(d.max(axis=1) - .60208, cap - FOREARM)


def exclude(wrists, gap=0.):
    center = ((HIGH + LOW) / 2)[None, :]
    radius = (HIGH - LOW) / 2
    # Distance to a fixed set is 1-Lipschitz. A rotation through theta
    # moves a point at most |theta| times its distance to the spine pivot.
    length = max(np.linalg.norm(wrists - [0., 0., h], axis=1).max() for h in (0., .86))
    lower_bound = np.inf
    count = 0
    while len(center):
        count += len(center)
        error = violations(wrists, center)
        shifts = radius * [1., length, length]
        bound = error - shifts.sum()
        eliminated = bound > SLACK + gap
        if eliminated.any():
            lower_bound = min(lower_bound, bound[eliminated].min())
        center = center[~eliminated]
        if np.any(error <= SLACK + gap) or shifts.sum() < 1.e-6 or len(center) > 200_000:
            return None, count
        axis = np.argmax(shifts)
        radius[axis] /= 2.
        delta = np.eye(3)[axis] * radius[axis]
        center = np.vstack((center + delta, center - delta))
    return lower_bound - SLACK, count


if __name__ == '__main__':
    for ep, index in [(136, 212), (306, 273)]:
        # Try larger gaps first to report a useful conservative bound.
        wrists = wrist_targets(ep, index)
        for gap in (.04, .02, 0.):
            bound, count = exclude(wrists, gap)
            if bound is not None:
                break
        status = ('inconclusive' if bound is None else
                  f'excluded, wrist residual >= {int(bound*1000)} mm after slack')
        print(f'ep {ep} sample {index}, {status}, {count} boxes, {SLACK*1000:.1f} mm slack')
