"""Offline Skye mesh and finger TCP check for whole-body NPZ paths.

q_si is N x 17, ordered as lift (m), two waist angles (rad), then left and
right arm angles (7 rad each). poses_m is N x 2 x 4 x 4 in base_link, L/R.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
from umi_replay.kinematics.fixed_base import require_fixed
import pinocchio as pin

from umi_replay.validation.check_model import URDF, WHEELS, JointLayout, arm_joints, collision_model
from umi_replay.kinematics.robot_description import FINGER_FRAMES, model_hash


MAX_STEP = np.r_[.002, np.full(16, np.deg2rad(.5))]
# Directly mated pieces whose meshes already meet at the Home posture.
MATED_BODY = (
    ('base_link_0', 'waist_Link_1_prismatic_0'),
    ('waist_Link_1_prismatic_0', 'waist_Link_2_0'),
    ('waist_Link_2_0', 'waist_Link_3_0'),
    ('waist_Link_3_0', 'head_Link_1_0'),
    ('head_Link_1_0', 'head_Link_2_0'),
)


def whole_body_geometry(model):
    geom, arm_data = collision_model(model)
    margins = [request.security_margin for request in arm_data.collisionRequests]
    arms = arm_joints(model)
    chassis = {0} | {model.getJointId(n) for n in WHEELS}
    body = [(i, obj) for i, obj in enumerate(geom.geometryObjects) if obj.parentJoint not in arms]
    excluded = {frozenset(pair) for pair in MATED_BODY}
    for index, (i, a) in enumerate(body):
        for j, b in body[:index]:
            if a.parentJoint == b.parentJoint or {a.parentJoint, b.parentJoint} <= chassis:
                continue
            names = frozenset((a.name, b.name))
            if names in excluded:
                excluded.remove(names)
                continue
            geom.addCollisionPair(pin.CollisionPair(j, i))
    if excluded:
        raise ValueError(f'Unexpected body meshes, missing pairs {excluded}')
    # Rebuild GeometryData after growing the collision pair array. Preserve
    # the original nested-wrist contact checks and all arm margins.
    gd = geom.createData()
    for i, req in enumerate(gd.collisionRequests):
        req.security_margin = margins[i] if i < len(margins) else .015
    total = len(geom.collisionPairs)
    print(f'{total} pairs per sample ({len(margins)} arm + {total-len(margins)} body), '
          '15 mm margin, wrist links 5 and 7 checked for contact.')
    print('Excluded rigid assemblies, internal fixed chassis pairs, finger linkages '
          'within each RS00, mated arm neighbors and the following mated body meshes:')
    for first, second in MATED_BODY:
        print(f'  {first} / {second}')
    print('Sampled URDF self-clearance only. External obstacles, cables, tracking, '
          'dynamics and clearance between samples require separate verification.', flush=True)
    return geom, gd


def load_plan(path, transition):
    with np.load(path, allow_pickle=False) as plan:
        if 'urdf_sha256' in plan and (str(plan['urdf_sha256']) != model_hash()
                                      or tuple(plan['tcp_frames']) != FINGER_FRAMES):
            raise ValueError('Model or finger TCP mismatch')
        joints = require_fixed(plan)
        poses = None if transition and 'poses_m' not in plan else plan['poses_m']
    if joints.ndim != 2 or joints.shape[1] != 17 or len(joints) == 0:
        raise ValueError(f'Expected nonempty q_si shape (N, 17), got {joints.shape}')
    if poses is not None and poses.shape != (len(joints), 2, 4, 4):
        raise ValueError(f'Expected poses_m shape ({len(joints)}, 2, 4, 4), got {poses.shape}')
    for name, array in (('q_si', joints), ('poses_m', poses)):
        if array is None:
            continue
        if array.dtype.kind not in 'iuf':
            raise ValueError(f'{name} must be real numeric data')
        bad = np.argwhere(~np.isfinite(array))
        if bad.size:
            raise ValueError(f'Non-finite {name} at knot {bad[0, 0]}, index {tuple(bad[0])}')
    return joints.astype(float, copy=False), poses


def samples(joints, dense):
    for k, q in enumerate(joints):
        if dense and k:
            delta = q - joints[k - 1]
            parts = int(np.ceil(np.max(np.abs(delta) / MAX_STEP)))
            for i in range(1, parts):
                yield joints[k - 1] + delta * (i / parts), None, f'knots {k-1} to {k} at {i}/{parts}'
        yield q, k, f'knot {k}'


def verify_tcp(fk, pose, where):
    rotation = pose[:3, :3]
    if not (np.allclose(pose[3], [0., 0., 0., 1.], atol=1e-7, rtol=0.)
            and np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0.)
            and np.linalg.det(rotation) > 0):
        raise ValueError(f'{where} has an invalid target transform')
    mm = 1000 * np.linalg.norm(fk.translation - pose[:3, 3])
    deg = np.degrees(np.linalg.norm(pin.log3(fk.rotation.T @ rotation)))
    if not (mm <= .1 and deg <= .01):
        raise ValueError(f'{where} TCP mismatch {mm:.6g} mm, {deg:.6g} deg')
    return mm, deg


class MeshChecker:
    def __init__(self):
        model = pin.buildModelFromUrdf(str(URDF))
        self.layout = JointLayout(model)
        self.tips = dict(zip(('left','right'), self.layout.tips, strict=True))
        self.model = model
        self.data = model.createData()
        self.base = model.getFrameId('base_link')
        self.geom, self.gd = whole_body_geometry(model)

    def verify(self, path, dense, transition, snapshot_head=False):
        joints, poses = load_plan(path, transition)
        model, data = self.model, self.data
        # Check all endpoints before calculating any subdivision counts.
        self.layout.check_positions(joints)
        q = self.layout.open_q()
        if snapshot_head:
            from umi_replay.planning.snapshot_034 import HEAD_DEG
            q[self.layout.head] = np.deg2rad(HEAD_DEG)
            print('Fixed head (deg)', HEAD_DEG)
        worst = np.zeros(2)
        for count, (values, k, label) in enumerate(samples(joints, dense), start=1):
            q[self.layout.moving] = values
            pin.framesForwardKinematics(model, data, q)
            if k is not None and poses is not None:
                base_inv = data.oMf[self.base].inverse()
                for (side, frame), target in zip(self.tips.items(), poses[k]):
                    error = verify_tcp(base_inv * data.oMf[frame], target, f'{label} {side}')
                    worst = np.maximum(worst, error)
            pin.updateGeometryPlacements(model, data, self.geom, self.gd)
            if pin.computeCollisions(self.geom, self.gd, True):
                # Early exit can leave results *after* the first contact stale.
                i = next(i for i, result in enumerate(self.gd.collisionResults) if result.isCollision())
                pair = self.geom.collisionPairs[i]
                a, b = (self.geom.geometryObjects[j].name for j in (pair.first, pair.second))
                margin = self.gd.collisionRequests[i].security_margin * 1000
                raise ValueError(f'sample {count-1} ({label}) insufficient clearance '
                                 f'{a} / {b}, margin {margin:g} mm')
        fk = ('transition without TCP targets' if poses is None else
              f'peak TCP errors at knots {worst[0]:.6f} mm, {worst[1]:.6f} deg')
        print(f'PASS {path}  {len(joints)} knots, {count} samples, {fk}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dense', action='store_true',
                        help='linearly subdivide segments to at most 2 mm lift and 0.5 deg per joint')
    parser.add_argument('--transition', action='store_true',
                        help='allow transition files with only q_si. Check poses_m whenever present')
    parser.add_argument('--snapshot-head', action='store_true', help='use the measured 034 head posture')
    parser.add_argument('plans', type=Path, nargs='+')
    args = parser.parse_args()
    checker = MeshChecker()
    failed = False
    for path in args.plans:
        try:
            checker.verify(path, args.dense, args.transition, args.snapshot_head)
        except Exception as exc:
            print(f'FAIL {path}  {exc}', file=sys.stderr, flush=True)
            failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
