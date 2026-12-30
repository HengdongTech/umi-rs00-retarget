"""Offline only. Check the repeat trajectory with both recorded RS00 openings."""
import hashlib
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from umi_replay.grippers import openings_034
from umi_replay.planning import repeat_034 as repeat
from umi_replay.planning import snapshot_034 as snap
from umi_replay.validation.check_model import FINGERS, HEAD, MOVING
from umi_replay.grippers.replay_payload import PROFILE_SHA256, bundled_profile, default_payload
from umi_replay.kinematics.robot_description import URDF, V2_034_MODEL_SHA256, verify_v2_034_meshes
from umi_replay.kinematics.rs00_model import assembly
from umi_replay.validation.verify_rs00_mesh import load
from umi_replay.validation.verify_whole_body_mesh import MeshChecker, verify_tcp

DT = .01


def configure(checker):
    model, layout = checker.model, checker.layout
    if len(checker.geom.collisionPairs) != 1357:
        raise ValueError('Unexpected collision pair count')
    q = layout.open_q()
    q[layout.head] = np.deg2rad(snap.HEAD_DEG)
    tol = np.deg2rad(snap.HEAD_TOL)
    if not (np.all(q[layout.head] - tol >= model.lowerPositionLimit[layout.head])
            and np.all(q[layout.head] + tol <= model.upperPositionLimit[layout.head])):
        raise ValueError('Head range exceeds model limits')
    head = {model.getJointId(n) for n in HEAD}
    geom, gd = checker.geom, checker.gd
    count = 0
    for pair, req in zip(geom.collisionPairs, gd.collisionRequests, strict=True):
        if any(geom.geometryObjects[j].parentJoint in head for j in (pair.first, pair.second)):
            req.security_margin += .001
            count += 1
    if count != 267:
        raise ValueError('Unexpected head pair count')
    print('Fixed head (deg)', snap.HEAD_DEG, 'extra 1 mm for', count, 'head pairs')
    return q


def payload(model, layout, q0, openings):
    """Aggregate only RS00 inertial links. The arms are excluded in assembly()."""
    xml = ET.parse(URDF)
    data = model.createData()
    profile = bundled_profile()
    print('ToolD in arm_tcp frame at SDK face. Order [kg, cx cy cz (mm), '
          'Ixx Ixy Ixz Iyy Iyz Izz (kg m^2 about face origin)]')
    for j, (side, letter) in enumerate((('left', 'L'), ('right', 'R'))):
        # The tool transform relative to this arm depends on its own opening only.
        # Evaluate every distinct opening in the schedule, including both endpoints.
        extents = np.unique(openings[:, j])
        props = np.empty((len(extents), 10))
        q = q0.copy()
        indices = layout.fingers[2*j:2*j+2]
        for i, extent in enumerate(extents):
            q[indices] = q0[indices]*extent
            pin.framesForwardKinematics(model, data, q)
            name, mass, com, _, _, inertia = assembly(model, data, xml, side, letter)[-1]
            if name != 'SDK 端面':
                raise ValueError('Unexpected assembly reference')
            props[i] = np.r_[mass, 1000*com, inertia[np.triu_indices(3)]]
        np.testing.assert_equal(extents[-1], 1.)
        np.testing.assert_allclose(props[-1], profile['full_model'][side+'_tool'], atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(props[:, 0], .965, atol=1.e-12, rtol=0.)
        delta = props - props[-1]
        displacement = np.linalg.norm(delta[:, 1:4], axis=1)
        print(side, 'distinct openings', len(extents), 'minimum', extents[0],
              'at', DT*openings[:, j].argmin(), 's')
        print('  full open model', props[-1])
        print('  minimum opening model', props[0])
        print('  minimum minus full open model', delta[0])
        print('  peak abs change vs full open model', abs(delta).max(0))
        print('  peak abs change vs constant project ToolD (Ixy=Iyz=0)',
              abs(props - default_payload()[j]).max(0))
        print('  maximum CoM displacement mm', displacement.max(),
              'upper bound on resulting gravity moment change Nm',
              displacement.max()*.001*.965*9.81, flush=True)


def efforts(model, layout, q, q0):
    """Compare two ideal rigid-body models on the same 10 ms sample grid."""
    velocity_ids = [model.joints[model.getJointId(n)].idx_v for n in FINGERS]
    axes = np.r_[layout.velocity, velocity_ids]
    positions = np.r_[layout.moving, layout.fingers]
    v = np.zeros((len(q), model.nv))
    v[:, axes] = np.gradient(q[:, positions], DT, axis=0)
    a = np.gradient(v, DT, axis=0)
    if not (np.isfinite(a).all() and np.all(abs(v) <= model.velocityLimit)):
        raise ValueError('Invalid acceleration or URDF velocity exceeded')
    print('Peak estimated hinge speed rad/s', abs(v[:, velocity_ids]).max(0))
    print('Peak estimated hinge acceleration rad/s^2', abs(a[:, velocity_ids]).max(0))
    data = model.createData()

    def moving_efforts(configs, velocity, acceleration):
        return np.array([pin.rnea(model, data, pos, vel, acc)[layout.velocity]
                         for pos, vel, acc in zip(configs, velocity, acceleration, strict=True)])

    tau = moving_efforts(q, v, a)
    baseline = q.copy()
    baseline[:, layout.fingers] = q0[layout.fingers]
    v[:, velocity_ids] = 0.
    a[:, velocity_ids] = 0.
    opened = moving_efforts(baseline, v, a)
    peak = abs(tau).max(0)
    limits = model.effortLimit[layout.velocity]
    valid = np.isfinite(limits) & (limits > 0.)
    print('17-axis order', MOVING)
    print('Peak modeled effort with openings [N, Nm x16]', peak)
    print('Peak modeled effort always open [N, Nm x16]', abs(opened).max(0))
    print('Peak instantaneous abs effort change [N, Nm x16]', abs(tau-opened).max(0))
    print('No positive URDF effort limit for', [n for n, ok in zip(MOVING, valid) if not ok])
    if not (np.isfinite(tau).all() and np.isfinite(opened).all() and np.all(peak[valid] <= limits[valid])):
        raise ValueError('Nonfinite effort or positive URDF effort limit exceeded')
    print('RNEA uses sampled differences. It omits motor transmission, friction, '
          'contact, external loads, compliance and control response.', flush=True)


def verify():
    np.set_printoptions(precision=10, linewidth=150)
    verify_v2_034_meshes()
    joints, knots, targets, measured = load(repeat.PATH)
    if not measured or len(joints) != repeat.SAMPLES:
        raise ValueError('Expected the head-fixed repeat trajectory')
    openings = openings_034.schedule()
    if openings.shape != (len(joints), 2) or not np.all((openings >= 0.) & (openings <= 1.)):
        raise ValueError('Invalid opening schedule')
    with np.load(repeat.PATH, allow_pickle=False) as plan:
        np.testing.assert_array_equal(plan['urdf_sha256'], V2_034_MODEL_SHA256)
        np.testing.assert_array_equal(plan['rs00_profile_sha256'], PROFILE_SHA256)
        np.testing.assert_array_equal(plan['rs00_expected'], default_payload())
        np.testing.assert_array_equal(plan['recorded_opening_lr'], openings[knots])
        np.testing.assert_array_equal(plan['time_s'], np.arange(len(joints))*DT)
    print('Opening schedule SHA256', hashlib.sha256(openings.tobytes()).hexdigest())
    print('Assumption: CAD hinge angle = opening fraction times open angle. '
          'SDK maps normalized position to calibrated motor radians. '
          'Motor-to-hinge ratio and tip gap are not independently verified.')
    checker = MeshChecker()
    model, layout = checker.model, checker.layout
    q0 = configure(checker)
    layout.check_positions(joints)
    q = np.tile(q0, (len(joints), 1))
    q[:, layout.moving] = joints
    q[:, layout.fingers] = openings.repeat(2, axis=1)*q0[layout.fingers]
    if not np.all((q >= model.lowerPositionLimit) & (q <= model.upperPositionLimit)):
        raise ValueError('Joint position limit')
    print('CAD finger limits at full opening (rad)', q0[layout.fingers])
    worst = np.zeros(2)
    for i, pair in zip(knots, targets, strict=True):
        pin.framesForwardKinematics(model, checker.data, q[i])
        inv = checker.data.oMf[checker.base].inverse()
        for tip, target in zip(layout.tips, pair, strict=True):
            worst = np.maximum(worst, verify_tcp(inv*checker.data.oMf[tip], target, f'frame {i}'))
    print(len(knots), 'fixed TCP target pairs, peak errors [mm, deg]', worst, flush=True)
    payload(model, layout, q0, openings)
    efforts(model, layout, q, q0)
    for i, position in enumerate(q):
        if pin.computeCollisions(model, checker.data, checker.geom, checker.gd, position, True):
            k = next(j for j, res in enumerate(checker.gd.collisionResults) if res.isCollision())
            pair = checker.geom.collisionPairs[k]
            links = [checker.geom.geometryObjects[j].name for j in (pair.first, pair.second)]
            raise ValueError(f'Insufficient clearance at frame {i}, openings {openings[i]}, {links}')
    print(f'PASS {len(q)} sampled poses, {len(checker.geom.collisionPairs)} pairs per pose. '
          'Ideal synchronous replay with no objects. Does not establish inter-sample clearance, '
          'contact forces, hardware safety or controller payload accuracy.')


if __name__ == '__main__':
    verify()
