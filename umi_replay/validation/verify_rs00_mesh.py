"""Offline RS00 self-collision and episode 034 TCP checks on float32 commands."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pinocchio as pin

from umi_replay.planning import snapshot_034 as snapshot
from umi_replay.planning import corrected_034 as corrected
from umi_replay.planning import repeat_034 as repeat
from umi_replay.validation.check_model import HEAD
from umi_replay.kinematics.robot_description import URDF, model_hash
from umi_replay.grippers.replay_payload import bundled_profile
from umi_replay.kinematics.rs00_model import model_dynamics
from umi_replay.validation.verify_whole_body_mesh import MeshChecker, verify_tcp
from umi_replay import ROOT

DEFAULT = ROOT / 'prepared/whole_body/timed_034.npz'
SOURCE = ROOT / 'gento-neck-replay-10/ep_034.npz'
SOURCE_SHA = '3e7f94a2fe26d9042d96d67a90cfa6c0611ab83681020be71ae6a62f0a8ab727'


def load(path):
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError('Episode 034 source has changed')
    with np.load(SOURCE, allow_pickle=False) as source:
        targets = np.concatenate((source['base_T_tcp_state_m'][:1], source['base_T_tcp_action_m']))
    with np.load(path, allow_pickle=False) as f:
        commands, knots = f['command_mm_deg'], f['knot_indices']
        measured = 'head_deg' in f
        if measured:
            commands.setflags(write=False)
            if 'revision' in f:
                profile = {m.REVISION:m for m in (corrected, repeat)}.get(str(f['revision']))
                if profile is None:
                    raise ValueError('Unexpected 034 plan revision')
                profile.assert_path(commands)
                if profile is repeat:
                    np.testing.assert_array_equal(f['previous_plan_sha256'], corrected.HASH)
                targets = corrected.corrected_poses(targets)
                np.testing.assert_array_equal(f['poses_m'], targets)
                # The independently rotated targets can have different signed zeros.
                profile.check_targets(knots, f['poses_m'])
            else:
                snapshot.assert_path(commands)
            np.testing.assert_array_equal(f['head_deg'], snapshot.HEAD_DEG)
            np.testing.assert_equal(float(f['head_tol_deg']), snapshot.HEAD_TOL)
        elif hashlib.sha256(commands.tobytes()).hexdigest() in (snapshot.HASH, corrected.HASH, repeat.HASH):
            raise ValueError('Missing stationary head coordinates')
        if commands.ndim != 2 or commands.shape[1] != 17 or commands.dtype.kind not in 'iuf':
            raise ValueError('Expected real command_mm_deg of shape (N, 17)')
        if (knots.shape != (len(targets),) or knots.dtype.kind not in 'iu'
                or knots[0] < 0 or knots[-1] >= len(commands) or np.any(knots[1:] <= knots[:-1])):
            raise ValueError('Invalid episode 034 knot indices')
        if 'time_s' in f:
            np.testing.assert_allclose(f['time_s'], .01 * np.arange(len(commands)), atol=1e-7, rtol=0)
    wire = commands.astype(np.float32)
    if not np.isfinite(wire).all():
        raise ValueError('Non-finite float32 commands')
    joints = wire / np.r_[1000., np.full(16, 180. / np.pi)]
    if np.any(np.abs(np.diff(joints, axis=0)) > np.r_[.002, np.full(16, np.deg2rad(.5))]):
        raise ValueError('Samples exceed 2 mm or 0.5 deg spacing')
    print(f'{path}: {len(joints)} frames, knots {knots[0]}..{knots[-1]}, '
          f'float32 SHA256 {hashlib.sha256(wire.tobytes()).hexdigest()}', flush=True)
    return joints, knots, targets, measured


def verify(path):
    digest = model_hash()
    dynamics = model_dynamics(URDF)
    profile = bundled_profile()
    for key in ('left_tool', 'right_tool'):
        np.testing.assert_allclose(dynamics[key], profile['full_model'][key], rtol=0., atol=1e-8)
    print('Skye v2.0 + RS00', digest, 'open-gripper nominal mass, CoM and inertia verified', flush=True)
    joints, knots, targets, measured = load(path)
    checker = MeshChecker()
    if len(checker.geom.collisionPairs) != 1357:
        raise ValueError('Changed RS00 collision pair count')
    checker.layout.check_positions(joints)
    model, data, q = checker.model, checker.data, checker.layout.open_q()
    if measured:
        q[checker.layout.head] = np.deg2rad(snapshot.HEAD_DEG)
        limits = checker.layout.head
        tol = np.deg2rad(snapshot.HEAD_TOL)
        if not (np.all(q[limits]-tol >= model.lowerPositionLimit[limits])
                and np.all(q[limits]+tol <= model.upperPositionLimit[limits])):
            raise ValueError('Stationary head exceeds joint limits')
        head_ids = {model.getJointId(n) for n in HEAD}
        geom, gd = checker.geom, checker.gd
        count = 0
        for pair, req in zip(geom.collisionPairs, gd.collisionRequests, strict=True):
            if any(geom.geometryObjects[k].parentJoint in head_ids for k in (pair.first, pair.second)):
                req.security_margin += .001
                count += 1
        if not count:
            raise ValueError('No head geometry checked')
        print('Head fixed at', snapshot.HEAD_DEG, 'deg. Extra 1 mm margin for', count, 'head pairs.')
    worst = np.zeros(2)
    for index, pair in zip(knots, targets, strict=True):
        q[checker.layout.moving] = joints[index]
        pin.framesForwardKinematics(model, data, q)
        for tip, target in zip(checker.layout.tips, pair, strict=True):
            fk = data.oMf[checker.base].inverse() * data.oMf[tip]
            worst = np.maximum(worst, verify_tcp(fk, target, f'frame {index}'))
    print(f'{len(knots)} dual TCP targets, peak {worst[0]:.7f} mm, {worst[1]:.7f} deg', flush=True)
    geom, gd = checker.geom, checker.gd
    for i, row in enumerate(joints):
        q[checker.layout.moving] = row
        if pin.computeCollisions(model, data, geom, gd, q, True):
            k = next(j for j, result in enumerate(gd.collisionResults) if result.isCollision())
            pair = geom.collisionPairs[k]
            links = [geom.geometryObjects[j].name for j in (pair.first, pair.second)]
            raise ValueError(f'Insufficient clearance at frame {i}: {links}')
    print(f'PASS {len(joints)} sampled frames, {len(geom.collisionPairs)} pairs each. '
          'No external obstacle, actual payload or hardware checks.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path, nargs='?', default=DEFAULT)
    verify(parser.parse_args().plan)
