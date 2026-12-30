"""Offline Skye SDK cross-check of whole-body positions and original TCP targets.

Run in a process separate from Pinocchio. Each NPZ contains q_si (N,17)
in lift, waist 2, waist 3, left arm, right arm order and poses_m (N,2,4,4)
in base_link. The lift and translations use metres, revolute joints radians.
"""
import argparse
from configparser import ConfigParser
from pathlib import Path

import numpy as np
from umi_replay.kinematics.fixed_base import require_fixed
from umi_replay.kinematics.robot_description import FINGER_FRAMES, model_hash

from umi_replay.control.skye import INI, TOOL, arm_params, check, offline


def read_limits():
    cfg = ConfigParser(interpolation=None)
    with INI.open() as stream:
        cfg.read_file(stream)
    sections = ['R.L.L0', 'R.B.L0.BASIC', 'R.B.L1.BASIC']
    limits = [[cfg.getfloat(section, key) for key in ('LimitNeg', 'LimitPos')]
              for section in sections]
    wrists = []
    for arm in range(2):
        params = arm_params(arm)
        limits.extend([[row[1], row[0]] for row in params['PNVA'][:7]])
        wrists.append(params['BOUND'])
    return np.asarray(limits), wrists


def plan_tool(plan):
    """Tool used only in the local SDK kinematics instance, in millimetres."""
    if 'urdf_sha256' not in plan and 'tcp_frames' not in plan:
        return TOOL  # Original RS00 plans, before the gripper model import.
    if (str(plan['urdf_sha256']) != model_hash() or tuple(plan['tcp_frames']) != FINGER_FRAMES
            or not bool(plan['offline_only'])):
        raise ValueError('Mismatched gripper plan metadata')
    # The mounted RS00 EEF includes the lateral offset and adapter.
    return TOOL


def sdk_fk(robot, joints):
    tcp = np.empty((len(joints), 2, 4, 4))
    for i, row in enumerate(joints):
        bases = np.asarray(robot.skye_body_forward_kinematics(row[:3].tolist()))
        if bases.shape != (2, 4, 4) or not np.isfinite(bases).all():
            raise RuntimeError(f'Invalid SDK body FK at sample {i}')
        # SDK starts at the foot of the lift. Place it in base_link (mm).
        bases[:, :3, 3] += [180.48, 0., 362.13]
        for arm, q in enumerate(row[3:].reshape(2, 7)):
            tool = np.asarray(robot.forward_kinematics(arm, q.tolist()))
            if tool.shape != (4, 4) or not np.isfinite(tool).all():
                raise RuntimeError(f'Invalid SDK arm {arm} FK at sample {i}')
            tcp[i, arm] = bases[arm] @ tool
    tcp[:, :, :3, 3] /= 1000.
    return tcp


def verify(robot, q_si, poses_m, limits, wrists):
    if q_si.ndim != 2 or q_si.shape[1] != 17 or not len(q_si):
        raise ValueError('Expected a non-empty (N,17) q_si')
    if poses_m.shape != (len(q_si), 2, 4, 4):
        raise ValueError('Expected matching (N,2,4,4) poses_m')
    if not np.isfinite(q_si).all() or not np.isfinite(poses_m).all():
        raise ValueError('Nonfinite joints or targets')
    rot = poses_m[:, :, :3, :3]
    if not (np.allclose(poses_m[:, :, 3], [0., 0., 0., 1.], atol=1e-7, rtol=0)
            and np.allclose(rot.swapaxes(-1, -2) @ rot, np.eye(3), atol=1e-6, rtol=0)
            and np.allclose(np.linalg.det(rot), 1., atol=1e-6, rtol=0)):
        raise ValueError('Invalid target transforms')

    joints = np.column_stack((1000. * q_si[:, 0], np.degrees(q_si[:, 1:])))
    margin = np.minimum(joints - limits[:, 0], limits[:, 1] - joints)
    wrist_margin = np.empty((len(joints), 2))
    for arm, (pp, np_, nn, pn) in enumerate(wrists):
        j6, j7 = joints[:, 8 + 7*arm:10 + 7*arm].T
        upper = np.where(j6 >= 0, np.polyval(pp, j6), np.polyval(np_, j6))
        lower = np.where(j6 >= 0, np.polyval(pn, j6), np.polyval(nn, j6))
        wrist_margin[:, arm] = np.minimum(upper - j7, j7 - lower)
    margins = [margin[:, 0].min(), margin[:, 1:3].min(), margin[:, 3:].min(),
               wrist_margin.min()]
    summary = (f'{len(joints)} samples, minimum position margins: lift {margins[0]:.4f} mm, '
               f'waist {margins[1]:.4f}°, arms {margins[2]:.4f}°, BD67 {margins[3]:.4f}°')
    if not np.all(np.asarray(margins) >= -1e-9):
        raise ValueError(summary + ' (outside SDK limits)')

    actual = sdk_fk(robot, joints)
    mm = 1000. * np.linalg.norm(actual[:, :, :3, 3] - poses_m[:, :, :3, 3], axis=-1)
    relative = actual[:, :, :3, :3].swapaxes(-1, -2) @ rot
    cos = (np.trace(relative, axis1=-2, axis2=-1) - 1.) / 2.
    degrees = np.degrees(np.arccos(np.clip(cos, -1., 1.)))
    summary += (f', peak TCP error {mm.max():.6f} mm / {degrees.max():.6f}°'
                f' (left {mm[:,0].max():.6f} mm, right {mm[:,1].max():.6f} mm)')
    if not (mm.max() < .1 and degrees.max() < .01):
        i, arm = np.unravel_index(np.argmax(np.maximum(mm / .1, degrees / .01)), mm.shape)
        raise ValueError(summary + f' (worst normalized error at sample {i}, arm {arm})')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plans', nargs='+', type=Path)
    args = parser.parse_args()
    limits, wrists = read_limits()
    robot = offline()
    failed = False
    try:
        if robot.get_sdk_version() != '00040701':
            raise RuntimeError('Expected SDK 00040701')
        for path in args.plans:
            try:
                with np.load(path, allow_pickle=False) as plan:
                    tool = plan_tool(plan)
                    for arm in (0, 1):
                        check(robot.set_tool(arm, tool.tolist()), 'set local FK tool')
                    summary = verify(robot, require_fixed(plan), plan['poses_m'], limits, wrists)
                print(f'{path} PASS {summary}', flush=True)
            except (KeyError, OSError, ValueError, RuntimeError) as error:
                failed = True
                print(f'{path} FAIL {error}', flush=True)
    finally:
        robot.cleanup()
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
