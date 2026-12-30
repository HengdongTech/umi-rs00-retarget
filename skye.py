"""Offline Gento Skye kinematics. Lengths in mm and angles in degrees."""
from configparser import ConfigParser
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parent
SDK = Path('/home/nvidia/Desktop/1.0.7.1/00040701/00040701')
INI = SDK.parent / 'cfg_default/robot.ini'
sys.path.insert(0, str(SDK))
from PYTHON_SDK.GentoRobot import GentoRobot, FX_InvKineSolverParams


MODEL = Path('/opt/kernelmind/apex/install/marvin_description/share/marvin_description'
             '/mjcf/Gento_Skye_v1/Gento_Skye_v1.xml')


def home_angles():
    model = ET.parse(MODEL)
    names = ['waist_joint_1', 'waist_joint_2', 'waist_joint_3', 'Head_J1_Joint', 'Head_J2_Joint']
    names.extend(f'Joint{i}_{side}' for side in 'LR' for i in range(1, 8))
    if [x.get('name') for x in model.findall('.//worldbody//joint')] != names:
        raise RuntimeError('Unexpected Skye joint order')
    key, = model.findall(".//keyframe/key[@name='home']")
    q = np.array(key.attrib['qpos'].split(), dtype=float)
    expected = [.66, 0, 0, 0, 0, 1.57, -1.13, -1.18, -1.57, -.423, -.147, .298,
                -1.57, -1.13, 1.18, -1.57, .423, -.147, -.298]
    if not np.array_equal(q, expected):
        raise RuntimeError('Installed Home differs from the reviewed keyframe')
    return np.degrees(q[5:].reshape(2, 7))


def check(code, operation):
    if code != 0:
        raise RuntimeError(f'{operation} failed (SDK {code})')


def arm_params(arm):
    cfg = ConfigParser(interpolation=None)
    with INI.open() as f:
        cfg.read_file(f)

    def values(section, keys):
        return [cfg.getfloat(f'R.A{arm}.{section}', k) for k in keys.split()]

    def links(section, keys):
        return [values(f'L{i}.{section}', keys) for i in range(7)]

    dh = 'Alpha A D Theta'
    return dict(robot_type=cfg.getint(f'R.A{arm}.BASIC', 'Type'),
                DH=links('DH', dh) + [values('FLANGE', dh)],
                PNVA=links('BASIC', 'LimitPos LimitNeg VelMax AccMax') + [[0] * 4],
                BOUND=[values('CTRL', ' '.join(f'BD67{q}{j}' for j in range(3)))
                       for q in ['PP', 'NP', 'NN', 'PN']],
                GRV=values('BASIC', 'GravityX GravityY GravityZ'),
                MASS=[row[0] for row in links('DYNAMIC', 'M')],
                MCP=links('DYNAMIC', 'MRX MRY MRZ'),
                I=links('DYNAMIC', 'InertiaXX InertiaXY InertiaXZ InertiaYY InertiaYZ InertiaZZ'))


def offline():
    robot = GentoRobot(precision=6)
    robot.kine_log_level(0)
    for arm in (0, 1):
        check(robot.init_single_arm_manual(arm, **arm_params(arm)), 'initialize offline kinematics')
    return robot


# SDK arm FK includes a 95 mm wrist offset,
# i.e. the URDF's 88 mm flange plus the 7 mm to the adapter face.
LIFT = 659.942
TOOL = np.diag([-1., -1., 1., 1.])
TOOL[:3, 3] = [-34.85, 0., 12. + 209.257751567]
DIRECTIONS = (-60., -10.)  # XZ elbow plane reference in each arm base
SEEDS = [[-59, 30, 116, -133, -127, -41, -32],
         [44, 79, -93, -137, 91, 1, 5]]


def arm_bases(robot):
    bases = np.array(robot.skye_body_forward_kinematics([LIFT, 0., 0.]))
    if bases.shape != (2, 4, 4) or not np.isfinite(bases).all():
        raise RuntimeError(f'Skye body FK failed: {bases}')
    bases[:, :3, 3] += [180.48, 0., 362.13]
    return bases


def forward_tcp(robot, joints):
    bases = arm_bases(robot)
    poses = np.empty((len(joints), 2, 4, 4))
    for arm in (0, 1):
        check(robot.set_tool(arm, TOOL.tolist()), 'set local RS00 transform')
        for i, q in enumerate(joints[:, arm]):
            fk = np.asarray(robot.forward_kinematics(arm, q.tolist()))
            if fk.shape != (4, 4) or not np.isfinite(fk).all():
                raise RuntimeError(f'Invalid arm {arm} FK at sample {i}')
            poses[i, arm] = bases[arm] @ fk
    return poses


def solve(robot, targets, seeds=SEEDS):
    """Run controller-independent IK and verify each result by SDK FK."""
    bases = arm_bases(robot)
    joints = np.empty((len(targets), 2, 7))
    worst = np.zeros(2)
    for arm, angle in enumerate(np.radians(DIRECTIONS)):
        check(robot.set_tool(arm, TOOL.tolist()), 'set local RS00 transform')
        ref = seeds[arm]
        for k, pose in enumerate(np.linalg.inv(bases[arm]) @ targets[:, arm]):
            p = FX_InvKineSolverParams()
            p.m_Input_IK_RefJoint[:] = ref
            p.m_Input_IK_TargetTCP[:] = pose.ravel()
            p.m_Input_IK_ZSPType = 1
            p.m_Input_IK_ZSPPara[:3] = [np.cos(angle), 0., np.sin(angle)]
            result = robot.inverse_kinematics(arm, p)
            # Native code rejects out-of-range/limit errors. Avoid the Python
            # wrapper's trailing flags (C FX_BOOL is one byte, wrapper uses int).
            if result is not p:
                raise RuntimeError(f'arm {arm}, sample {k}: SDK IK failed ({result})')
            ref = p.m_Output_RetJoint[:]
            joints[k, arm] = ref
            actual = np.asarray(robot.forward_kinematics(arm, ref))
            if actual.shape != (4, 4):
                raise RuntimeError(f'arm {arm}, sample {k}: SDK FK failed ({actual})')
            mm = np.linalg.norm(actual[:3, 3] - pose[:3, 3])
            cosine = (np.trace(actual[:3, :3].T @ pose[:3, :3]) - 1) / 2
            deg = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
            if not (mm < 0.1 and deg < 0.01):
                raise RuntimeError(f'arm {arm}, sample {k}: FK error {mm} mm, {deg} deg')
            worst = np.maximum(worst, [mm, deg])
    print(f'SDK peak TCP errors {worst[0]:.5f} mm, {worst[1]:.5f} degrees')
    return joints
