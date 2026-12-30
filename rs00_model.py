"""Offline mass properties of the fully open RS00 assemblies."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pinocchio as pin

from robot_description import LEGACY_RS00_URDF as URDF

REPORT = Path(__file__).resolve().parent / 'prepared/whole_body/rs00_model.md'
FACE_OFFSET = np.array([0., 0., .007])
EXPECTED_TIP_MM = np.array([-34.85, 0., 221.257751567])
PARTS = ('mount', 'base', 'motor', 'camera_body', 'left_finger', 'right_finger')


def open_posture(model):
    q = pin.neutral(model)
    for side in ('left', 'right'):
        for finger, limit in [('left', model.lowerPositionLimit), ('right', model.upperPositionLimit)]:
            joint = model.getJointId(f'{side}_taccap_{finger}_finger_joint')
            index = model.joints[joint].idx_q
            q[index] = limit[index]
    return q


def shift(mass, displacement):
    return mass * (np.dot(displacement, displacement) * np.eye(3) -
                   np.outer(displacement, displacement))


def assembly(model, data, xml, side, letter):
    # The combined v2.0 URDF already places arm_tcp at the SDK face. Only
    # the older 88 mm flange needs the additional 7 mm conversion.
    current = model.existFrame(f'arm_tcp_{letter}')
    reference = f'arm_tcp_{letter}' if current else f'flange_{letter}'
    offset_to_face = np.zeros(3) if current else FACE_OFFSET
    flange = data.oMf[model.getFrameId(reference)]
    prefix = f'{side}_taccap_'
    tip = flange.inverse() * data.oMf[model.getFrameId(prefix + 'eef_link')]
    np.testing.assert_allclose(tip.rotation, np.diag([-1., -1., 1.]), atol=1e-8)
    np.testing.assert_allclose((tip.translation - offset_to_face) * 1000, EXPECTED_TIP_MM,
                               rtol=0, atol=1e-5)
    # Pinocchio merges fixed-link inertias into the upstream wrist joint.
    # Read the original inertial elements so the wrist is excluded.
    parts = []
    for link in xml.findall('link'):
        name = link.attrib['name']
        inertia = link.find('inertial')
        if not name.startswith(prefix) or inertia is None:
            continue
        frame = flange.inverse() * data.oMf[model.getFrameId(name)]
        origin = inertia.find('origin')
        xyz = np.fromstring(origin.attrib['xyz'], sep=' ')
        rpy = np.fromstring(origin.attrib['rpy'], sep=' ')
        rotation = frame.rotation @ pin.rpy.rpyToMatrix(rpy)
        mass = float(inertia.find('mass').attrib['value'])
        values = inertia.find('inertia').attrib
        xx, xy, xz, yy, yz, zz = [float(values['i'+key]) for key in ('xx','xy','xz','yy','yz','zz')]
        tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
        parts.append((name, mass, frame.act(xyz), rotation @ tensor @ rotation.T))
    if {part[0] for part in parts} != {prefix + key + '_link' for key in PARTS}:
        raise ValueError(f'Unexpected {side} RS00 inertial links')
    total = sum(m for _, m, _, _ in parts)
    center = sum(m * p for _, m, p, _ in parts) / total
    central = sum(I + shift(m, p-center) for _, m, p, I in parts)
    if not np.all(np.linalg.eigvalsh(central) > 0):
        raise ValueError('Invalid central inertia')
    rows = []
    for label, offset in [(reference, np.zeros(3)), ('SDK 端面', offset_to_face)]:
        com = center - offset
        at_origin = central + shift(total, com)
        direct = sum(I + shift(m, p-offset) for _, m, p, I in parts)
        np.testing.assert_allclose(at_origin, direct, atol=1e-12, rtol=0)
        rows.append((label, total, com, tip.translation - offset, central, at_origin))
    return rows


def installed_assemblies(path=URDF):
    model = pin.buildModelFromUrdf(str(path))
    data = model.createData()
    pin.framesForwardKinematics(model, data, open_posture(model))
    xml = ET.parse(path)
    return [(name, *row) for name, side, letter in [('左', 'left', 'L'), ('右', 'right', 'R')]
            for row in assembly(model, data, xml, side, letter)]


def model_dynamics(path=URDF):
    """Skye CCS ToolD, flange origin tensor (SDK model, no hardware interaction)."""
    import hashlib
    tools = []
    for _, frame, mass, com, _, central, at_origin in installed_assemblies(path):
        if frame != 'SDK 端面':
            continue
        for tensor in (central, at_origin):
            eig = np.linalg.eigvalsh(tensor)
            if not (eig[0] > 0 and eig[0]+eig[1] >= eig[2]):
                raise ValueError('Nonphysical inertia')
        tools.append(np.r_[mass, 1000*com, at_origin[np.triu_indices(3)]].round(12).tolist())
    left, right = tools
    return dict(robot='V3.0_M6SC-696-V4.0', mount='RS00', source='open gripper model with adapter',
                urdf_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                frame='SDK flange origin at 95 mm', units=['kg','mm','kg m^2'],
                left_tool=left,right_tool=right)


def report():
    rows = installed_assemblies()
    lines = [
        '# 历史 RS00 全开姿态的模型对照',
        '',
        '**仅用于复算旧轨迹的 RS00 参数。不得用于其他夹爪。**',
        '',
        f'从 [URDF]({URDF}) 分别汇总两侧转接件、本体、电机、相机和两根手指。指关节取全开限位，'
        '夹爪空载。腕部和外部线缆不计入夹爪总成。SDK 端面原点位于对应法兰沿 +Z 方向 7 mm，坐标轴平行。',
        '',
        '| 侧别 | 参考系 | 总质量 (kg) | 质心 XYZ (mm) | 固定工具参考点 XYZ (mm) |',
        '|---|---|---:|---:|---:|',
    ]
    for name, frame, mass, com, tip, _, _ in rows:
        xyz = ', '.join(f'{x*1000:.4f}' for x in com)
        tcp = ', '.join(f'{x*1000:.4f}' for x in tip)
        lines.append(f'| {name} | {frame} | {mass:.6f} | {xyz} | {tcp} |')
    lines.extend([
        '',
        '两侧固定工具参考点均取 URDF 的 taccap_eef_link，已核对其相对端面的平移和绕 Z 轴 180° 的旋转。'
        '该参考点与全开指尖的实际接触位置有区别。',
        '',
        '## 惯量张量 (kg·m²)',
        '',
        '表中列出对称矩阵的上三角元素。各连杆惯量先转到法兰轴向，再按平行轴定理汇总。'
        '两个参考系的轴向相同，因此每侧的质心惯量相同。下表另列绕两个坐标原点的惯量。',
        '',
        '| 侧别 | 计算点 | Ixx | Ixy | Ixz | Iyy | Iyz | Izz |',
        '|---|---|---:|---:|---:|---:|---:|---:|',
    ])
    for name, frame, _, _, _, central, at_origin in rows:
        tensors = [(frame + ' 原点', at_origin)]
        if frame.startswith('flange_'):
            tensors.insert(0, ('总成质心', central))
        for point, tensor in tensors:
            values = ' | '.join(f'{x:.9f}' for x in tensor[np.triu_indices(3)])
            lines.append(f'| {name} | {point} | {values} |')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    text = report()
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(text, encoding='utf-8')
    print(text)
