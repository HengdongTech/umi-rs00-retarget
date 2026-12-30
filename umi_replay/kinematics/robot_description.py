"""Reproducible offline Skye URDF. No native SDK imports or controller access."""
from configparser import ConfigParser
import hashlib
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from umi_replay import ROOT

PACKAGE_ROOT = ROOT / 'models' / 'skye_gripper' / 'source'
SOURCE_URDF = PACKAGE_ROOT / 'Gento Skye urdf' / 'urdf' / 'Gento Skye urdf.urdf'
URDF = PACKAGE_ROOT.parent / 'skye_replay.urdf'
PARALLEL_URDF = URDF.with_name('skye_parallel.urdf')
RS00_PACKAGE = 'taccap_slave_rs00_description'
RS00_SOURCES = {
    'left': '3dc01abba9993bfd57c493f1df253492665121b0a28cbb8ad1da39257640c574',
    'right': '4d1c6b0115a905d521c19519f394ab092468aeea8618a0eb3d0153284e3e3530',
}
PACKAGES = [str(PACKAGE_ROOT)]
SDK_INI = Path('/home/nvidia/Desktop/1.0.7.1/00040701/cfg_default/robot.ini')
# Skye v2.0 dimension confirmed for this project. The SDK uses the same
# m_dArm2Pitch in FXSkyeBodyKinematics.cpp for both arms, relative to the waist.
SHOULDER_Z_M = 0.4335
ARM_FRAMES = ('arm_tcp_L', 'arm_tcp_R')
FINGER_FRAMES = ('finger_tcp_L', 'finger_tcp_R')
# RS00 fixed EEF at the centre of the closed fingertips, in the SDK face frame.
FINGER_X_MM, FINGER_Z_MM = -34.85, 221.257751567
PARALLEL_Z_MM = 169.25
FINGER_YAW = math.pi

# Only historical RS00 calculations and the old hardware plans use this model.
LEGACY_RS00_URDF = Path('/home/nvidia/Projects/xense-grippers/urdf/Gento_Skye_v1_rs00.urdf')
RS00_PLAN_SHA256 = '7e867dc3e1cc9baa8cd89bb2b148c9fd23808e2b094daaf4015f6cadc980e223'
# Only the 034 stream has been checked on the v2.0 body with both RS00s.
V2_034_MODEL_SHA256 = '8053c9e0f99b9562ccd383377ef6889658508cbc99cf8e7afb10144269709ba3'
V2_034_COLLISION_SHA256 = '73aa9159a48f16299cea5ba7afdceb09043d1712db1347ea7fba8cf83d1a220e'


def _left_axis():
    cfg = ConfigParser(interpolation=None)
    with SDK_INI.open() as stream:
        cfg.read_file(stream)
    return cfg['R.A0.L0.BASIC']


def sdk_left_limits():
    axis = _left_axis()
    return axis.getfloat('LimitNeg'), axis.getfloat('LimitPos')


def skye_body():
    """Derive a corrected Skye v2.0 without editing the archived CAD export."""
    root = ET.parse(SOURCE_URDF).getroot()
    # The supplied assembly has L=442.5 mm, R=433.5 mm. Correct the origin
    # locally in waist_Link_3, never by shifting world-space hand targets.
    for side, y in (('L', '0.2305'), ('R', '-0.2305')):
        joint = root.find(f"joint[@name='Joint1_{side}']")
        origin = joint.find('origin')
        xyz = origin.get('xyz').split()
        if (joint.find('parent').get('link') != 'waist_Link_3'
                or xyz[:2] != ['0', y] or len(xyz) != 3
                or float(xyz[2]) not in ((.4425, SHOULDER_Z_M) if side == 'L' else (SHOULDER_Z_M,))):
            raise ValueError(f'Unexpected Skye shoulder origin for Joint1_{side}')
        origin.set('xyz', f'0 {y} {SHOULDER_Z_M}')
    axis = _left_axis()
    lower, upper = sdk_left_limits()
    if (lower, upper) != (-170., 170.):
        raise ValueError('SDK 左臂首轴限位与当前核对的配置不同')
    limit = root.find("joint[@name='Joint1_L']/limit")
    limit.attrib.update(lower=str(math.radians(lower)), upper=str(math.radians(upper)),
                        velocity=str(math.radians(axis.getfloat('VelMax'))),
                        effort=str(axis.getfloat('TorqueMax')))
    return root


def parallel_urdf():
    """Reproduce the previously imported parallel gripper for comparison."""
    root = skye_body()
    for side, arm, finger in zip('LR', ARM_FRAMES, FINGER_FRAMES, strict=True):
        for parent, child, z, yaw in [('TCP_Link_'+side, arm, 0., 0.),
                                      (arm, finger, PARALLEL_Z_MM / 1000., FINGER_YAW)]:
            ET.SubElement(root, 'link', name=child)
            joint = ET.SubElement(root, 'joint', name=child+'_joint', type='fixed')
            ET.SubElement(joint, 'parent', link=parent)
            ET.SubElement(joint, 'child', link=child)
            ET.SubElement(joint, 'origin', xyz=f'0 0 {z}', rpy=f'0 0 {yaw}')
    ET.indent(root, space='  ')
    return ET.tostring(root, encoding='utf-8', xml_declaration=True) + b'\n'


def fixed(root, parent, child, yaw=0.):
    joint = ET.SubElement(root, 'joint', name=child + '_joint', type='fixed')
    ET.SubElement(joint, 'parent', link=parent)
    ET.SubElement(joint, 'child', link=child)
    ET.SubElement(joint, 'origin', xyz='0 0 0', rpy=f'0 0 {yaw}')


def replay_urdf():
    """Use the entire v2.0 chassis and arms, replacing both tools at TCP_Link."""
    root = skye_body()
    root.set('name', 'Gento_Skye_v2_RS00')
    for side, letter, arm, finger in zip(('left', 'right'), 'LR', ARM_FRAMES, FINGER_FRAMES, strict=True):
        face = 'TCP_Link_' + letter
        # Remove the parallel gripper, bracket and its own wrist camera together.
        removed = {f'Link8_{letter}', f'Link_{side.title()}_wrist',
                   *(f'Arm_{letter}{n}_Link' for n in (9, 10, 11))}
        joints = [j for j in root.findall('joint') if j.find('child').get('link') in removed]
        if (len(joints) != 5 or {j.find('parent').get('link') for j in joints} - removed != {face}
                or any(j.find('parent').get('link') in removed and j not in joints
                       for j in root.findall('joint'))):
            raise ValueError(f'Unexpected parallel gripper tree on {letter}')
        for j in joints:
            root.remove(j)
            root.remove(root.find(f"link[@name='{j.find('child').get('link')}']"))
        path = PACKAGE_ROOT / RS00_PACKAGE / 'urdf' / f'taccap_g1_slave_rs00_{side}_with_mount.urdf'
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != RS00_SOURCES[side]:
            raise ValueError(f'Unexpected {side} RS00 source')
        gripper = ET.fromstring(raw)
        for elem in gripper.iter():
            for attr in ('name', 'link', 'joint'):
                if elem is not gripper and elem.get(attr):
                    elem.set(attr, side + '_' + elem.get(attr))
            if elem.tag == 'mesh':
                rel = elem.get('filename').removeprefix('../')
                if not rel.startswith(f'meshes/{side}/') or not (PACKAGE_ROOT / RS00_PACKAGE / rel).is_file():
                    raise ValueError(f'Unexpected RS00 mesh {rel}')
                elem.set('filename', f'package://{RS00_PACKAGE}/{rel}')
        root.extend(gripper)
        ET.SubElement(root, 'link', name=arm)
        ET.SubElement(root, 'link', name=finger)
        fixed(root, face, arm)
        # TCP_Link already includes 95 mm. The 12 mm adapter is in the Xense URDF.
        fixed(root, arm, side + '_taccap_mount_link', FINGER_YAW)
        fixed(root, side + '_taccap_eef_link', finger)
    ET.indent(root, space='  ')
    return ET.tostring(root, encoding='utf-8', xml_declaration=True) + b'\n'


def model_hash():
    data = URDF.read_bytes()
    if data != replay_urdf():
        raise ValueError('当前模型与源文件或 SDK 配置不一致，请复核后运行 python3 -m umi_replay.kinematics.robot_description')
    return hashlib.sha256(data).hexdigest()


def require_rs00_plan():
    """Old joint samples and tool settings were checked on one specific URDF."""
    if hashlib.sha256(URDF.read_bytes()).hexdigest() != RS00_PLAN_SHA256:
        raise RuntimeError('当前 URDF 与旧 RS00 轨迹和负载的验证模型不同。'
                           '请先核对关节限位、工具坐标和负载，再重新规划与验证。')


def require_v2_034_model():
    """Verify the exact reviewed URDF including joint layout, side and tool mounting."""
    if model_hash() != V2_034_MODEL_SHA256:
        raise RuntimeError('当前 URDF 与第 034 集核对过的 Skye v2.0 + RS00 装配不同。')


def verify_v2_034_meshes():
    """Run only before linking. The collision mesh URIs are pinned by the model hash."""
    require_v2_034_model()
    paths = sorted({m.get('filename').removeprefix('package://')
                    for m in ET.parse(URDF).findall('link/collision/geometry/mesh')})
    digest = hashlib.sha256()
    for rel in paths:
        digest.update(hashlib.sha256((PACKAGE_ROOT / rel).read_bytes()).digest())
    if len(paths) != 58 or digest.hexdigest() != V2_034_COLLISION_SHA256:
        raise RuntimeError('第 034 集核对过的碰撞网格已更改。')


def portable_archive():
    """Bundle the same model with relative STL paths for standalone viewers."""
    from zipfile import ZipFile, ZIP_DEFLATED
    model_hash()
    xml = ET.parse(URDF)
    paths = {}
    dirs = {'Gento Skye urdf': 'skye', 'Pro-m6-696': 'arms', RS00_PACKAGE: 'rs00'}
    for mesh in xml.findall('.//mesh'):
        rel = mesh.get('filename').removeprefix('package://')
        package, subpath = rel.split('/meshes/')
        name = 'meshes/' + dirs[package] + '/' + subpath
        mesh.set('filename', name)
        paths[name] = PACKAGE_ROOT / rel
    archive = URDF.with_name('Gento_Skye_v2_RS00.zip')
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED, compresslevel=3) as z:
        z.writestr('Gento_Skye_v2_RS00.urdf', ET.tostring(xml.getroot(), encoding='utf-8',
                                                        xml_declaration=True))
        for name, path in sorted(paths.items()):
            z.write(path, name)
        for name in ('NOTICE.md', 'LICENSE', 'LICENSES/robosuite.txt', 'UPSTREAM.txt',
                     'config/upstream.json', 'docs/TACCAP_FLANGE_FRAMES-zh.md'):
            z.write(PACKAGE_ROOT / RS00_PACKAGE / name, 'xense/' + name)
    return archive


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', action='store_true', help='另存相对网格路径的独立 ZIP')
    args = parser.parse_args()
    URDF.write_bytes(replay_urdf())
    print(URDF, model_hash())
    if args.archive:
        print(portable_archive())
