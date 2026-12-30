"""Offline import and joint-mapping tests for the full-body Skye assembly."""
import hashlib
import subprocess
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from umi_replay.kinematics.robot_description import (FINGER_X_MM, FINGER_Z_MM, PACKAGE_ROOT, PACKAGES,
                               PARALLEL_URDF, SOURCE_URDF, URDF, parallel_urdf,
                               replay_urdf, sdk_left_limits)

OPEN_RAD = 0.5047492196767601
SIDES = (('left', 'L'), ('right', 'R'))


class SkyeImportTests(unittest.TestCase):
    def check_resources(self, xml, links, visual, collision, expected_hash):
        self.assertEqual(len(xml.findall('link')), links)
        self.assertEqual(len(xml.findall('joint')), links - 1)
        paths = set()
        for kind, count in (('visual', visual), ('collision', collision)):
            meshes = xml.findall(f'link/{kind}/geometry/mesh')
            self.assertEqual(len(meshes), count)
            for mesh in meshes:
                uri = mesh.attrib['filename']
                self.assertTrue(uri.startswith('package://'), uri)
                paths.add(uri.removeprefix('package://'))
        # Hash each distinct URI and its file contents in a deterministic order.
        digest = hashlib.sha256()
        for rel in sorted(paths):
            path = PACKAGE_ROOT / rel
            self.assertTrue(path.is_file(), rel)
            digest.update(rel.encode() + b'\0' + hashlib.sha256(path.read_bytes()).digest())
        self.assertEqual(digest.hexdigest(), expected_hash)

    def test_source_and_resources(self):
        self.assertEqual(hashlib.sha256(SOURCE_URDF.read_bytes()).hexdigest(),
                         'a4062313f2ca0433bb8fcb58a6411a5883891656c80389b281f5413113c651fe')
        self.assertEqual(URDF.read_bytes(), replay_urdf())
        self.check_resources(ET.parse(URDF), 68, 91, 58,
                             'b12ce954d7b7c2117f6eafc38321e1289fdae5784f99585cc7b72da4ea98cad2')

    def test_skye_v2_shoulders(self):
        self.assertEqual(sdk_left_limits(), (-170., 170.))
        find = "joint[@name='Joint1_L']"
        original = ET.parse(SOURCE_URDF).find(find)
        self.assertEqual(original.find('origin').get('xyz'), '0 0.2305 0.4425')
        self.assertEqual(original.find('limit').get('lower'), '0')
        self.assertEqual(original.find('limit').get('upper'), '0')
        for path in (PARALLEL_URDF, URDF):
            xml = ET.parse(path)
            derived = xml.find(find)
            self.assertEqual(derived.find('origin').get('xyz'), '0 0.2305 0.4335')
            self.assertEqual(derived.find('origin').get('rpy'), original.find('origin').get('rpy'))
            right = "joint[@name='Joint1_R']/origin"
            self.assertEqual(xml.find(right).get('xyz'), '0 -0.2305 0.4335')

    def test_parallel_grippers(self):
        self.assertEqual(PARALLEL_URDF.read_bytes(), parallel_urdf())
        xml = ET.parse(PARALLEL_URDF)
        self.check_resources(xml, 60, 56, 56,
                             '7c533110c401e3b92ca926d9acdbbbb62dd904708e3f4961278a03d863d7a096')
        for side in 'LR':
            for number in (10, 11):
                joint = xml.find(f"joint[@name='Arm_{side}{number}_Joint']")
                self.assertEqual(joint.get('type'), 'prismatic')
                limit = joint.find('limit')
                self.assertEqual([float(limit.get(i)) for i in ('lower','upper')], [0., .04])
            self.assertEqual(joint.find('mimic').attrib,
                             dict(joint=f'Arm_{side}10_Joint', multiplier='1', offset='0'))
            tip = xml.find(f"joint[@name='finger_tcp_{side}_joint']")
            self.assertEqual(tip.find('parent').get('link'), f'arm_tcp_{side}')
            self.assertEqual(tip.find('origin').get('xyz'), '0 0 0.16925')

    def test_rs00_grippers(self):
        xml = ET.parse(URDF)
        self.assertEqual((FINGER_X_MM, FINGER_Z_MM), (-34.85, 221.257751567))
        for side, letter in SIDES:
            for obsolete in (f'Link8_{letter}', f'Link_{side.title()}_wrist',
                             *(f'Arm_{letter}{n}_Link' for n in (9, 10, 11))):
                self.assertIsNone(xml.find(f"link[@name='{obsolete}']"))
            prefix = side + '_taccap_'
            fingers = [prefix + f + '_finger_joint' for f in ('left', 'right')]
            for name, bounds in zip(fingers, [(-OPEN_RAD, 0.), (0., OPEN_RAD)], strict=True):
                joint = xml.find(f"joint[@name='{name}']")
                self.assertEqual(joint.get('type'), 'revolute')
                self.assertEqual(joint.find('axis').get('xyz'), '1 0 0')
                self.assertEqual(tuple(float(joint.find('limit').get(k))
                                       for k in ('lower', 'upper')), bounds)
            mimic = xml.find(f"joint[@name='{fingers[0]}']/mimic")
            self.assertEqual(mimic.attrib, dict(joint=fingers[1], multiplier='-1', offset='0'))
            self.assertIsNone(xml.find(f"joint[@name='{fingers[1]}']/mimic"))
            masses = [float(link.find('inertial/mass').get('value'))
                      for link in xml.findall('link')
                      if link.get('name').startswith(prefix) and link.find('inertial') is not None]
            self.assertEqual(len(masses), 6)
            self.assertAlmostEqual(sum(masses), .965, places=6)

    def test_pinocchio(self):
        # Isolate Pinocchio from native libraries loaded by the SDK test suite.
        result = subprocess.run([sys.executable, '-B', '-m', 'tests.test_skye_urdf', '--geometry'],
                                capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


def verify_geometry():
    import numpy as np
    import pinocchio as pin
    from umi_replay.validation.verify_whole_body_mesh import MeshChecker
    from umi_replay.kinematics.whole_body import Kinematics

    checker = MeshChecker()
    model, layout = checker.model, checker.layout
    visual = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.VISUAL,
                                   package_dirs=PACKAGES)
    np.testing.assert_equal([model.nq, model.nv, len(visual.geometryObjects),
                             len(checker.geom.geometryObjects)], [31, 31, 91, 58])
    del visual
    geom = checker.geom
    margins = {
        frozenset(geom.geometryObjects[i].name for i in (p.first, p.second)): r.security_margin
        for p, r in zip(geom.collisionPairs, checker.gd.collisionRequests, strict=True)
    }
    np.testing.assert_equal([len(geom.collisionPairs), len(margins)], [1357, 1357])
    wrists = {frozenset((f'Link5_{s}_0', f'Link7_{s}_0')) for s in 'LR'}
    np.testing.assert_equal({p for p, margin in margins.items() if margin == 0}, wrists)
    np.testing.assert_allclose([v for p, v in margins.items() if p not in wrists], .015)
    for side, letter in SIDES:
        prefix = side + '_taccap_'
        for part in ('mount', 'base', 'motor', 'camera_body'):
            pair = frozenset((f'Link6_{letter}_0', prefix + part + '_link_0'))
            np.testing.assert_allclose(margins[pair], .015)
        fingers = [prefix + f + '_finger_link_0' for f in ('left', 'right')]
        np.testing.assert_equal(frozenset(fingers) in margins, False)
        for finger in fingers:
            for other in ('base_link_0', 'Link5_L_0', 'Link5_R_0'):
                np.testing.assert_allclose(margins[frozenset((finger, other))], .015)
    for a in ('left', 'right'):
        for b in ('left', 'right'):
            pair = frozenset((f'left_taccap_{a}_finger_link_0', f'right_taccap_{b}_finger_link_0'))
            np.testing.assert_allclose(margins[pair], .015)
    np.testing.assert_equal(layout.moving, [8, 9, 10, *range(11, 18), *range(20, 27)])
    np.testing.assert_equal(layout.velocity, layout.moving)
    q = layout.open_q()
    q[layout.moving[0]] = .66
    np.testing.assert_allclose(q[layout.fingers], [-OPEN_RAD, OPEN_RAD]*2)
    np.testing.assert_equal(q[layout.head], 0.)
    np.testing.assert_equal(q[layout.wheels], 0.)
    np.testing.assert_allclose([layout.lower[3], layout.upper[3]], np.deg2rad([-170., 170.]))
    positions = q[layout.moving][None, :]
    pin.framesForwardKinematics(model, checker.data, q)
    for (name, side), arm, tip in zip(SIDES, layout.arm_tcp, layout.tips, strict=True):
        shoulder = model.jointPlacements[model.getJointId('Joint1_'+side)]
        np.testing.assert_allclose(shoulder.translation,
                                   [0., .2305 if side == 'L' else -.2305, .4335], atol=1e-12)
        fk = checker.data.oMf
        wrist = fk[model.getFrameId('Link7_'+side)].inverse() * fk[arm]
        np.testing.assert_allclose(wrist.translation, [0., -.095, 0.], atol=1e-12)
        np.testing.assert_allclose(wrist.rotation, pin.rpy.rpyToMatrix(1.5708, -1.5708, 0.), atol=1e-12)
        np.testing.assert_allclose(fk[arm].homogeneous,
                                   fk[model.getFrameId('TCP_Link_'+side)].homogeneous, atol=1e-12)
        np.testing.assert_allclose(fk[tip].homogeneous,
                                   fk[model.getFrameId(name+'_taccap_eef_link')].homogeneous, atol=1e-12)
        tool = fk[arm].inverse() * fk[tip]
        # The right EEF in the Xense export has a 3.56e-12 m lateral offset.
        np.testing.assert_allclose(tool.translation, [-.03485, 0., .221257751567],
                                   rtol=0., atol=1e-11)
        np.testing.assert_allclose(tool.rotation, np.diag([-1., -1., 1.]), atol=1e-12)
    targets = np.array([[checker.data.oMf[i].homogeneous for i in layout.tips]])
    # The EEF marks the closed-tip reference, independent of current opening.
    closed = q.copy()
    closed[layout.fingers] = 0.
    pin.framesForwardKinematics(model, checker.data, closed)
    np.testing.assert_allclose([checker.data.oMf[i].homogeneous for i in layout.tips],
                               targets[0], atol=1e-12)
    err, jac = Kinematics().linearize(positions, targets)
    np.testing.assert_allclose(err, 0., atol=1e-12)
    np.testing.assert_allclose(jac[0, :, :3, 0], [[0., 0., 1.]] * 2, atol=1e-12)
    np.testing.assert_equal(jac[0, 0, :, 10:], 0.)
    np.testing.assert_equal(jac[0, 1, :, 3:10], 0.)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'neutral.npz'
        np.savez(path, q_si=positions, poses_m=targets)
        checker.verify(path, dense=True, transition=False)
        positions[0, 3] = np.deg2rad(161.82)
        layout.check_positions(positions)
        positions[0, 3] = np.deg2rad(170.01)
        np.savez(path, q_si=positions, poses_m=targets)
        with np.testing.assert_raises_regex(ValueError, 'Joint1_L'):
            checker.verify(path, dense=True, transition=False)


if __name__ == '__main__':
    if sys.argv[1:] == ['--geometry']:
        verify_geometry()
    else:
        unittest.main()
