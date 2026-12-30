"""Offline FK and self-collision checks for the imported Gento Skye assembly."""
import sys

import numpy as np
import pinocchio as pin

from umi_replay.kinematics.robot_description import ARM_FRAMES, FINGER_FRAMES, PACKAGES, URDF, sdk_left_limits


# Names are verbatim from the full-body SolidWorks export, including "jiont".
BODY = ('waist_jiont_1_prismatic', 'waist_joint_2', 'waist_joint_3')
ARMS = tuple(f'Joint{i}_{s}' for s in 'LR' for i in range(1, 8))
MOVING = BODY + ARMS
HEAD = ('head_joint_1', 'head_joint_2')
WHEELS = ('ZQ', 'ZQL', 'YQ', 'YQL', 'ZH', 'ZHL', 'YH', 'YHL')
FINGERS = tuple(f'{side}_taccap_{finger}_finger_joint' for side in ('left', 'right')
                for finger in ('left', 'right'))


class JointLayout:
    """Map the 17 trajectory columns to the model without assuming tree order."""

    def __init__(self, model):
        self.model = model
        names = MOVING + HEAD + WHEELS + FINGERS
        if set(model.names[1:]) != set(names) or model.nq != len(names) or model.nv != len(names):
            raise ValueError(f'Unexpected Skye joint layout: {list(model.names)}')
        joints = {name: model.joints[model.getJointId(name)] for name in names}
        if any(j.nq != 1 or j.nv != 1 for j in joints.values()):
            raise ValueError('Expected one scalar per joint')
        self.moving = np.array([joints[name].idx_q for name in MOVING])
        self.velocity = np.array([joints[name].idx_v for name in MOVING])
        self.arms = self.moving[3:]
        self.fingers = np.array([joints[name].idx_q for name in FINGERS])
        self.wheels = np.array([joints[name].idx_q for name in WHEELS])
        self.head = np.array([joints[name].idx_q for name in HEAD])
        self.lower = model.lowerPositionLimit[self.moving]
        self.upper = model.upperPositionLimit[self.moving]
        if not all(model.existFrame(n) for n in ('base_link', *ARM_FRAMES, *FINGER_FRAMES)):
            raise ValueError('Missing Skye base, arm_tcp or finger_tcp frame')
        if not np.allclose([self.lower[3], self.upper[3]], np.radians(sdk_left_limits()),
                           rtol=0, atol=1e-12):
            raise ValueError('Joint1_L limits disagree with the SDK')
        self.arm_tcp = tuple(model.getFrameId(n) for n in ARM_FRAMES)
        self.tips = tuple(model.getFrameId(n) for n in FINGER_FRAMES)

    def open_q(self):
        # Pinocchio's default URDF parser exposes both halves of the mimic pair.
        q = pin.neutral(self.model)
        left, right = self.fingers[::2], self.fingers[1::2]
        q[left] = self.model.lowerPositionLimit[left]
        q[right] = self.model.upperPositionLimit[right]
        if not np.array_equal(q[left], -q[right]) or not np.all(q[right] > 0):
            raise ValueError('Unexpected RS00 mimic limits')
        return q

    def check_positions(self, rows):
        if rows.ndim != 2 or rows.shape[1] != len(MOVING) or not np.isfinite(rows).all():
            raise ValueError('Expected finite N x 17 joint positions')
        bad = np.argwhere((rows < self.lower) | (rows > self.upper))
        if bad.size:
            k, j = bad[0]
            raise ValueError(f'URDF limit at knot {k}, {MOVING[j]}={rows[k,j]:.9g} '
                             f'outside [{self.lower[j]}, {self.upper[j]}]')


def arm_joints(model):
    return {model.getJointId(n) for n in ARMS + FINGERS}


def collision_model(model):
    geom = pin.buildGeomFromUrdf(model, str(URDF), pin.GeometryType.COLLISION,
                                 package_dirs=PACKAGES)
    if len(geom.geometryObjects) != 58:
        raise ValueError('Unexpected Skye mesh count')
    arms = arm_joints(model)
    # The two meshes inside each RS00 meet at the finger linkage. Never
    # exclude a pair spanning two tools or a tool and the rest of the robot.
    linkages = [set(map(model.getJointId, FINGERS[k:k+2])) for k in (0, 2)]
    for i, g in enumerate(geom.geometryObjects):
        for j in range(i):
            a, b = g.parentJoint, geom.geometryObjects[j].parentJoint
            if a not in arms and b not in arms:
                continue
            if a == b or {a, b} in linkages:
                continue
            if model.parents[a] == b or model.parents[b] == a:
                # Fixed RS00 links share Joint7, but are not mated to Link6.
                pair = (g.name, geom.geometryObjects[j].name)
                if not (any(n.startswith('Link6_') for n in pair)
                        and any('_taccap_' in n for n in pair)):
                    continue
            geom.addCollisionPair(pin.CollisionPair(j, i))
    data = geom.createData()
    for pair, req in zip(geom.collisionPairs, data.collisionRequests):
        names = {geom.geometryObjects[i].name for i in (pair.first, pair.second)}
        nested = any(names == {f'Link5_{s}_0', f'Link7_{s}_0'} for s in 'LR')
        req.security_margin = 0. if nested else .015
    return geom, data


def verify(inputs):
    m = pin.buildModelFromUrdf(str(URDF))
    layout = JointLayout(m)
    d = m.createData()
    q = layout.open_q()
    q[layout.moving[0]] = float(inputs['lift_mm']) / 1000
    worst = np.zeros(2)
    for joints, poses in zip(inputs['joints'], inputs['poses'], strict=True):
        q[layout.arms] = np.radians(joints.ravel())
        layout.check_positions(q[layout.moving][None, :])
        pin.framesForwardKinematics(m, d, q)
        for tip, pose in zip(layout.tips, poses, strict=True):
            fk = d.oMf[tip]
            mm = np.linalg.norm(fk.translation * 1000 - pose[:3, 3])
            deg = np.degrees(np.linalg.norm(pin.log3(fk.rotation.T @ pose[:3, :3])))
            if not (mm < 0.1 and deg < 0.01):
                raise ValueError(f'URDF TCP mismatch {mm} mm / {deg} degrees')
            worst = np.maximum(worst, [mm, deg])
    print(f'URDF peak TCP errors {worst[0]:.5f} mm, {worst[1]:.5f} degrees', flush=True)
    geom, gd = collision_model(m)
    samples = inputs['samples']
    for k, joints in enumerate(samples):
        q[layout.arms] = np.radians(joints.ravel())
        if not (np.all(q >= m.lowerPositionLimit) and np.all(q <= m.upperPositionLimit)):
            raise ValueError(f'URDF joint limit at sample {k}')
        if pin.computeCollisions(m, d, geom, gd, q, True):
            pair = next(p for p, r in zip(geom.collisionPairs, gd.collisionResults) if r.isCollision())
            links = [geom.geometryObjects[i].name for i in (pair.first, pair.second)]
            raise ValueError(f'Insufficient clearance at sample {k}: {links}')
    print(f'Open-gripper mesh checks passed for {len(samples)} samples, '
          f'{len(geom.collisionPairs)} pairs each')


if __name__ == '__main__':
    with np.load(sys.argv[1], allow_pickle=False) as data:
        verify(data)
