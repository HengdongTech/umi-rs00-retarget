"""Offline opening at rest and independent CAD hinge sweeps for repeat 034."""
from math import sin

import numpy as np
import pinocchio as pin

from umi_replay.planning import repeat_034 as repeat
from umi_replay.validation.check_model import FINGERS
from umi_replay.kinematics.robot_description import verify_v2_034_meshes
from umi_replay.validation.verify_openings_034 import configure, DT
from umi_replay.validation.verify_rs00_mesh import load
from umi_replay.validation.verify_whole_body_mesh import MeshChecker


OBSERVED = np.array([.5666950345039368, .5104566216468811])
OPEN_SECONDS = 5.
MAX_DEPTH = 12


def starting_path(c, pose):
    # At the commanded 17-axis endpoint, before any further body motion.
    u = np.linspace(0., 1., round(OPEN_SECONDS / DT) + 1)[:, None]
    opening = OBSERVED + (1. - OBSERVED)*u**3*(10. - 15.*u + 6.*u**2)
    np.testing.assert_array_equal(opening[0], OBSERVED)
    np.testing.assert_allclose(opening[-1], 1., atol=1.e-12, rtol=0.)
    if not np.all(np.diff(opening, axis=0) >= 0.):
        raise ValueError('Non-monotone opening')
    fingers = c.layout.fingers
    rows = np.tile(pose, (len(opening), 1))
    rows[:, fingers] *= opening.repeat(2, axis=1)
    if not np.all((rows >= c.model.lowerPositionLimit) & (rows <= c.model.upperPositionLimit)):
        raise ValueError('Joint position outside model limits')
    # The maximum derivative of the unit quintic is 15/8 at halfway.
    peak = (1.-OBSERVED)*1.875/OPEN_SECONDS
    hinge = abs(pose[fingers])*peak.repeat(2)
    dofs = [c.model.joints[c.model.getJointId(j)].idx_v for j in FINGERS]
    if not np.all(hinge <= c.model.velocityLimit[dofs]):
        raise ValueError('Hinge speed over the URDF limit')
    print('Fixed 17-axis start. Initial normalized readings L/R', OBSERVED)
    print('5 s quintic to full opening. Peak fraction/s L/R', peak, 'CAD rad/s', hinge)
    for i, row in enumerate(rows):
        if pin.computeCollisions(c.model, c.data, c.geom, c.gd, row, True):
            k = next(k for k, r in enumerate(c.gd.collisionResults) if r.isCollision())
            raise ValueError(f'At rest opening at {i*DT} s, collision pair {k}')
    print(f'PASS start motion, {len(rows)} samples at {DT} s, 1357 pairs each. '
          'Linear opening-to-hinge model for this path only.', flush=True)


class HingeSweep:
    """Bound the motion of every finger triangle about its own parent hinge.

    For an interval of angular width w, moving from its center to either
    endpoint moves each vertex at most 2*r*sin(w/4). r bounds all distances
    to the hinge origin and thus to its axis. The same bound covers triangle
    interiors. Add both displacements for a pair with two moving fingers.
    Recursively refine only inconclusive intervals using their actual centers.
    No interpolation of the body path or individual opening law is assumed.
    """

    def __init__(self, checker, pose):
        self.c = checker
        self.pose = pose.copy()
        self.pose[checker.layout.fingers] *= .5
        ids = {checker.model.getJointId(n): i for i, n in enumerate(FINGERS)}
        meshes = {}
        for k, obj in enumerate(checker.geom.geometryObjects):
            if obj.parentJoint not in ids:
                continue
            idx = checker.layout.fingers[ids[obj.parentJoint]]
            xyz = obj.geometry.vertices() @ obj.placement.rotation.T + obj.placement.translation
            radius = np.linalg.norm(xyz, axis=1).max()
            angle = pose[idx]
            if not (np.isfinite(radius) and radius > 0 and 0 < abs(angle) < np.pi
                    and {0., angle} == {checker.model.lowerPositionLimit[idx],
                                        checker.model.upperPositionLimit[idx]}):
                raise ValueError('Unexpected hinge or mesh')
            meshes[k] = (idx, angle, radius)
            print(obj.name, 'radius bound mm', 1000*radius,
                  'root displacement bound mm', 2000*radius*sin(abs(angle)/4))
        if {i for i, _, _ in meshes.values()} != set(checker.layout.fingers):
            raise ValueError('Missing finger collision geometry')
        self.sweeps = {}
        for k, (pair, req) in enumerate(zip(checker.geom.collisionPairs,
                                             checker.gd.collisionRequests, strict=True)):
            parts = [meshes[j] for j in (pair.first, pair.second) if j in meshes]
            if not parts:
                continue
            margin = req.security_margin
            # The original margin remains in every child. Add 1 micron for roundoff.
            extra = sum(2*r*sin(abs(ang)/4) for _, ang, r in parts) + 1.e-6
            self.sweeps[k] = (margin, parts)
            req.security_margin = margin + extra
        self.queries = 0
        self.max_depth = 0
        self.refinements = 0
        print('Full CAD travel checked independently for all four hinges. '
              'Original pair margins plus motion bounds on', len(self.sweeps), 'finger pairs.')

    def _refine(self, k, q, intervals, depth):
        c = self.c
        margin, parts = self.sweeps[k]
        req = c.gd.collisionRequests[k]
        self.queries += 1
        self.max_depth = max(self.max_depth, depth)
        extra = []
        for (idx, angle, radius), (lo, hi) in zip(parts, intervals, strict=True):
            q[idx] = angle * (lo+hi)*.5
            extra.append(2*radius*sin(abs(angle)*(hi-lo)/4))
        req.security_margin = margin + sum(extra) + 1.e-6
        pin.updateGeometryPlacements(c.model, c.data, c.geom, c.gd, q)
        if not pin.computeCollision(c.geom, c.gd, k):
            return
        req.security_margin = margin
        if pin.computeCollision(c.geom, c.gd, k):
            raise ValueError(f'Clearance violation at normalized midpoints of {intervals}')
        if depth >= MAX_DEPTH:
            raise ValueError(f'Unresolved sweep at depth {depth}, opening intervals {intervals}')
        # Bisect whichever hinge currently has the larger displacement bound.
        j = int(np.argmax(extra))
        lo, hi = intervals[j]
        mid = .5*(lo+hi)
        for child in ((lo, mid), (mid, hi)):
            self._refine(k, q, intervals[:j]+[child]+intervals[j+1:], depth+1)

    def check(self, i, body):
        c = self.c
        self.pose[c.layout.moving] = body
        if not pin.computeCollisions(c.model, c.data, c.geom, c.gd, self.pose, False):
            return
        candidates = [k for k, result in enumerate(c.gd.collisionResults) if result.isCollision()]
        if not candidates:
            raise ValueError('Collision response without a corresponding pair')
        for k in candidates:
            pair = c.geom.collisionPairs[k]
            names = [c.geom.geometryObjects[j].name for j in (pair.first, pair.second)]
            if k not in self.sweeps:
                raise ValueError(f'Body clearance at tick {i}, {names}')
            self.refinements += 1
            req = c.gd.collisionRequests[k]
            enlarged = req.security_margin
            try:
                self._refine(k, self.pose.copy(), [(0., 1.)]*len(self.sweeps[k][1]), 0)
            except ValueError as e:
                raise ValueError(f'Tick {i}, pair {names}, {e}') from e
            finally:
                req.security_margin = enlarged


def verify():
    verify_v2_034_meshes()
    joints, _, _, measured = load(repeat.PATH)
    if not measured or len(joints) != repeat.SAMPLES:
        raise ValueError('Unexpected trajectory')
    checker = MeshChecker()
    checker.layout.check_positions(joints)
    pose = configure(checker)
    pose[checker.layout.moving] = joints[0]
    starting_path(checker, pose)
    sweeps = HingeSweep(checker, pose)
    sweeps.check(0, joints[0])
    print('PASS start posture, arbitrary independent CAD hinge angles within limits.', flush=True)
    for i in range(1, len(joints)):
        sweeps.check(i, joints[i])
    print('Refined pair instances', sweeps.refinements, 'interval queries', sweeps.queries,
          'maximum split depth', sweeps.max_depth)
    print(f'PASS independent finger sweeps at {len(joints)} float32 trajectory samples, '
          '1357 pairs per pose. Covers opening asynchrony within the CAD hinge ranges.')
    print('The usual exclusions apply, including internal finger linkages in each RS00. '
          'No assessment of finger contact, objects, cables, between-tick body motion, '
          'tracking error, true motor transmission, mechanical stops or safe activation.')


if __name__ == '__main__':
    verify()
