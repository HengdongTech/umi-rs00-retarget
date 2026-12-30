"""Offline coordinated IK of the original two TCPs. No SDK or robot connection."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
from umi_replay.validation.check_model import URDF, MOVING, JointLayout, pin
from umi_replay.kinematics.robot_description import ARM_FRAMES, FINGER_FRAMES, model_hash
from umi_replay.kinematics.fixed_base import solve_fixed
from umi_replay import ROOT

DATA = ROOT / 'gento-neck-replay-10'
OUT = ROOT / 'prepared' / 'skye_rs00'
SHA256 = {
    34: '3e7f94a2fe26d9042d96d67a90cfa6c0611ab83681020be71ae6a62f0a8ab727',
    68: '436e4b5c1f931f8cb2d95008e9ab213c39d06930985f0ab7a3932f68cdc1e48f',
    102: 'f896d31332e893e9211d95b52906832f8c272cebe5aef60a9a659297136a581e',
    136: '909cc3729731f052b3212d1e70f0d3b17c64a0c0aa96a7950caf43c7c09b603d',
    170: '13094a745611493b089ea748d705e1c8f5f9ad8b6d5975338f9f45eef9f11742',
    204: 'ea7a467cc1a57d039f2eae28840da1f8f8bb57d95cdb20dbe61a39888766a85f',
    238: '0505000af75ba619bce6253f89af2d44ded40bbd56d72a5248cd676baf536f1d',
    272: 'dccc6ea0f1f7da92c9a97f12753ba05a3d6c40faf145203b9cc742cd4406a88a',
    306: '3facb366ad47144518e326c1564d3bff54c846dfd9369773b85909c7d8e7747d',
}
DOF = len(MOVING)
ARM_LO = [-166., -94., -166., -141., -166., -56., -86.]
ARM_HI = [166., 94., 166., -14., 166., 56., 86.]
LOW = np.r_[.04, np.deg2rad([-70., -22.] + ARM_LO * 2)]
HIGH = np.r_[.84, np.deg2rad([-.5, 22.] + ARM_HI * 2)]
WEIGHTS = np.array([4., 1.6, 1.6] + [1.] * 14)


def load_episode(ep):
    path = DATA / f'ep_{ep:03d}.npz'
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[ep]:
        raise ValueError(f'Changed recording {path}')
    with np.load(path, allow_pickle=False) as d:
        times = np.r_[d['state_time_s'][0], d['action_target_time_s']]
        state, action = d['base_T_tcp_state_m'], d['base_T_tcp_action_m']
        np.testing.assert_allclose(times, np.arange(len(times)) / 30, atol=1e-10)
        np.testing.assert_allclose(state[1:], action[:-1], atol=1e-10)
        poses = np.concatenate((state[:1], action))
        openings = np.vstack((d['state20'][:1], d['action20']))[:, [9, 19]]
    if not np.isfinite(poses).all() or not ((0 <= openings) & (openings <= 1)).all():
        raise ValueError('Invalid episode')
    return times, poses, openings


def seed(ep):
    lift = .56 if ep in (34, 68, 136, 170, 306) else .76
    return np.r_[lift, np.deg2rad([-10, 0, 145,-52,-105,-115,-117,20,-40,
                                   -145,-52,105,-115,117,20,40])]


class Kinematics:
    def __init__(self):
        self.model = pin.buildModelFromUrdf(str(URDF))
        self.data = self.model.createData()
        self.layout = JointLayout(self.model)
        self.tips = self.layout.tips
        self.full = self.layout.open_q()

    def linearize(self, qs, poses):
        error = np.empty((len(qs), 2, 6))
        jac = np.empty((len(qs), 2, 6, self.model.nv))
        for k,(q, targets) in enumerate(zip(qs, poses)):
            self.full[self.layout.moving] = q
            pin.computeJointJacobians(self.model, self.data, self.full)
            for a,tip in enumerate(self.tips):
                fk = pin.updateFramePlacement(self.model, self.data, tip)
                error[k,a,:3] = targets[a,:3,3] - fk.translation
                error[k,a,3:] = pin.log3(targets[a,:3,:3] @ fk.rotation.T)
                jac[k,a] = pin.getFrameJacobian(self.model, self.data, tip, pin.LOCAL_WORLD_ALIGNED)
        return error, jac[..., self.layout.velocity]


def step(q, ref, error, jac, damping, smooth, posture, low, high, weights):
    # Pose Jacobians only couple joints at a single instant. Smoothing adds
    # first and second temporal differences, giving a banded normal system.
    n = len(q)
    error[:,:,3:] *= .25
    jac[:,:,3:] *= .25
    J = jac.reshape(n,12,DOF)
    JT = J.transpose(0,2,1)
    H = JT @ J
    g = (JT @ error.reshape(n,12,1)).reshape(n,DOF)
    diag = np.arange(DOF)
    bound_err = np.clip(q, low, high)-q
    H[:,diag,diag] += (damping+posture)*weights**2 + .5*(bound_err!=0)
    g += posture*weights**2*(ref-q) + .5*bound_err
    for j in (8,15):
        # The SDK BD67 wrist constraints here are |J7|+1.025|J6| <= 110.5 deg.
        w = q[:,j:j+2]
        coef = np.sign(w)*[1.025,1.]
        excess = np.maximum(np.sum(coef*w,axis=1) - np.radians(106.),0.)
        g[:,j:j+2] -= .5*excess[:,None]*coef
        H[:,j:j+2,j:j+2] += .5*(excess>0)[:,None,None]*coef[:,:,None]*coef[:,None,:]
    band = np.zeros((2*DOF+1,n*DOF))
    for k in range(DOF):
        band[k].reshape(n,DOF)[:,:DOF-k] = np.diagonal(H,offset=-k,axis1=1,axis2=2)
    for order,stencil,weight in [(1,[-1,1],smooth),(2,[1,-2,1],smooth*4)]:
        diff = np.diff(q,n=order,axis=0)*weight*weights**2
        for i,c in enumerate(stencil):
            block=slice(i,n-order+i)
            g[block] -= c*diff
            for j in range(i,order+1):
                band[(j-i)*DOF].reshape(n,DOF)[block] += c*stencil[j]*weight*weights**2
    return solveh_banded(band,g.ravel(),lower=True,overwrite_ab=True).reshape(q.shape)


def bounds(n, extended):
    lower = np.tile(LOW, (n, 1))
    upper = np.tile(HIGH, (n, 1))
    if extended:
        lower[:, 0], upper[:, 0] = .03, .849
        lower[:, 2], upper[:, 2] = np.radians([-24, 24])
        lower[:, 3:] = np.radians([-167.7, -95.7, -167.7, -142.7, -167.7, -57.7, -87.7]*2)
        upper[:, 3:] = np.radians([167.7, 95.7, 167.7, -9, 167.7, 57.7, 87.7]*2)
    return lower, upper


def initial_problem(ep, n):
    posture = seed(ep)
    weights = WEIGHTS.copy()
    lower, upper = bounds(n, ep in (34, 68, 102, 204, 272))
    # These posture preferences select redundant solutions. The original TCP
    # targets, including both orientations, remain the optimization objectives.
    if ep in (34, 68, 272):
        posture[:3] = [.78 if ep == 272 else .54, 0., 0.]
        weights[1:3] = [7., 3.]
    elif ep == 102:
        weights[1:3] = [6., 2.]
        posture[:3] = [.69, np.radians(-1.), np.radians(18.)]
        posture[10:] = np.deg2rad([-82,-55,80,-95,76,22,-31])
        lower[:, 2] = 0.
        lower[:, 11] = np.deg2rad(-75.)
    elif ep == 204:
        # The usual high lift puts the torso in the left gripper path.
        weights[1:3] = [3., 2.]
        lower[:, 0], upper[:, 0] = .05, .30
        posture[:3] = [.14, -.2, .1]
        posture[3:] = np.deg2rad([-75,-60,80,-100,110,12,6,75,-60,-80,-100,-110,12,-6])
    return posture, lower, upper, weights


def clearance_problem(ep, n):
    lower, upper = bounds(n, True)
    if ep == 34:
        # Right wrist near peak flexion.
        upper[:, 14:16] = np.deg2rad([167.85, 57.85])
    elif ep == 102:
        # Keep the right forearm clear of the front of the torso.
        lower[100:120, 10] = np.deg2rad(-67.)
        lower[99:121, 11] = np.deg2rad(-76.)
    elif ep == 204:
        # Clear the top of the head and keep the right elbow away from the base.
        lower[:, 0], upper[:, 0] = .05, .065
        upper[124:149, 0] = .054
        lower[190:, 11] = np.deg2rad(-76.)
    elif ep == 272:
        # The left motor casing passes close to the lower waist.
        lower[123:209, 0], upper[123:209, 0] = .8285, .8295
        lower[123:209, 1], upper[123:209, 1] = np.deg2rad([-.24, -.2])
    return lower, upper


def optimize(kin, poses, ref, low, high, weights, schedule, trust):
    q = np.broadcast_to(ref, (len(poses), DOF)).copy()
    # Never let legacy posture preferences override an imported joint limit.
    lower, upper = kin.layout.lower, kin.layout.upper
    np.clip(q, lower, upper, out=q)
    for count, damping, smooth, posture in schedule:
        for _ in range(count):
            err, jac = kin.linearize(q, poses)
            jac[..., lower == upper] = 0.
            delta = step(q, ref, err, jac, damping, smooth, posture, low, high, weights)
            q += delta / np.maximum(1., np.max(np.abs(delta)*weights, axis=1, keepdims=True)/trust)
            np.clip(q, lower, upper, out=q)
    return q


def solve(kin, ep, poses):
    # Each pass reduces damping and temporal regularization as the Cartesian
    # residuals get smaller. Check actual constraints independently after fitting.
    first = [(22,.003,.035,.00025), (15,.0004,.007,.00002),
             (12,.0001,.0005,.000001), (12,.00001,.000001,0.)]
    refine = [(18,.001,.05,.0001), (12,.0003,.003,.00001), (10,.0001,.0001,.000001),
              (12,.00001,1e-6,0.), (5,1e-6,1e-8,0.)]
    q = optimize(kin, poses, *initial_problem(ep, len(poses)), first, .35)
    if ep in (34,102,204,272):
        q = optimize(kin, poses, q, *clearance_problem(ep, len(poses)), WEIGHTS, refine, .25)
    if ep == 204:
        # Equivalent shoulder angles avoid the long sweep through both tools
        # on the transitions to and from this low-lift posture.
        for j in (3, 10):
            if kin.layout.lower[j] == kin.layout.upper[j]:
                continue
            q[:, [j, j+2]] -= np.sign(q[:, [j, j+2]]) * np.pi
            q[:, j+1] *= -1.
    return q


def run(ep, output):
    t, poses, opening = load_episode(ep)
    kin = Kinematics()
    try:
        candidate = solve(kin, ep, poses)
        q = solve_fixed(kin, poses, candidate)
        kin.layout.check_positions(q)
    except ValueError as error:
        print(f'第 {ep:03} 集未生成固定底盘轨迹。{error}', flush=True)
        return False
    err, _ = kin.linearize(q, poses)
    mm = np.linalg.norm(err[:, :, :3], axis=2)*1000.
    deg = np.degrees(np.linalg.norm(err[:, :, 3:], axis=2))
    summary = f'ep_{ep:03d} {len(q)} knots, peak errors {mm.max():.6f} mm / {deg.max():.6f} deg'
    if not (np.isfinite(q).all() and mm.max() < .05 and deg.max() < .005):
        print('REJECT', summary, flush=True)
        return False
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / f'ep_{ep:03}.npz', source_s=t, poses_m=poses,
                        q_si=q, recorded_opening_lr=opening, errors_si=err,
                        urdf_sha256=model_hash(), arm_frames=ARM_FRAMES,
                        tcp_frames=FINGER_FRAMES, offline_only=True)
    print('Offline IK only, independent SDK and mesh checks required.', summary, flush=True)
    return True


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episodes', nargs='+', type=int, choices=list(SHA256))
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    passed = [run(ep, args.output) for ep in args.episodes]
    raise SystemExit(0 if all(passed) else 1)
