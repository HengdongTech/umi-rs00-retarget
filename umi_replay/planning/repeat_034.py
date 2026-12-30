"""One corrected 034 replay from its own stationary final pose. No robot link."""
import numpy as np

from umi_replay.planning import corrected_034 as original
from umi_replay.planning import snapshot_034 as snap
from umi_replay.grippers.replay_payload import default_payload, PROFILE_SHA256
from umi_replay.kinematics.robot_description import V2_034_MODEL_SHA256, verify_v2_034_meshes

OUT = original.OUT.parent/'repeat_034'
PATH = OUT/'timed_034.npz'
SAMPLES = 17336
REVISION = '034-mirrored-v1-from-end'
HASH = 'e4797228f57dae8fcd85d818e1994e8e842a60b1c1be764657a8a5ad267d5838'
WIRE_HASH = '593313727c95e45176dbb60c4245823c1577cf3bc86bd156e82f703482d75aa6'
KNOT_HASH = '384482f3c769fe2cf6c94db4120f273fbcd7b661ef6422c3a610de2a225c3025'


def assert_path(q):
    if (q.shape != (SAMPLES,17) or q.flags.writeable or q.dtype != np.dtype('<f8')
            or original.digest(q) != HASH or original.digest(q.astype('<f4')) != WIRE_HASH):
        raise ValueError('第 034 集末帧起步指令与已核对轨迹不符。')


def check_targets(ix, poses):
    if (ix.shape != (282,) or ix.dtype != np.dtype('<i8') or original.digest(ix) != KNOT_HASH
            or poses.shape != (282,2,4,4) or poses.dtype != np.dtype('<f8')
            or original.digest(poses) != original.POSE_HASH):
        raise ValueError('末帧起步的时间索引或双手目标已变化。')


def build():
    from umi_replay.planning.plan_034 import SCALE, timed_path, VMAX, HOLD
    verify_v2_034_meshes()
    _, plan = original.inputs()
    with np.load(original.PATH, allow_pickle=False) as last:
        prior, knots = last['command_mm_deg'], last['knot_indices']
        prior.setflags(write=False)
        original.assert_path(prior)
        original.check_targets(knots, last['poses_m'])
        np.testing.assert_array_equal(last['poses_m'], plan['poses_m'])
        np.testing.assert_array_equal(last['head_deg'], snap.HEAD_DEG)
    # A nominal, pinned final command is a repeatable reference. Never derive the
    # next start from an arbitrary live pose, a partial log or a fault sample.
    bridge = np.vstack([prior[-1], plan['q_si'][0]*SCALE])
    q, ix, plan = timed_path(bridge, plan, np.minimum(VMAX, 3.5))
    assert_path(q)
    check_targets(ix, plan['poses_m'])
    np.testing.assert_array_equal(q[0], prior[-1])
    np.testing.assert_array_equal(q[ix[0]-HOLD:], prior[knots[0]-HOLD:])
    np.testing.assert_array_equal(q[0], q[-1])
    ix.setflags(write=False)
    plan['poses_m'].setflags(write=False)
    return q, ix, plan


def export():
    from umi_replay.planning.plan_034 import model_check, sdk_fk, offline, DT
    q, ix, plan = build()
    robot = offline()
    try:
        if robot.get_sdk_version() != '00040701':
            raise ValueError('Wrong SDK')
        model_check(robot, q, ix, plan)
        tcp = sdk_fk(robot, q.astype('<f4').astype(float))[:,:,:3,3]
        speed = np.linalg.norm(np.diff(tcp,axis=0),axis=-1)/DT
        if not np.all(speed < .20):
            raise ValueError('TCP speed exceeds 0.20 m/s')
        print('Peak TCP speed m/s', speed.max(0))
        print('TCP minima and maxima in base_link (m)',tcp.min(0),tcp.max(0))
    finally:
        robot.cleanup()
    OUT.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(PATH, revision=REVISION, previous_plan_sha256=original.HASH,
                        command_mm_deg=q, knot_indices=ix, time_s=np.arange(len(q))*DT,
                        head_deg=snap.HEAD_DEG, head_tol_deg=snap.HEAD_TOL, source_s=plan['source_s'],
                        recorded_opening_lr=plan['recorded_opening_lr'], poses_m=plan['poses_m'],
                        urdf_sha256=V2_034_MODEL_SHA256, offline_only=True,
                        rs00_expected=default_payload(), rs00_profile_sha256=PROFILE_SHA256)
    print(PATH, HASH, WIRE_HASH)


if __name__ == '__main__':
    export()
