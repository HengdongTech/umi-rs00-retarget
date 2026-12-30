"""Pinned, retimed mirrored-v1 recording. Only export and verify here, no SDK link."""
import hashlib
import json
from io import BytesIO

import numpy as np

from umi_replay.planning import snapshot_034 as snap
from umi_replay.kinematics.robot_description import (ARM_FRAMES, FINGER_FRAMES, V2_034_MODEL_SHA256,
                               verify_v2_034_meshes)
from umi_replay.grippers.replay_payload import PROFILE_SHA256, default_payload

OUT = snap.ROOT/'prepared/skye_rs00/corrected_034'
PATH = OUT/'timed_034.npz'
START = snap.ROOT/'runs/rs00/stationary_034_1798552569192388945.json'
START_HASH = '0885ca1892d6b8edf0a0ebf31efeaeba309cf392710e643b2ce558561f63e1bc'
CANDIDATE = snap.OUT/'fisheye_034/mirrored_v1_offline_034.npz'
CANDIDATE_HASH = 'ded7580f0cd002d00fd0dd7a711495aebb155e109bb18e924873483db1a06479'
HASH = 'cc9484b7a10a966a0952b0a2f52e1389bf858f7bba41a45900b1b525baacf96b'
WIRE_HASH = '68c3d31e66d5340fb1e836e76d909e0c0c7a8ee395d8a50d598aad63d7d27841'
KNOT_HASH = 'aed6f0230dff45a5c4597fd1ec56a131d9693a66e8bfb61971c61e8fc428ab37'
POSE_HASH = '223d8dc4334f7af11499caf18fe49ab371e6770c9bb178cdbee2c06c82931e5c'
SAMPLES = 18839
REVISION = '034-mirrored-v1-1798552569192388945'


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def assert_path(q):
    if (q.shape != (SAMPLES, 17) or q.flags.writeable or q.dtype != np.dtype('<f8')
            or digest(q) != HASH or digest(q.astype('<f4')) != WIRE_HASH):
        raise ValueError('修正版 034 轨迹或指令精度与核对版本不一致。')


def check_targets(ix, poses):
    if (ix.shape != (282,) or ix.dtype != np.dtype('<i8') or digest(ix) != KNOT_HASH
            or poses.shape != (282, 2, 4, 4) or poses.dtype != np.dtype('<f8')
            or digest(poses) != POSE_HASH):
        raise ValueError('修正版 034 的时间索引或双手目标不一致。')


def corrected_poses(old):
    # Change the recording's local axes once. The flange and ToolD stay fixed.
    result = old.copy()
    result[:, :, :3, 0] = old[:, :, :3, 1] * np.array([1., -1.])[:, None]
    result[:, :, :3, 1] = old[:, :, :3, 0] * np.array([-1., 1.])[:, None]
    return result


def inputs():
    raw = START.read_bytes()
    if hashlib.sha256(raw).hexdigest() != START_HASH:
        raise ValueError('第 034 集实测起点已变化。')
    record = json.loads(raw)
    if (record['model_sha256'] != V2_034_MODEL_SHA256
            or record['units'] != ['mm'] + ['deg']*16
            or not np.all(np.abs(np.asarray(record['head_deg'])-snap.HEAD_DEG) <= snap.HEAD_TOL)
            or not np.allclose(record['tool_dyna'], default_payload(), rtol=1.e-5, atol=1.e-6)):
        raise ValueError('起点配置和预检条件不匹配。')
    buf = CANDIDATE.read_bytes()
    if hashlib.sha256(buf).hexdigest() != CANDIDATE_HASH:
        raise ValueError('第 034 集换轴预览解已变化。')
    with np.load(BytesIO(buf), allow_pickle=False) as f:
        plan = dict(f)
    if (str(plan['urdf_sha256']) != V2_034_MODEL_SHA256 or tuple(plan['tcp_frames']) != FINGER_FRAMES
            or tuple(plan['arm_frames']) != ARM_FRAMES or not bool(plan['offline_only'])
            or str(plan['source_convention']) != 'mirrored-v1' or int(plan['episode']) != 34
            or str(plan['fingers']) != 'fixed open' or bool(plan['retimed'])):
        raise ValueError('Unexpected preview solution')
    buf = (snap.ROOT/'gento-neck-replay-10/ep_034.npz').read_bytes()
    if hashlib.sha256(buf).hexdigest() != '3e7f94a2fe26d9042d96d67a90cfa6c0611ab83681020be71ae6a62f0a8ab727':
        raise ValueError('Unexpected recording')
    with np.load(BytesIO(buf), allow_pickle=False) as raw:
        old = np.concatenate((raw['base_T_tcp_state_m'][:1],raw['base_T_tcp_action_m']))
        np.testing.assert_array_equal(plan['poses_m'], corrected_poses(old))
        np.testing.assert_array_equal(plan['source_s'], np.r_[raw['state_time_s'][0],raw['action_target_time_s']])
        np.testing.assert_array_equal(plan['recorded_opening_lr'], np.vstack(
            (raw['state20'][:1],raw['action20']))[:, [9,19]])
    return record, plan


def build():
    from umi_replay.planning.plan_034 import SCALE, timed_path, VMAX
    from umi_replay.validation.simulate_034 import NAMES
    verify_v2_034_meshes()
    record, plan = inputs()
    if record['axes'] != NAMES:
        raise ValueError('Unexpected axis order')
    bridge = np.vstack([record['measured'], plan['q_si'][0] * SCALE])
    q, ix, plan = timed_path(bridge, plan, np.minimum(VMAX, 3.5))
    assert_path(q)
    check_targets(ix, plan['poses_m'])
    np.testing.assert_array_equal(q[0], record['measured'])
    ix.setflags(write=False)
    plan['poses_m'].setflags(write=False)
    return q, ix, plan


def export():
    from umi_replay.planning.plan_034 import model_check, sdk_fk, offline, DT
    q, ix, plan = build()
    r = offline()
    try:
        if r.get_sdk_version() != '00040701':
            raise RuntimeError('Wrong SDK')
        model_check(r, q, ix, plan)
        tcp = sdk_fk(r, q.astype('<f4').astype(float))
        velocity = np.linalg.norm(np.diff(tcp[:,:,:3,3], axis=0), axis=-1)/DT
        print('TCP peak m/s', velocity.max(0))
        if not np.all(velocity < .20):
            raise ValueError('TCP speed exceeds 0.20 m/s')
        print('TCP XYZ minima and maxima (m) in base_link')
        print(tcp[:,:,:3,3].min(0), tcp[:,:,:3,3].max(0))
    finally:
        r.cleanup()
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(PATH, revision=REVISION, command_mm_deg=q, knot_indices=ix,
                        time_s=np.arange(len(q))*DT, head_deg=snap.HEAD_DEG, head_tol_deg=snap.HEAD_TOL,
                        source_s=plan['source_s'], recorded_opening_lr=plan['recorded_opening_lr'],
                        rs00_expected=default_payload(), rs00_profile_sha256=PROFILE_SHA256,
                        urdf_sha256=V2_034_MODEL_SHA256, snapshot_sha256=START_HASH,
                        offline_only=True, poses_m=plan['poses_m'])
    print(PATH, HASH, WIRE_HASH)


if __name__ == '__main__':
    export()
