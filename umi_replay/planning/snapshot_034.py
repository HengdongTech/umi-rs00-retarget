"""Ep. 034 approach from one specific measured Skye posture. Offline only."""
import hashlib
import json

import numpy as np

from umi_replay.kinematics.robot_description import V2_034_MODEL_SHA256, verify_v2_034_meshes
from umi_replay import ROOT

OUT = ROOT/'prepared/skye_rs00/start_1798546946813836310'
PATH = OUT/'timed_034.npz'
SNAPSHOTS = (
    ('v2_start_034_1798546924880445828.json', 'dea3eedb71c6af1921f0de527a5419a5f5c39aab730672eee00ab565b875a0d2'),
    ('v2_start_034_1798546946813836310.json', 'f99a4585f63df44fdddba48ab2ead0ded953fb99b1e345a60a926c5a044d8f93'),
)
HEAD_DEG = (-0.10787200927734375, -0.02260437048971653)
HEAD_TOL = .01
SAMPLES = 18232
HASH = '5ffc160705a8030563bf80a094dd7225f8018c72255d21d105a6aad46de4656d'
WIRE_HASH = 'b11f610840dff027f833c432176f53364b9c19bb8e44b99e3ad2594cda34f693'


def readings():
    result = []
    for name, digest in SNAPSHOTS:
        data = (ROOT/'runs/rs00'/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f'Unexpected start snapshot {name}')
        record = json.loads(data)
        if (record['model_sha256'] != V2_034_MODEL_SHA256
                or record['states'] != [dict(cur=0, cmd=0, err=0)]*5
                or not np.array_equal(record['head_deg'], HEAD_DEG)
                or record['units'] != ['mm']+['deg']*16):
            raise ValueError('Unexpected starting conditions')
        result.append(record)
    np.testing.assert_allclose(result[0]['measured'], result[1]['measured'], atol=.0001, rtol=0.)
    return result


def assert_path(q):
    if (q.shape != (SAMPLES,17) or q.flags.writeable or q.dtype != np.dtype('<f8')
            or hashlib.sha256(q.tobytes()).hexdigest() != HASH
            or hashlib.sha256(q.astype('<f4').tobytes()).hexdigest() != WIRE_HASH):
        raise ValueError('第 034 集快照轨迹或指令精度与已核对的版本不同。')


def build():
    from umi_replay.planning.plan_034 import inputs, timed_path, VMAX
    from umi_replay.validation.simulate_034 import NAMES
    verify_v2_034_meshes()
    first, second = readings()
    bridge, plan = inputs()
    for record in (first, second):
        if record['axes'] != NAMES or not np.array_equal(bridge[0], record['required_start']):
            raise ValueError('Snapshot does not describe the original 034 approach')
    bridge[0] = second['measured']
    q, ix, plan = timed_path(bridge, plan, np.minimum(VMAX, 3.5))
    assert_path(q)
    np.testing.assert_array_equal(q[0], second['measured'])
    return q, ix, plan


def export():
    from umi_replay.planning.plan_034 import model_check, sdk_fk, offline, DT
    from umi_replay.grippers.replay_payload import PROFILE_SHA256, default_payload
    q, ix, plan = build()
    robot = offline()
    try:
        model_check(robot, q, ix, plan)
        tcp = sdk_fk(robot, q.astype(np.float32).astype(float))
        speed = np.linalg.norm(np.diff(tcp[:, :, :3, 3], axis=0), axis=-1) / DT
        print('Peak TCP speed m/s', speed.max(axis=0))
        if not np.all(speed < .20):
            raise ValueError('TCP speed check failed')
    finally:
        robot.cleanup()
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(PATH, command_mm_deg=q, knot_indices=ix, time_s=np.arange(len(q))*DT,
                        head_deg=HEAD_DEG, head_tol_deg=HEAD_TOL, source_s=plan['source_s'],
                        recorded_opening_lr=plan['recorded_opening_lr'], offline_only=True,
                        rs00_expected=default_payload(), rs00_profile_sha256=PROFILE_SHA256,
                        urdf_sha256=V2_034_MODEL_SHA256, snapshot_sha256=SNAPSHOTS[-1][1])
    print(PATH)


if __name__ == '__main__':
    export()
