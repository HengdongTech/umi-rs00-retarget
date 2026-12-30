"""Compare the recorded load to the mounted RS00 along 034. No robot SDK or I/O to Apex."""
import json

import numpy as np
import pinocchio as pin

from umi_replay.validation.check_model import JointLayout, MOVING
from umi_replay.grippers.replay_payload import default_payload
from umi_replay.kinematics.robot_description import URDF, require_v2_034_model
from umi_replay.planning import snapshot_034 as plan


def recorded_load():
    path = plan.ROOT / 'runs/rs00/v2_start_034_1798548279081330970.json'
    data = json.loads(path.read_text())
    diag = json.loads(path.with_suffix('.diagnostic.json').read_text())
    if (diag['snapshot'] != path.name or data['plan_sha256'] != plan.HASH
            or data['model_sha256'] != plan.V2_034_MODEL_SHA256 or data['frame'] != 95824):
        raise ValueError('Unexpected controller snapshot')
    # Use the archived pre-change precision only after verifying every rounded field.
    archived = json.loads((plan.OUT/'apex_revision_4.json').read_text())
    if (archived['previous_revision'] != 3 or archived['applied_revision'] != 4
            or not np.array_equal([archived['after'][s] for s in ('left', 'right')], default_payload())):
        raise ValueError('Unexpected archived Apex revision or RS00 profile')
    load = np.array([archived['before'][s] for s in ('left', 'right')], float)
    rounded = np.array([[round(float(x),6) for x in row] for row in load.astype('<f4')])
    if (load.shape != (2,10) or not np.isfinite(load).all()
            or not np.array_equal(rounded, data['tool_dyna'])
            or not np.array_equal(rounded[:, [0,1,2,3,4,7,9]], diag['internal'])):
        raise ValueError('Archived Apex profile differs from recorded controller feedback')
    return load


def gravity_delta(actual, reference):
    """Joint gravity differences from the two tool models, evaluated at the same poses."""
    require_v2_034_model()
    model = pin.buildModelFromUrdf(str(URDF))
    layout = JointLayout(model)
    q = layout.open_q()
    q[layout.head] = np.deg2rad(plan.HEAD_DEG)
    data = model.createData()
    with np.load(plan.PATH, allow_pickle=False) as f:
        commands = f['command_mm_deg']
        commands.setflags(write=False)
        plan.assert_path(commands)
        np.testing.assert_array_equal(f['head_deg'], plan.HEAD_DEG)
    rows = commands.astype('<f4') / np.r_[1000., np.full(16, 180./np.pi)]
    layout.check_positions(rows)
    # First moments are expressed at the same SDK wrist face for both payloads.
    g = np.array([0.,0.,-9.80665])
    force = (reference[:,0:1] - actual[:,0:1])*g
    first = (reference[:,0:1]*reference[:,1:4] - actual[:,0:1]*actual[:,1:4])/1000.
    delta = np.zeros((len(rows),len(MOVING)))
    for k,row in enumerate(rows):
        q[layout.moving] = row
        pin.computeJointJacobians(model,data,q)
        for arm,frame in enumerate(layout.arm_tcp):
            pose = pin.updateFramePlacement(model,data,frame)
            jac = pin.getFrameJacobian(model,data,frame,pin.LOCAL_WORLD_ALIGNED)
            torque = np.cross(pose.rotation @ first[arm], g)
            delta[k] += jac[:,layout.velocity].T @ np.concatenate((force[arm],torque))
    np.testing.assert_allclose(delta[:,0], force[:,2].sum(), atol=1e-8, rtol=0)
    return delta


def main():
    actual = recorded_load()
    reference = default_payload()
    print('离线对照，使用 20:44 存档。Apex 第 3 版与 20 项静态、14 项内部回读一致。')
    print('Apex 第 3 版 kg', actual[:,0], 'Apex 第 4 版与回放 RS00 模型 kg', reference[:,0])
    print('每侧质量差 g', np.abs(actual[:,0]-reference[:,0])*1000)
    print('每侧质心距离 mm', np.linalg.norm(actual[:,1:4]-reference[:,1:4], axis=1).round(3))
    delta = gravity_delta(actual,reference)
    peak = np.max(abs(delta),axis=0)
    print(f'第 034 集含过渡共 {len(delta)} 帧，估计升降重力差 {peak[0]:.3f} N')
    for label,idx in [('腰部',slice(1,3)),('左臂',slice(3,10)),('右臂',slice(10,17))]:
        j = np.arange(17)[idx][np.argmax(peak[idx])]
        print(f'{label}重力矩差峰值 {peak[j]:.3f} N·m，{MOVING[j]}，第 {np.argmax(abs(delta[:,j]))} 帧')
    print('仅比较静态重力项，不包含加速度和接触力。未连接硬件、未修改生效配置。此结果不能用于放行真机。')


if __name__ == '__main__':
    main()
