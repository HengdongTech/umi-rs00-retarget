"""Offline diagnosis of the mirrored-v1 rolling axes. Never updates the controller plan."""
import json
import numpy as np
from umi_replay.kinematics import whole_body as wb
from umi_replay.kinematics.fixed_base import solve_fixed, residual
from umi_replay.kinematics.robot_description import require_v2_034_model
from umi_replay.planning.snapshot_034 import OUT as SNAP_OUT

OUT=SNAP_OUT/'fisheye_034'
CANDIDATE=OUT/'mirrored_v1_offline_034.npz'

def corrected_targets():
    time, old, opening=wb.load_episode(34)
    info=json.loads((wb.DATA/'source-meta/info.json').read_text())
    archive=json.loads((wb.DATA/'manifest.json').read_text())
    if (info['tcp_frame_convention']!='mirrored-v1' or info['collection_stack']!='taccap-collector'
            or archive['source_revision']!='26b6bfaa930b5507d88323be50240da3ced2f9b5'):
        raise ValueError('Unrecognized recording convention')
    # Columns in the original logged UMI axes. The exported EEF used [Y,Z,X] on BOTH hands.
    x,y,z=np.eye(3)
    old_basis=np.column_stack((y,z,x))
    np.testing.assert_array_equal(old_basis,archive['tool_rotation_umi_to_rs00'])
    # RS00 +Z points to the fingertips, +Y is the left finger, -X is the camera side.
    # In mirrored-v1 the left hand has Y and Z reversed with respect to the right.
    bases=np.stack([np.column_stack((z,-y,x)), np.column_stack((-z,y,x))])
    target=old.copy()
    umi=old[...,:3,:3]@old_basis.T
    target[...,:3,:3]=umi@bases
    np.testing.assert_array_equal(target[...,:3,3],old[...,:3,3])
    np.testing.assert_array_equal(target[...,:3,2],old[...,:3,2])
    np.testing.assert_allclose(target[...,:3,1],umi[...,:3,1]*np.array([-1.,1.])[:,None])
    np.testing.assert_allclose(-target[...,:3,0],umi[...,:3,2]*np.array([-1.,1.])[:,None])
    np.testing.assert_allclose(np.linalg.det(target[...,:3,:3]),1.,atol=1e-10)
    return time,target,opening

def solve():
    require_v2_034_model()
    t,poses,opening=corrected_targets()
    kin=wb.Kinematics()
    seed=wb.solve(kin,34,poses)
    # The unconstrained branch crowds the left fingers against the trunk near
    # sample 203 and the left forearm near sample 240. Bias only redundant
    # degrees of freedom, then check both original translations and new rotations.
    lo,hi=wb.clearance_problem(34,len(poses))
    lo[195:260,0]=.582
    lo[224:260,1]=np.deg2rad(-.7)
    seed=wb.optimize(kin,poses,seed,lo,hi,wb.WEIGHTS,
                     [(14,.001,.05,.0001),(10,.0003,.003,.00001),
                      (10,.0001,.0001,.000001),(10,.00001,1.e-6,0.),(5,1.e-6,1.e-8,0.)],.25)
    q=solve_fixed(kin,poses,seed)
    kin.layout.check_positions(q)
    mm,deg=residual(kin,poses,q)
    if not (mm<.05 and deg<.005):
        raise ValueError('Pose mismatch')
    OUT.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(CANDIDATE,source_s=t,poses_m=poses,q_si=q,recorded_opening_lr=opening,
                        tcp_frames=wb.FINGER_FRAMES,arm_frames=wb.ARM_FRAMES,
                        urdf_sha256=wb.model_hash(),offline_only=True,episode=34,
                        source_convention='mirrored-v1',fingers='fixed open',retimed=False)
    print(f'Offline only. {len(q)} targets, residual {mm:.8f} mm, {deg:.8f} degrees')

if __name__=='__main__':
    solve()
