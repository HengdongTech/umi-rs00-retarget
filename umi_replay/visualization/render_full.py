"""Only render fixed-base paths matching the finger_tcp frames and joint limits."""
import os
from umi_replay import ROOT
os.environ['OPENBLAS_NUM_THREADS'] = '1'
from pathlib import Path
import argparse
import multiprocessing as mp
import subprocess
import numpy as np
import cv2
from umi_replay.validation.check_model import JointLayout, URDF, pin
from umi_replay.visualization.preview_034 import meshes, renderer

CLIPS = Path('/tmp/skye_fixed')
from umi_replay.kinematics.fixed_base import CHAPTERS as EPISODES, require_fixed, check_base
S = 600
AA = 2
cam=np.array([.86,-.5,.2]); cam/=np.linalg.norm(cam)
right=np.cross([0,0,1],cam); right/=np.linalg.norm(right)
view=np.array([right,np.cross(right,cam),cam])*253
shift=np.array([300,555,0])-view@[.34,0,0]


def load(ep):
    if ep not in EPISODES:
        raise ValueError(f'第 {ep:03} 集没有固定底盘章节')
    with np.load(ROOT/f'gento-neck-replay-10/ep_{ep:03}.npz') as src:
        ts=np.r_[src['state_time_s'][0],src['action_target_time_s']]
        tcp=np.concatenate([src['base_T_tcp_state_m'][:1],src['base_T_tcp_action_m']])
        opening=np.vstack((src['state20'][:1],src['action20']))[:,[9,19]]
    np.testing.assert_allclose(ts,np.arange(len(ts))/30,atol=1e-8)
    if ep==0:
        path=ROOT/'prepared/ep_000_from_home_retimed.npz'
    else:
        path=ROOT/f'prepared/whole_body/ep_{ep:03}.npz'
    with np.load(path) as plan:
        check_base(plan)
        np.testing.assert_allclose(plan['source_s'],ts,atol=1e-8)
        np.testing.assert_array_equal(plan['recorded_opening_lr'],opening)
        if ep==0:
            if plan['joints_deg'].shape!=(263,2,7):
                raise ValueError('Unexpected 000 sequence')
            q=np.zeros((263,17))
            q[:,0]=float(plan['lift_mm'])/1000.
            q[:,3:]=np.radians(plan['joints_deg']).reshape(263,14)
        else:
            q=require_fixed(plan)
            np.testing.assert_allclose(plan['poses_m'],tcp,rtol=0,atol=1e-9)
    if q.shape!=(len(ts),17) or not np.isfinite(q).all():
        raise ValueError('Invalid pose sequence')
    return q,tcp


def paint(img,zbuf,meshes,data,offset=shift):
    for i,tri,col in meshes:
        tr=view@data.oMf[i].homogeneous[:3]
        tr[:,3]+=offset
        tr=np.ascontiguousarray(tr*AA,dtype='f')
        draw(img.ctypes.data,zbuf.ctypes.data,img.shape[1],img.shape[0],tri.ctypes.data,len(tri),tr.ctypes.data,col.ctypes.data)


def verify_fk(model, layout, q17, tcp):
    """Keep this strict. Geometric comparisons of old poses live in preview*.py."""
    data=model.createData()
    q=layout.open_q()
    if (not len(q17) or tcp.shape != (len(q17),2,4,4) or not np.isfinite(tcp).all()
            or not np.allclose(tcp[:,:,3],[0.,0.,0.,1.],atol=1e-9,rtol=0)):
        raise ValueError('Invalid target transforms')
    rot=tcp[:,:,:3,:3]
    if not (np.allclose(rot.swapaxes(-1,-2)@rot, np.eye(3),atol=1e-6,rtol=0)
            and np.allclose(np.linalg.det(rot),1.,atol=1e-6,rtol=0)):
        raise ValueError('Invalid target orientations')
    if q17.shape != (len(tcp),17) or not np.isfinite(q17).all():
        raise ValueError('Invalid pose sequence')
    xyz_err=rot_err=0.
    for row,poses in zip(q17,tcp,strict=True):
        q[layout.moving]=row
        pin.framesForwardKinematics(model,data,q)
        for i,p in zip(layout.tips,poses,strict=True):
            fk=data.oMf[i]
            xyz_err=max(xyz_err,1000*np.linalg.norm(fk.translation-p[:3,3]))
            rot_err=max(rot_err,np.degrees(np.linalg.norm(pin.log3(fk.rotation.T@p[:3,:3]))))
    failures=[]
    if not (xyz_err<.10 and rot_err<.01):
        failures.append(f'Pose mismatch. finger_tcp 指心与目标的最大偏差 {xyz_err:.5f} mm / '
                        f'{rot_err:.5f}°。指心沿用旧 EEF 方向，未经实测标定。')
    try:
        layout.check_positions(q17)
    except ValueError as exc:
        failures.append(str(exc))
    if failures:
        raise ValueError(' '.join(failures))
    return xyz_err,rot_err


def render(ep):
    q17,tcp=load(ep)
    layout=JointLayout(model)
    xyz_err,rot_err=verify_fk(model,layout,q17,tcp)
    print(f'ep{ep:03} {len(q17)} knots, peak FK errors {xyz_err:.5f} mm {rot_err:.5f} deg',flush=True)
    data=model.createData()
    q=layout.open_q()
    path=CLIPS/f'robot_{ep:03}.mp4'
    if path.exists():
        raise FileExistsError(f'拒绝覆盖已有预览 {path}')
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pixel_format','rgb24','-s',f'{S}x{S}','-r','30',
         '-i','-','-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','15','-pix_fmt','yuv420p',
         '-movflags','+faststart',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for j,row in enumerate(q17):
            q[layout.moving]=row
            pin.framesForwardKinematics(model,data,q)
            zbuf=background_z.copy()
            img=background.copy()
            paint(img,zbuf,dynamic,data)
            if any(np.max(edge)>-1e6 for edge in (zbuf[0],zbuf[-1],zbuf[:,0],zbuf[:,-1])):
                raise ValueError(f'Camera clips {ep} at {j}')
            frame=cv2.resize(img,(S,S),interpolation=cv2.INTER_AREA)
            enc.stdin.write(frame.tobytes())
    if enc.returncode:raise RuntimeError('ffmpeg encoding failed')
    actual=subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries',
                                    'stream=nb_read_frames','-of','csv=p=0',str(path)])
    if int(actual.splitlines()[-1])!=len(q17):raise ValueError(f'Frame count mismatch ep{ep:03}')
    print(f'COMPLETE {ep:03} {len(q17)} frames',flush=True)


def main():
    global model,draw,dynamic,background,background_z,shape
    parser=argparse.ArgumentParser()
    parser.add_argument('ep',nargs='*',type=int,default=EPISODES)
    parser.add_argument('--jobs',type=int,default=4)
    args=parser.parse_args()
    CLIPS.mkdir(exist_ok=True,parents=True)
    cv2.setNumThreads(1)
    model=pin.buildModelFromUrdf(str(URDF))
    data=model.createData()
    layout=JointLayout(model)
    pin.framesForwardKinematics(model,data,layout.open_q())
    draw=renderer()
    shape=list(meshes(model))
    stationary={0, *(model.getJointId(name) for name in model.names[1:]
                     if model.joints[model.getJointId(name)].idx_q in layout.wheels)}
    static=[a for a in shape if model.frames[a[0]].parentJoint in stationary]
    dynamic=[a for a in shape if model.frames[a[0]].parentJoint not in stationary]
    background=np.full((S*AA,S*AA,3),(247,250,252),dtype='uint8')
    background_z=np.full(background.shape[:2],-1e7,dtype='f')
    paint(background,background_z,static,data)
    with mp.get_context('fork').Pool(args.jobs) as pool:
        pool.map(render,args.ep,chunksize=1)


if __name__=='__main__':
    main()
