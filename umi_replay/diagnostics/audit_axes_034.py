"""Compare 034's archived target frames to the mirrored-v1 convention. No IK or SDK."""
import argparse
import json
import hashlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw
from umi_replay.validation.check_model import JointLayout, pin
from umi_replay.kinematics.robot_description import URDF, require_v2_034_model
from umi_replay.visualization import render_mount_comparison as draw
from umi_replay.visualization.preview_mount_034 import visuals, label, TEAL, ORANGE, INK, GREY, RULE, LENS_COLOR
from umi_replay.visualization.compare_fisheye_034 import ROOT, OUT

def unit(a):
    return a / np.linalg.norm(a,axis=-1,keepdims=True)

def audit(path):
    import pyarrow.parquet as pq
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='dbf413f6a2fd628f5880612606fc464dd6422ce2d5e08d957d334b9dd75c8ab8'
    meta=pq.read_table(ROOT/'source-meta/episodes.parquet').slice(34,1).to_pylist()[0]
    start,end=meta['dataset_from_index'],meta['dataset_to_index']
    table=pq.read_table(path).slice(start,end-start)
    np.testing.assert_array_equal(table['episode_index'].to_numpy(),np.full(281,34))
    np.testing.assert_array_equal(table['frame_index'].to_numpy(),np.arange(281))
    assert json.loads((ROOT/'source-meta/info.json').read_text())['tcp_frame_convention']=='mirrored-v1'
    current=np.array(json.loads((ROOT/'manifest.json').read_text())['tool_rotation_umi_to_rs00'])
    unitX,unitY,unitZ=np.eye(3)
    # RS00 +Z forward, +Y toward left finger, -X toward lens side.
    # UMI logs +X forward; left Y and Z are reversed in mirrored-v1.
    by_side=np.array([np.column_stack((unitZ,-unitY,unitX)),np.column_stack((-unitZ,unitY,unitX))])
    with np.load(ROOT/'ep_034.npz') as export:
        for src,key in [('observation.state','state'),('action','action')]:
            block=np.asarray(table[src].to_pylist())
            if key=='state':
                np.testing.assert_array_equal(block[:,20:],export['umi_head_pose9'])
            arm=block[:,:20].reshape(-1,2,10)
            X=unit(arm[...,3:6])
            Z=unit(np.cross(X,arm[...,6:9]))
            Y=np.cross(Z,X)
            U=np.stack([X,Y,Z],axis=-1)
            old=export['base_T_tcp_'+key+'_m']
            np.testing.assert_allclose(arm[...,:3]+export['base_T_retarget_m'][:3,3],old[...,:3,3],atol=1e-9,rtol=0)
            R=old[...,:3,:3]
            np.testing.assert_allclose(U@current,R,atol=1.e-9,rtol=0)
            new=U@by_side
            turns=np.array([pin.rpy.rpyToMatrix(0,0,a) for a in (np.pi/2,-np.pi/2)])
            np.testing.assert_allclose(R@turns,new,rtol=0,atol=1e-9)
            np.testing.assert_allclose(new[...,2],R[...,2],rtol=0,atol=1e-9)
            print(key,len(block),'matrices OK; right-multiply +90/-90 around each tool Z')
            if key=='state':
                pair=np.array([R[0],new[0]])
    return pair

def render(rotations):
    require_v2_034_model()
    cv2.setNumThreads(1)
    model=pin.buildModelFromUrdf(str(URDF))
    layout=JointLayout(model)
    d=model.createData()
    pin.framesForwardKinematics(model,d,layout.open_q())
    parts=[p for p in visuals(model) if '_taccap_' in p[0]]
    raster=draw.renderer()
    draw.W,draw.H,draw.S=686,384,2
    fig=Image.new('RGB',(1680,1144),'white')
    pen=ImageDraw.Draw(fig)
    label(pen,52,54,'034    /    首帧夹爪朝向',36,INK,True)
    label(pen,1628,53,'原片 0.00 s    ·    计划 49.68 s    ·    从机器人正前方观察',24,GREY,False,'rm')
    pen.line((50,102,1630,102),RULE,2)
    label(pen,550,149,'当前导出的姿态',28,INK,True,'mm')
    label(pen,1276,149,'按左右手分别换轴的候选姿态',28,TEAL,True,'mm')
    pen.line((910,128,910,1038),RULE,2)
    pen.line((48,609,1630,609),RULE,2)
    for i,(s,title,col) in enumerate([('left','左手',TEAL),('right','右手',ORANGE)]):
        y=182+432*i
        label(pen,54,y+157,title,31,col,True)
        label(pen,54,y+210,'开合轴',22,GREY)
        label(pen,54,y+245,'距水平面',22,GREY)
        tip=d.oMf[layout.tips[i]]
        groups=[[],[]]
        for name,idx,pts,rgb in parts:
            if not name.startswith(s+'_'):continue
            rel=tip.inverse()*d.oMf[idx]
            local=pts@rel.rotation.T+rel.translation
            for j in range(2):
                groups[j].append((np.ascontiguousarray(local@rotations[j,i].T,dtype='f'),rgb))
        lens=(tip.inverse()*d.oMf[model.getFrameId(s+'_taccap_camera_optical_link')]).translation
        proj=draw.view(groups,(1.,0.,0.))
        for j,x in enumerate((205,933)):
            fig.paste(draw.scene(raster,groups[j],proj),(x,y))
            u,v=proj[:2,:3]@(rotations[j,i]@lens)+proj[:2,3]+[x,y]
            pen.ellipse((u-10,v-10,u+10,v+10),fill=LENS_COLOR,outline='white',width=3)
            theta=np.degrees(np.arcsin(abs(rotations[j,i,2,1])))
            label(pen,x+343,y+394,f'{theta:.1f}°',27,col,True,'mm')
    pen.line((50,1049,1630,1049),RULE,2)
    label(pen,52,1093,'紫点标出镜头投影。两列保持指尖参考点和指向不变，仅比较绕工具轴的旋转。',22,GREY)
    label(pen,1629,1093,'离线示意，未求解关节轨迹',22,ORANGE,True,'rm')
    OUT.mkdir(parents=True,exist_ok=True)
    fig.save(OUT/'axis_034.png')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('parquet',type=Path,help='Pinned source dataset data/chunk-000/file-000.parquet')
    render(audit(p.parse_args().parquet))
