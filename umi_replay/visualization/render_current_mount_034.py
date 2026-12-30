"""Offline RS00 mounting comparison from a snapshot or the corrected final command."""
import argparse
import hashlib
import json

import cv2
import numpy as np
import pinocchio as pin
from PIL import Image, ImageDraw

from umi_replay.validation.check_model import JointLayout
from umi_replay.visualization.preview_034 import renderer, font
from umi_replay.visualization.render_mount_comparison import INK, GRAY, CAM, FACE, RULE, W, H, meshes, view, scene
from umi_replay.kinematics.robot_description import URDF, V2_034_MODEL_SHA256, require_v2_034_model
from umi_replay import ROOT

SOURCE = ROOT / 'runs/rs00/stationary_034_1798552569192388945.json'
OUTPUT = ROOT / 'prepared/skye_rs00/corrected_034/mount_now.png'


def frames(from_end=False):
    require_v2_034_model()
    if from_end:
        from umi_replay.visualization.preview_mount_034 import load_timed_commands
        from umi_replay.planning.snapshot_034 import HEAD_DEG
        commands,_ = load_timed_commands(from_end=True)
        v = commands[0].astype('<f4').astype(float)
        head = HEAD_DEG
    else:
        raw = SOURCE.read_bytes()
        if hashlib.sha256(raw).hexdigest() != '0885ca1892d6b8edf0a0ebf31efeaeba309cf392710e643b2ce558561f63e1bc':
            raise ValueError('Unexpected snapshot')
        r = json.loads(raw)
        if r['model_sha256'] != V2_034_MODEL_SHA256:
            raise ValueError('Wrong robot model')
        v = np.array(r['measured'])
        head = r['head_deg']
    m = pin.buildModelFromUrdf(str(URDF))
    layout = JointLayout(m)
    q = layout.open_q()
    q[layout.moving] = np.r_[v[0]/1000., np.deg2rad(v[1:])]
    q[layout.head] = np.deg2rad(head)
    layout.check_positions(q[layout.moving][None])
    d = m.createData()
    pin.framesForwardKinematics(m, d, q)
    return {f.name:p.copy() for f,p in zip(m.frames,d.oMf)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from-end',action='store_true',help='以换轴修正版末帧为过渡起点')
    args = ap.parse_args()
    cv2.setNumThreads(1)
    fr, raster = frames(args.from_end), renderer()
    if args.from_end:
        from umi_replay.planning.repeat_034 import OUT
        output = OUT / 'mount_now.png'
        subtitle = '第 034 集   ·   换轴修正版末帧起步'
        pose = '修正版末帧姿态'
    else:
        output = OUTPUT
        subtitle = '第 034 集   ·   实测姿态   /   2026-12-29  21:56:09'
        pose = '实测姿态'
    canvas = Image.new('RGB', (2256, 1450), 'white')
    pen = ImageDraw.Draw(canvas)

    def label(x, y, text, size, color=INK, bold=False, anchor='lm'):
        pen.text((x,y), text, fill=color, font=font(size,bold), anchor=anchor)

    def dot(x,y,color):
        pen.ellipse((x-15,y-15,x+15,y+15), fill='white')
        pen.ellipse((x-10,y-10,x+10,y+10), fill=color)

    label(50,60,'RS00   /   双腕安装朝向',48,INK,True)
    label(2202,60,subtitle,30,GRAY,False,'rm')
    label(50,132,'从底盘正前方水平看向机器人。以机器人自身区分左右腕，按图中紫点相对蓝色虚线的位置核对镜头。',32,INK)
    pen.line((50,185,2206,185),RULE,3)
    for j,title in enumerate(('180°   当前模型','0°   对照模型')):
        label(665+1030*j,236,title,36,INK,True,'mm')
    pen.line((1181,200,1181,1290),RULE,2)
    pen.line((50,771,2206,771),RULE,2)
    for i,(side,ltr,title,col) in enumerate([('left','L','左腕',(0,131,130)),('right','R','右腕',(206,79,29))]):
        groups,lenses,axis = meshes(fr,side,ltr)
        proj = view(groups,(1.,0.,0.))
        y = 270+513*i
        label(52,y+H//2,title,36,col,True)
        for j,group in enumerate(groups):
            x = 166+1030*j
            canvas.paste(scene(raster,group,proj),(x,y))
            def uv(pos):
                return np.rint(proj[:2]@np.r_[pos,1.]+[x,y]).astype(int).tolist()
            a,b = np.array(uv(-axis*.110)), np.array(uv(axis*.220))
            length = np.linalg.norm(b-a)
            motion = (b-a)/length
            for k in np.arange(0,length,20):
                coords = [*(a+k*motion),*(a+(k+11)*motion)]
                pen.line(coords,'white',5)
                pen.line(coords,FACE,3)
            origin = uv(np.zeros(3))
            lens = uv(lenses[j])
            ref = uv(axis*np.dot(axis,lenses[j]))
            delta = np.subtract(lens,ref)
            direction = ('右' if delta[0]>0 else '左') + ('下' if delta[1]>0 else '上')
            pen.line([*ref,*lens],'white',7)
            pen.line([*ref,*lens],CAM,4)
            dot(*origin,FACE)
            dot(*lens,CAM)
            label(x+W//2,y+H+16,'镜头偏向画面'+direction+'方',30,CAM,True,'mm')
            print(side,j,direction,'lens-axis offset (screen mm)', np.round((lenses[j]-axis*np.dot(axis,lenses[j]))[1:]*[1000,-1000],2))
    pen.line((50,1295,2206,1295),RULE,3)
    dot(65,1346,CAM)
    label(93,1345,'相机镜头',28,INK,True)
    dot(307,1346,FACE)
    label(335,1345,'法兰中心',28,INK,True)
    for x in range(542,615,20):
        pen.line((x,1346,x+11,1346),FACE,3)
    label(640,1345,'腕轴方向',28,INK,True)
    label(2206,1346,'紫线从腕轴同一纵向位置指向镜头。标记在被遮挡时也会显示。',27,GRAY,False,'rm')
    label(52,1406,f'按两侧夹爪固定全开绘制。若机械臂已离开{pose}，本图的方向提示不再适用。',27,GRAY)
    label(2206,1406,'离线几何对照',27,GRAY,True,'rm')
    output.parent.mkdir(exist_ok=True,parents=True)
    canvas.save(output)
    print(output)


if __name__ == '__main__':
    main()
