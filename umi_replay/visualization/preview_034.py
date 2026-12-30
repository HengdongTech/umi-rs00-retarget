"""Gento Skye v2.0 + RS00 离线预览。--current 使用重算轨迹，默认对照历史姿态。"""
import argparse
import ctypes as ct
import hashlib
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from umi_replay.validation.check_model import JointLayout, PACKAGES, URDF, pin
from umi_replay.kinematics.fixed_base import check_base
from umi_replay.kinematics import robot_description
from umi_replay.planning import snapshot_034 as snapshot
from umi_replay import ROOT

OUT = ROOT/'prepared'/'whole_body'
# CPU orthographic triangle renderer. The transient library has no robot interface.
RASTER = r"""
#include <algorithm>
#include <cmath>
using namespace std;
struct P { float x,y,z; };
extern "C" void render(unsigned char* img,float* depth,int w,int h,float* tri,int n,float* m,float* c){
  auto proj=[&](float* v) {
    return P{m[0]*v[0]+m[1]*v[1]+m[2]*v[2]+m[3],
             m[4]*v[0]+m[5]*v[1]+m[6]*v[2]+m[7],
             m[8]*v[0]+m[9]*v[1]+m[10]*v[2]+m[11]}; };
  for(int i=0;i<n;i++,tri+=9){
    P a=proj(tri),b=proj(tri+3),d=proj(tri+6);
    int x0=max(0,(int)ceilf(min({a.x,b.x,d.x}))), x1=min(w-1,(int)floorf(max({a.x,b.x,d.x})));
    int y0=max(0,(int)ceilf(min({a.y,b.y,d.y}))), y1=min(h-1,(int)floorf(max({a.y,b.y,d.y})));
    if(x0>x1 || y0>y1)continue;
    float x=b.x-a.x,y=b.y-a.y,z=b.z-a.z, X=d.x-a.x,Y=d.y-a.y,Z=d.z-a.z;
    float u=y*Z-z*Y, v=z*X-x*Z, l=x*Y-y*X;
    if(fabsf(l)<1.e-6f)continue;
    float s=copysignf(1.f,l)/sqrtf(u*u+v*v+l*l);
    float light=.59f+.46f*max(0.f,s*(-.35f*u-.68f*v+.64f*l))+.11f*fabsf(v*s);
    float inv=1.f/l;
    unsigned char col[3];
    for(int k=0;k<3;k++)col[k]=min(255.f,c[k]*light);
    for(int j=y0;j<=y1;j++)for(int k=x0;k<=x1;k++){
      float p=((k-a.x)*Y-(j-a.y)*X)*inv,r=((j-a.y)*x-(k-a.x)*y)*inv;
      if(p<0.f || r<0.f || p+r>1.f)continue;
      float tz=a.z+p*z+r*Z; int id=j*w+k;
      if(tz<=depth[id])continue;
      depth[id]=tz; for(int k=0;k<3;k++)img[id*3+k]=col[k];
    }
  }
}
"""
def renderer():
    with tempfile.TemporaryDirectory() as d:
        so = d+'/draw.so'
        subprocess.run(['g++','-O3','-ffast-math','-shared','-fPIC','-x','c++','-','-o',so],input=RASTER.encode(),check=True)
        fn=ct.CDLL(so).render
        fn.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        fn.restype=None
        return fn

TEAL=(0,139,142)
RUST=(224,91,42)
INK=(17,41,62)
MUTE=(75,100,120)
RULE=(211,222,229)
COLORS=(TEAL,RUST)

def history_notice(left_j1_deg):
    """Report only the SDK J1 comparison, without endorsing a historical path."""
    lower, upper = robot_description.sdk_left_limits()
    angles = np.asarray(left_j1_deg, dtype=float)
    if not angles.size or not np.isfinite(angles).all():
        raise ValueError('Joint1_L 历史角度缺失或无效')
    exceeded = np.any((angles < lower) | (angles > upper))
    return (f'Joint1_L 限位 {lower:g}° 至 {upper:g}°'
            + ('，历史轨迹超限' if exceeded else '  ·  arm_tcp 与 TCP_Link 重合'))


def meshes(model):
    for link in ET.parse(URDF).findall('link'):
        name=link.get('name')
        for mesh in link.findall('collision'):
            src=mesh.find('geometry/mesh')
            rel=src.get('filename').removeprefix('package://')
            filename=next((Path(d)/rel for d in PACKAGES if (Path(d)/rel).is_file()),None)
            if filename is None:
                raise FileNotFoundError(f'无法解析网格路径 {rel}')
            stl=np.fromfile(filename,dtype=[('normal','<f4',3),('points','<f4',(3,3)),('tag','<u2')],offset=84)
            if not len(stl) or 84+stl.nbytes != filename.stat().st_size or not model.existFrame(name):
                raise ValueError(f'无法读取 {name} 的二进制 STL 网格 {filename}')
            tri=stl['points']*np.fromstring(src.get('scale','1 1 1'),sep=' ')
            origin=mesh.find('origin')
            rot=pin.rpy.rpyToMatrix(np.fromstring(origin.get('rpy'),sep=' '))
            tri=tri@rot.T+np.fromstring(origin.get('xyz'),sep=' ')
            tri=np.ascontiguousarray(tri,dtype='f')
            color=(159,181,199)
            if name.endswith('_L'):color=(20,175,175)
            if name.endswith('_R'):color=(244,117,60)
            if ('_taccap_' in name or name.startswith('TCP_Link_') or
                    name in ('ZQL_Link', 'ZHL_Link', 'YQL_Link', 'YHL_Link', 'head_Link_2')):
                color=(59,79,96)
            yield model.getFrameId(name),tri,np.array(color,dtype='f')

@lru_cache(None)
def font(size,strong=False):
    weight='Bold' if strong else 'Regular'
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc',size,index=2)

def current_track(episode):
    from umi_replay.kinematics.whole_body import OUT as current_dir, load_episode
    from umi_replay.validation.verify_whole_body_mesh import load_plan
    path = current_dir / f'ep_{episode:03}.npz'
    q, targets = load_plan(path, transition=False)
    times, recorded, openings = load_episode(episode)
    with np.load(path, allow_pickle=False) as plan:
        if (not bool(plan['offline_only']) or str(plan['urdf_sha256']) != robot_description.model_hash()
                or tuple(plan['tcp_frames']) != robot_description.FINGER_FRAMES):
            raise ValueError('轨迹与当前夹爪模型不匹配')
        np.testing.assert_array_equal(times, plan['source_s'])
        np.testing.assert_array_equal(openings, plan['recorded_opening_lr'])
    np.testing.assert_array_equal(targets, recorded)
    return times, q, targets


def main(episode=34, still=False, output_dir=None, current=False, from_snapshot=False):
    if from_snapshot and (episode != 34 or current):
        raise ValueError('快照过渡仅适用于第 034 集的指定时序。')
    cv2.setNumThreads(2)
    fps=30 if current else 16
    default_dir = OUT.parent/'skye_rs00' if current else OUT.parent/'skye_rs00'/'geometry'
    if from_snapshot:
        default_dir = snapshot.OUT
    directory = Path(output_dir) if output_dir is not None else default_dir
    directory.mkdir(exist_ok=True, parents=True)
    name = f'preview_{episode:03}' if current else f'geometry_{episode:03}'
    photo = directory/f'{name}.png'
    video = directory/f'{name}.mp4'
    if photo.exists() or (not still and video.exists()):
        raise FileExistsError('几何预览已存在。请用 --output-dir 指定其他输出目录。')
    model=pin.buildModelFromUrdf(str(URDF))
    data=model.createData()
    layout=JointLayout(model)
    if current:
        from umi_replay.validation.verify_whole_body_mesh import verify_tcp
        times, q17, targets = current_track(episode)
        layout.check_positions(q17)
        values=q17*np.r_[1000.,np.full(16,180./np.pi)]
        stamps=knots=times
        notice='千觉 RS00  ·  固定 EEF  ·  未包含起点过渡'
    else:
        path = snapshot.PATH if from_snapshot else OUT/f'timed_{episode:03}.npz'
        with np.load(path, allow_pickle=False) as plan:
            check_base(plan)
            times=plan['time_s']
            commands=plan['command_mm_deg']
            if episode == 34:
                robot_description.verify_v2_034_meshes()
                if from_snapshot:
                    commands.setflags(write=False)
                    snapshot.assert_path(commands)
                    np.testing.assert_array_equal(plan['head_deg'], snapshot.HEAD_DEG)
                elif (commands.shape != (17528, 17) or hashlib.sha256(commands.tobytes()).hexdigest()
                        != '357a36f3d0f1aef3044bfca3a7f3a8c5aed0e67f3b7ea7f6e55fe14eedc2bd98'):
                    raise ValueError('第 034 集预览与已检查的 17 轴计划不同')
                np.testing.assert_allclose(times, np.arange(len(commands))*.01, rtol=0, atol=1e-8)
                commands = commands.astype(np.float32).astype(float)
            if (commands.shape != (len(times),17) or not np.isfinite(commands).all() or
                    len(times)<2 or not np.isfinite(times).all() or not np.all(np.diff(times)>0)):
                raise ValueError('历史计划必须包含 17 轴的有限姿态和递增时间戳')
            notice=history_notice(commands[:,3])
            if from_snapshot:
                notice='12 月 29 日 20:22 实测起点   ·   过渡 48.68 秒'
            ids=np.rint(np.linspace(0,len(times)-1,round(times[-1]*fps/7)+1)).astype(int)
            stamps=times[ids]
            values=commands[ids]
            knots=times[plan['knot_indices']]
    q=layout.open_q()
    if from_snapshot:
        q[layout.head] = np.deg2rad(snapshot.HEAD_DEG)
    shape=list(meshes(model))
    draw=renderer()
    arms=[[model.getFrameId(f'Link{n}_{s}') for n in (1,4,7)]+[tip]
          for s,tip in zip('LR',layout.tips,strict=True)]
    xyz=[]
    poses=[]
    for i,row in enumerate(values):
        q[layout.moving]=q17[i] if current else row/np.r_[1000.,np.full(16,180./np.pi)]
        pin.framesForwardKinematics(model,data,q)
        if current:
            for tip, target in zip(layout.tips, targets[i], strict=True):
                verify_tcp(data.oMf[tip], target, f'knot {i}')
        xyz.append([[data.oMf[i].translation.copy() for i in arm] for arm in arms])
        poses.append([data.oMf[i].homogeneous[:3].copy() for i,_,_ in shape])
    xyz=np.array(xyz)
    top=np.rint([1000,429]-xyz[..., [1,0]]*302).astype(np.int32)
    W,H=1280,800
    A=2
    cam=np.array([.86,-.5,.2]); cam/=np.linalg.norm(cam)
    right=np.cross([0,0,1],cam); right/=np.linalg.norm(right)
    view=np.array([right,np.cross(right,cam),cam])*254
    shift=np.array([349,655,0])-view@[.23,0,0]
    def project(x):
        return np.rint((x@view.T+shift)[..., :2]).astype(np.int32)
    base=Image.new('RGB',(W,H),(247,250,252))
    def text(p,x,y,txt,size=19,c=INK,b=False,align='lm'):
        p.text((x,y),txt,font=font(size,b),fill=c,anchor=align)
    p=ImageDraw.Draw(base)
    text(p,34,40,f'Gento Skye   /   {episode:03}',31,b=True)
    text(p,370,41,'全身逆解   /   离线预览' if current else '全身计划   /   含过渡',24,RUST,True)
    rate='录制原速' if current else '7 倍速'
    text(p,1245,41,f'离线模型     ·     {rate}     ·     夹爪固定全开',20,MUTE,True,'rm')
    p.line((35,83,1245,83),RULE,2)
    p.line((704,106,704,678),RULE,2)
    text(p,36,118,'全身视角',20,b=True)
    text(p,739,118,'RS00 轨迹  /  finger_tcp 俯视',20,b=True)
    text(p,1248,118,'前方 ↑     每格 10 cm',17,MUTE,False,'rm')
    for x,col,title in [(482,TEAL,'左臂'),(590,RUST,'右臂')]:
        p.ellipse((x,112,x+12,124),col)
        text(p,x+21,118,title,18,col,True)
    for i in range(-7,8):
        x=1000+i*30.2
        p.line((x,151,x,488),(228,236,241))
    for i in range(-2,9):
        y=429-i*30.2
        p.line((748,y,1248,y),(228,236,241))
    p.line((739,514,1248,514),RULE,2)
    for i,lbl in enumerate(['升降位置','腰部俯仰','腰部转动']):
        text(p,744+176*i,554,lbl,18,MUTE)
    text(p,741,639,notice,18,RUST,True)
    text(p,741,669,'仅供观察模型运动，未通过真机执行验证' if current else
         '千觉 RS00 固定 EEF 相对腕端偏移 X −34.85 mm，Z +221.26 mm',16,MUTE)
    p.line((35,689,1245,689),RULE,2)
    base=np.array(base)
    for v in np.arange(-.6,.61,.2):
        for a,b in (([v,-.6,0],[v,.6,0]),([-.6,v,0],[.6,v,0])):
            cv2.line(base,project(np.array(a)),project(np.array(b)),(222,230,237),1,cv2.LINE_AA)
    for j,c in enumerate(COLORS):
        cv2.polylines(base,[top[:,j,-1].copy()],False,tuple(int(177+.28*k) for k in c),2,cv2.LINE_AA)
    def frame(idx):
        img=base.copy()
        large=cv2.resize(img[134:686,:704],(704*A,552*A))
        zbuf=np.full(large.shape[:2],-1e7,dtype='f')
        for (_,tri,col),mat in zip(shape,poses[idx]):
            tr=view@mat
            tr[:,3]+=shift-[0,134,0]
            tr=np.ascontiguousarray(tr*A,dtype='f')
            draw(large.ctypes.data,zbuf.ctypes.data,large.shape[1],large.shape[0],tri.ctypes.data,len(tri),tr.ctypes.data,col.ctypes.data)
        img[134:686,:704]=cv2.resize(large,(704,552),interpolation=cv2.INTER_AREA)
        for j,c in enumerate(COLORS):
            line=top[idx,j].copy()
            cv2.polylines(img,[line],False,c,6,cv2.LINE_AA)
            for point in line:
                cv2.circle(img,point,7,c,-1,cv2.LINE_AA)
                cv2.circle(img,point,3,(255,255,255),-1,cv2.LINE_AA)
            cv2.polylines(img,[top[:idx+1,j,-1].copy()],False,c,2,cv2.LINE_AA)
            for pt in (line[-1],project(xyz[idx,j,-1])):
                cv2.circle(img,pt,8,(255,255,255),-1,cv2.LINE_AA)
                cv2.circle(img,pt,6,c,-1,cv2.LINE_AA)
        img=Image.fromarray(img)
        p=ImageDraw.Draw(img)
        t=stamps[idx]
        for i,x in enumerate(values[idx,:3]):
            text(p,743+i*176,598,f'{x:.1f} mm' if i==0 else f'{x:+.1f}°',28,INK,True)
        phase='过渡至起点' if t<knots[0]-1 else '起点停稳' if t<knots[0] else f'第 {episode:03} 集' if t<knots[-1] else '终点保持'
        text(p,36,724,'原始轨迹' if current else phase,21,INK,True)
        text(p,205,724,'目标   %03d / %03d'%(np.searchsorted(knots,t,side='right'), len(knots)),19,MUTE)
        label='录制时间' if current else '计划时间'
        text(p,1244,724,f'{label}    {t:6.2f}  /  {times[-1]:.2f} s',19,INK,True,'rm')
        p.rounded_rectangle((36,756,1243,765),4,RULE)
        x=36+1207*t/times[-1]
        p.rectangle((36,756,x,765),INK)
        marker=36+1207*knots[0]/times[-1]
        p.line((marker,752,marker,769),RUST,3)
        p.ellipse((x-7,753,x+7,767),INK)
        return img
    mid = np.searchsorted(stamps, (knots[0]+knots[-1])/2)
    with photo.open('xb') as output:
        frame(mid).save(output, format='PNG')
    print(f'{notice}。仅供几何对照。已保存 {photo}')
    if still:return
    cmd=['ffmpeg','-v','error','-n','-f','rawvideo','-pixel_format','rgb24','-s',f'{W}x{H}','-r',str(fps),
         '-i','-','-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p',
         '-movflags','+faststart',str(video)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for idx in range(len(stamps)):
            enc.stdin.write(frame(idx).tobytes())
    if enc.returncode:raise RuntimeError('Video encoding failed')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=int, nargs='?', default=34, choices=(34,68,102,170,204,238,272))
    parser.add_argument('--still',action='store_true')
    parser.add_argument('--current',action='store_true',help='按原始 30 Hz 时间戳显示当前模型逆解')
    parser.add_argument('--from-snapshot',action='store_true',help='从 12 月 29 日实测姿态开始的 034 计划')
    parser.add_argument('--output-dir', type=Path)
    main(**vars(parser.parse_args()))
