"""Offline RS00 visual comparison. Pinocchio FK on the first 034 command only."""
import hashlib
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pinocchio as pin
from PIL import Image, ImageDraw
from umi_replay.validation.check_model import MOVING, HEAD, FINGERS
from umi_replay.visualization.preview_034 import renderer, font
from umi_replay.kinematics.robot_description import URDF, PACKAGE_ROOT, V2_034_MODEL_SHA256
from umi_replay.planning import snapshot_034 as plan

OUT = plan.OUT/'mount_review'/'mount_comparison.png'
INK=(21,43,64)
GRAY=(74,94,113)
RULE=(208,218,225)
CAM=(158,40,111)
FACE=(51,94,195)
W,H=1000,444
S=3


def frames():
    if hashlib.sha256(URDF.read_bytes()).hexdigest()!=V2_034_MODEL_SHA256:
        raise ValueError('Unexpected model')
    with np.load(plan.PATH,allow_pickle=False) as z:
        cmd=z['command_mm_deg']
        cmd.setflags(write=False)
        plan.assert_path(cmd)
        np.testing.assert_array_equal(z['head_deg'],plan.HEAD_DEG)
    model=pin.buildModelFromUrdf(str(URDF))
    q=pin.neutral(model)
    data=model.createData()
    v=cmd[0].astype('f').astype(float)
    vals=np.r_[v[0]/1000.,np.deg2rad(v[1:]),np.deg2rad(plan.HEAD_DEG),np.deg2rad([-28.92,28.92]*2)]
    for n,x in zip(MOVING+HEAD+FINGERS, vals, strict=True):
        j=model.joints[model.getJointId(n)].idx_q
        q[j]=x
    pin.framesForwardKinematics(model,data,q)
    return {f.name:p.copy() for f,p in zip(model.frames,data.oMf)}


def meshes(fr,side,letter):
    xml=ET.parse(URDF)
    mat={m.get('name'):np.fromstring(m.find('color').get('rgba'),sep=' ')[:3] for m in xml.findall('material')}
    anchor=fr['arm_tcp_'+letter]
    prefix=side+'_taccap_'
    mount=fr[prefix+'mount_link']
    np.testing.assert_allclose((anchor.inverse()*mount).homogeneous,np.diag([-1,-1,1,1]),atol=1.e-10)
    rx=anchor.rotation@np.diag([-1.,-1.,1.])@anchor.rotation.T
    flip=[np.eye(3),rx]
    lens=fr[prefix+'camera_optical_link'].translation-anchor.translation
    np.testing.assert_allclose((anchor.rotation.T@lens)[0],.02465,atol=1e-6)
    parts=[[],[]]
    for link in xml.findall('link'):
        name=link.get('name')
        tool=name.startswith(prefix)
        if not tool and name not in ['Link6_'+letter,'Link7_'+letter,'TCP_Link_'+letter]:
            continue
        for v in link.findall('visual'):
            src=v.find('geometry/mesh')
            path=PACKAGE_ROOT/src.get('filename').removeprefix('package://')
            stl=np.fromfile(path,dtype=[('normal','<f4',3),('points','<f4',(3,3)),('tag','<u2')],offset=84)
            xyz=stl['points']*np.fromstring(src.get('scale','1 1 1'),sep=' ')
            o=v.find('origin')
            local=pin.SE3(pin.rpy.rpyToMatrix(np.fromstring(o.get('rpy'),sep=' ')),np.fromstring(o.get('xyz'),sep=' '))
            pose=fr[name]*local
            pts=xyz@pose.rotation.T+pose.translation-anchor.translation
            if tool:
                rgb=mat[v.find('material').get('name')]
                rgb=255*np.where(rgb < .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)
            else:
                rgb=(19,169,166) if letter=='L' else (237,111,62)
            for i,f in enumerate(flip):
                pts2=pts@f.T if tool else pts
                parts[i].append((np.ascontiguousarray(pts2,dtype='f'),np.array(rgb,dtype='f')))
    return parts,[x@lens for x in flip],anchor.rotation[:,2]


def view(parts,eye):
    d=np.array(eye,dtype=float)
    d/=np.linalg.norm(d)
    x=np.cross([0,0,1],d)
    x/=np.linalg.norm(x)
    rotation=np.array([x,np.cross(x,d),d])
    lo,hi=np.full(2,np.inf),np.full(2,-np.inf)
    for group in parts:
        for xyz,_ in group:
            uv=xyz.reshape(-1,3)@rotation[:2].T
            lo=np.minimum(lo,uv.min(0))
            hi=np.maximum(hi,uv.max(0))
    scale=np.min((np.array([W,H])-np.array([74,76]))/(hi-lo))
    shift=np.r_[(np.array([W,H])-scale*(lo+hi))/2,0.]
    return np.ascontiguousarray(np.column_stack([rotation*scale,shift]),dtype='f')


def scene(raster,group,projection):
    mat=np.ascontiguousarray(projection*S,dtype='f')
    img=np.full((H*S,W*S,3),255,np.uint8)
    z=np.full(img.shape[:2],-1.e7,dtype='f')
    for xyz,rgb in group:
        raster(img.ctypes.data,z.ctypes.data,W*S,H*S,xyz.ctypes.data,len(xyz),mat.ctypes.data,rgb.ctypes.data)
    occ=np.zeros_like(z)
    for r in [S,4*S]:
        for ax in (0,1):
            for sign in (-1,1):
                t=(np.roll(z,sign*r,axis=ax)-z)/r
                occ+=np.clip(t-.6,0,1)*np.clip((13-t)/10,0,1)
    occ[z<-1e6]=0.
    img=(img*(1.-.05*occ[:,:,None])).astype('uint8')
    return Image.fromarray(cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA))


def main():
    cv2.setNumThreads(1)
    fr=frames()
    draw=renderer()
    canvas=Image.new('RGB',(2256,1400),'white')
    pen=ImageDraw.Draw(canvas)
    def label(x,y,text,size,color=INK,bold=False,anchor='lm'):
        pen.text((x,y),text,fill=color,font=font(size,bold),anchor=anchor)
    def dot(x,y,color):
        pen.ellipse((x-13,y-13,x+13,y+13),fill='white')
        pen.ellipse((x-9,y-9,x+9,y+9),fill=color)
    label(50,65,'RS00   /   双腕安装朝向',50,INK,True)
    label(2202,66,'GENTO SKYE   v2.0     /     第 034 集     /     过渡起点',27,GRAY,False,'rm')
    pen.line((50,125,2206,125),RULE,3)
    for j,(title,desc) in enumerate([('180°   当前模型','镜头在腕轴上侧'),('0°   假设安装','镜头在腕轴下侧')]):
        x=166+1030*j
        label(x+30,190,title,37,INK,True)
        label(x+955,190,desc,30,CAM,True,'rm')
    pen.line((1181,145,1181,1212),RULE,2)
    pen.line((50,727,2206,727),RULE,2)
    for i,(side,ltr,title,col) in enumerate([('left','L','左腕',(0,131,130)),('right','R','右腕',(206,79,29))]):
        groups,lenses,axis=meshes(fr,side,ltr)
        proj=view(groups,(.68,1 if i==0 else -1,.11))
        y=244+493*i
        label(52,y+H//2-34,title,36,col,True)
        label(52,y+H//2+26,'左前方' if i==0 else '右前方',25,GRAY)
        for j,group in enumerate(groups):
            x=166+1030*j
            frame=scene(draw,group,proj)
            canvas.paste(frame,(x,y))
            def uv(pos):
                return np.rint(proj[:2]@np.r_[pos,1.]+[x,y]).astype(int).tolist()
            left=np.array(uv(-axis*.115))
            right=np.array(uv(axis*.235))
            length=np.linalg.norm(right-left)
            motion=(right-left)/length
            for k in np.arange(0,length,20):
                coords=[*(left+k*motion),*(left+(k+11)*motion)]
                pen.line(coords,'white',4)
                pen.line(coords,FACE,2)
            dot(*uv(np.zeros(3)),FACE)
            dot(*uv(lenses[j]),CAM)
    pen.line((50,1228,2206,1228),RULE,3)
    dot(65,1280,CAM)
    label(93,1279,'相机镜头',28,INK,True)
    dot(307,1280,FACE)
    label(335,1279,'法兰中心',28,INK,True)
    for x in range(542,615,20):
        pen.line((x,1280,x+11,1280),FACE,3)
    label(640,1279,'腕轴方向',28,INK,True)
    label(2206,1280,'左右以机器人自身为准。每行从同一视角观察，手指全开。',27,GRAY,False,'rm')
    label(52,1345,'对照时只绕法兰局部 Z 轴旋转夹爪，保持腕关节姿态不变。请按实物核对左右两侧的镜头位置。',27,GRAY)
    label(2206,1345,'离线几何对照',27,GRAY,True,'rm')
    OUT.parent.mkdir(exist_ok=True,parents=True)
    canvas.save(OUT)
    print(OUT)

if __name__=='__main__':
    main()
