"""Offline only. Render the locked Skye 034 plan and both RS00 camera positions."""
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
import xml.etree.ElementTree as ET
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull
from umi_replay.validation.check_model import JointLayout, pin
from umi_replay.visualization.preview_034 import renderer, font
from umi_replay.kinematics.robot_description import URDF, PACKAGE_ROOT, V2_034_MODEL_SHA256, verify_v2_034_meshes
from umi_replay.planning import snapshot_034 as snap

OUT = snap.OUT / 'mount_review'
W,H = 1600,960
INK = (22,43,64)
GREY = (68,91,112)
TEAL = (0,132,135)
ORANGE = (199,76,28)
LENS_COLOR = (158,40,111)
BLUE = (53,104,216)
RULE = (206,218,227)
SIDES = [('left','L',TEAL),('right','R',ORANGE)]
LENS = [s+'_taccap_camera_optical_link' for s,_,_ in SIDES]
AA = 2

def label(d, x, y, value, size=20, color=INK, strong=False, align='lm'):
    d.text((x,y),value,font=font(size,strong),fill=color,anchor=align)

def visuals(model):
    xml = ET.parse(URDF)
    mats = {m.get('name'): np.fromstring(m.find('color').get('rgba'),sep=' ')[:3]
            for m in xml.findall('material')}
    for link in xml.findall('link'):
        name=link.get('name')
        for v in link.findall('visual'):
            mesh=v.find('geometry/mesh')
            path=PACKAGE_ROOT/mesh.get('filename').removeprefix('package://')
            stl=np.fromfile(path,dtype=[('n','<f4',3),('p','<f4',(3,3)),('t','<u2')],offset=84)
            if 84+stl.nbytes!=path.stat().st_size or not model.existFrame(name): raise ValueError(name)
            origin=v.find('origin')
            r=pin.rpy.rpyToMatrix(np.fromstring(origin.get('rpy'),sep=' '))
            t=np.fromstring(origin.get('xyz'),sep=' ')
            pts=(stl['p']*np.fromstring(mesh.get('scale','1 1 1'),sep=' '))@r.T+t
            c=(171,191,207)
            if '_taccap_' in name:
                lin=mats[v.find('material').get('name')]
                c=255*np.where(lin<.0031308, 12.92*lin,1.055*lin**(1/2.4)-.055)
            elif name.endswith('_L'): c=(27,176,175)
            elif name.endswith('_R'): c=(243,118,63)
            elif name in ('ZQL_Link','ZHL_Link','YQL_Link','YHL_Link','head_Link_2'): c=(65,89,109)
            yield name,model.getFrameId(name),np.ascontiguousarray(pts,dtype='f'),np.array(c,dtype='f')

def view(eye):
    z=np.array(eye,dtype=float)
    z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z)
    x/=np.linalg.norm(x)
    return np.array([x,np.cross(x,z),z])

def mark(img, p, c):
    xy=tuple(np.rint(p).astype(int))
    for radius,color in ((10,(28,42,58)),(8,(255,255,255)),(6,c)):
        cv2.circle(img,xy,radius,color,-1,cv2.LINE_AA)

def load_timed_commands(corrected=False, from_end=False):
    """Bind the preview to both the stream and the plan that supplied its start."""
    verify_v2_034_meshes()
    if corrected or from_end:
        from umi_replay.planning import corrected_034 as original
        record,source=original.inputs()
        if from_end:
            from umi_replay.planning import repeat_034 as plan
            previous,prior_ix=load_timed_commands(corrected=True)
            start=previous[-1]
            binding=('previous_plan_sha256',original.HASH)
        else:
            plan=original
            start=record['measured']
            binding=('snapshot_sha256',original.START_HASH)
    else:
        plan=snap
        start=snap.readings()[1]['measured']
        binding=('snapshot_sha256',snap.SNAPSHOTS[-1][1])
    with np.load(plan.PATH,allow_pickle=False) as f:
        commands=f['command_mm_deg']
        commands.setflags(write=False)
        plan.assert_path(commands)
        np.testing.assert_array_equal(f['head_deg'],snap.HEAD_DEG)
        np.testing.assert_array_equal(f['urdf_sha256'],V2_034_MODEL_SHA256)
        np.testing.assert_array_equal(f[binding[0]],binding[1])
        ix=f['knot_indices']
        if corrected or from_end:
            plan.check_targets(ix,f['poses_m'])
            np.testing.assert_array_equal(f['revision'],plan.REVISION)
            np.testing.assert_array_equal(f['rs00_profile_sha256'],original.PROFILE_SHA256)
            np.testing.assert_array_equal(f['rs00_expected'],original.default_payload())
            for key in ('poses_m','source_s','recorded_opening_lr'):
                np.testing.assert_array_equal(f[key],source[key])
            if from_end:
                np.testing.assert_array_equal(commands[-1],start)
                np.testing.assert_array_equal(ix-ix[0],prior_ix-prior_ix[0])
                np.testing.assert_array_equal(commands[ix[0]:],previous[prior_ix[0]:])
        else:
            np.testing.assert_array_equal(ix[[0,-1]],[4968,18131])
        np.testing.assert_array_equal(f['time_s'],np.arange(len(commands))*.01)
        np.testing.assert_array_equal(commands[0],start)
        np.testing.assert_array_equal(commands[ix[0]-100:ix[0]],np.tile(commands[ix[0]],(100,1)))
        np.testing.assert_array_equal(commands[ix[-1]+1:],np.tile(commands[ix[-1]],(100,1)))
    return commands,ix


def prep(corrected=False, from_end=False, openings=False):
    if openings and not from_end:
        raise ValueError('开度示意仅支持换轴修正版末帧起步。')
    commands,ix=load_timed_commands(corrected,from_end)
    si=commands.astype('f')/np.r_[1000.,np.full(16,180./np.pi)]
    fractions=None
    if openings:
        from umi_replay.grippers.openings_034 import schedule
        from umi_replay.planning import repeat_034
        fractions=np.array(schedule(),dtype=float,copy=True)
        if fractions.shape!=(len(si),2) or not np.all((fractions>=0)&(fractions<=1)):
            raise ValueError('第 034 集的双爪开度数据无效。')
        with np.load(repeat_034.PATH,allow_pickle=False) as f:
            np.testing.assert_allclose(fractions[ix],f['recorded_opening_lr'],atol=1e-7,rtol=0)
        np.testing.assert_array_equal(fractions[:ix[0]-100+1],1.)
        np.testing.assert_allclose(fractions[-1],1.,atol=1e-7,rtol=0)
        fractions.setflags(write=False)
    return render_poses(si, commands, episode=tuple(ix[[0,-1]]), corrected=corrected,
                        from_end=from_end, fractions=fractions)


def render_poses(si, commands=None, *, episode=None, corrected=False, from_end=False, fractions=None):
    """Return a mesh renderer. Without timed commands only the three viewports are drawn."""
    cv2.setNumThreads(1)
    model=pin.buildModelFromUrdf(str(URDF))
    layout=JointLayout(model)
    q=layout.open_q()
    q[layout.head]=np.deg2rad(snap.HEAD_DEG)
    if fractions is not None:
        # JointLayout groups each pair of mirrored hinges by hand, left then right.
        # Scale the open hinge angles for illustration, never as motor angles.
        finger_angles=np.repeat(fractions,2,axis=1)*q[layout.fingers]
        finger_angles.setflags(write=False)
    layout.check_positions(si)
    pieces=list(visuals(model))
    views=[view((1,-.5,.24)),view((.77,1,.35)),view((.77,-1,.35))]
    zoom=[[p for p in pieces if p[0].startswith(s+'_taccap_') or p[0] in
           (f'Link6_{a}',f'Link7_{a}',f'TCP_Link_{a}')] for s,a,_ in SIDES]
    still = [p for p in pieces if p[0] in ('base_link','ZQL_Link','ZHL_Link','YQL_Link','YHL_Link',
                  'ZQ_Link','ZH_Link','YQ_Link','YH_Link')]
    moving = [p for p in pieces if p[0] not in {item[0] for item in still}]
    data=model.createData()
    q[layout.moving]=si[0]
    pin.framesForwardKinematics(model,data,q)
    lens=[model.getFrameId(n) for n in LENS]
    for i,arm in enumerate(layout.arm_tcp):
        a=data.oMf[arm]
        opt=a.inverse()*data.oMf[lens[i]]
        tip=a.inverse()*data.oMf[layout.tips[i]]
        np.testing.assert_allclose(opt.translation*1000,[24.65,0,104.55],atol=1.e-5)
        np.testing.assert_allclose(tip.translation*1000,[-34.85,0,221.257751567],atol=1.e-5)
        print('Wrist',i,'lens height [mm]',round(1000*(data.oMf[lens[i]].translation-a.translation)[2],2),
              'EEF height [mm]',round(1000*(data.oMf[layout.tips[i]].translation-a.translation)[2],2))
    draw=renderer()
    def raster(meshes, d, pic, depth, mat, shift):
        for _,idx,tri,col in meshes:
            frame=d.oMf[idx]
            m=np.empty((3,4),'f')
            m[:,:3]=mat@frame.rotation
            m[:,3]=mat@frame.translation+shift
            draw(pic.ctypes.data,depth.ctypes.data,pic.shape[1],pic.shape[0],tri.ctypes.data,len(tri),m.ctypes.data,col.ctypes.data)
    bw,bh=742,744
    cam=views[0]*372
    shift=np.array([363,695,0])-cam@[.16,0,0]
    photo=np.full((bh*AA,bw*AA,3),250,np.uint8)
    photo[:]=(248,251,253)
    depth=np.full(photo.shape[:2],-1.e7,np.float32)
    for a in np.arange(-.8,.81,.2):
        for p1,p2 in [((a,-.75,0),(a,.75,0)),((-.72,a,0),(.72,a,0))]:
            proj=lambda pt:tuple(np.rint(AA*(cam@pt+shift)[:2]).astype(int))
            cv2.line(photo,proj(p1),proj(p2),(219,230,237),2,cv2.LINE_AA)
    raster(still,data,photo,depth,AA*cam,AA*shift)
    ww,wh=767,330
    # Fixed world camera rotations. Only the centre of each wrist view moves.
    # Tight projected bounds of the wrist, including the complete forearm joint.
    # The extrema of each rotated link always fall on its convex hull.
    def envelope(parts):
        hulls=[]
        for idx in sorted(set(p[1] for p in parts)):
            points=np.vstack([p[2].reshape(-1,3) for p in parts if p[1]==idx])
            points=np.unique(points,axis=0)
            hulls.append((idx,points[ConvexHull(points).vertices].astype(float)))
        return hulls
    limits=[envelope(v) for v in zoom]
    centre=np.array([ww/2,wh/2,0])
    base=Image.new('RGB',(W,H),(248,251,253))
    d=ImageDraw.Draw(base)
    label(d,36,42,'Gento Skye',33,INK,True)
    suffix='   ·   换轴修正版末帧起步' if from_end else '   ·   换轴修正版' if corrected else ''
    label(d,257,42,'034   /   全身回放预览'+suffix,29,INK,True)
    jaws='开度示意' if fractions is not None else '双爪全开'
    label(d,W-36,42,f'RS00    ·    法兰 Z 轴旋转 180°    ·    {jaws}    ·    离线模型',22,GREY,False,'rm')
    d.line((35,82,W-35,82),RULE,2)
    d.line((772,104,772,842),RULE,2)
    for j,(s,letter,col) in enumerate(SIDES):
        y=119+j*380
        label(d,803,y,('左腕' if not j else '右腕')+'   '+letter,24,col,True)
        label(d,933,y,('左前方视角' if not j else '右前方视角'),19,GREY)
        if j==0:
            for xx,cc,txt in ((1280,BLUE,'法兰中心'),(1432,LENS_COLOR,'相机镜头')):
                d.ellipse((xx-8,y-8,xx+8,y+8),cc)
                label(d,xx+17,y,txt,19,INK)
    d.line((804,475,1564,475),RULE,2)
    d.line((35,852,W-35,852),RULE,2)
    label(d,480,890,'腰部俯仰',18,GREY)
    label(d,769,890,'腰部转动',18,GREY)
    label(d,232,890,'升降',18,GREY)
    base=np.array(base)
    def render(k):
        local=model.createData()
        pos=q.copy()
        pos[layout.moving]=si[k]
        if fractions is not None:
            pos[layout.fingers]=finger_angles[k]
        pin.framesForwardKinematics(model,local,pos)
        out=base.copy()
        top=photo.copy()
        raster(moving,local,top,depth.copy(),AA*cam,AA*shift)
        out[106:106+bh,16:16+bw]=cv2.resize(top,(bw,bh),interpolation=cv2.INTER_AREA)
        for i,idx in enumerate(layout.arm_tcp):
            arm=local.oMf[idx]
            view2=views[i+1][:2]
            uv=[]
            for link,verts in limits[i]:
                pose=local.oMf[link]
                uv.append(verts@(view2@pose.rotation).T+view2@pose.translation)
            uv=np.vstack(uv)
            low,high=uv.min(axis=0),uv.max(axis=0)
            scale=min(1720.,(ww-60)/(high[0]-low[0]),(wh-38)/(high[1]-low[1]))
            mat=scale*views[i+1]
            offset=centre-np.r_[scale*(low+high)/2,0.]
            pic=np.full((wh*AA,ww*AA,3),255,np.uint8)
            zbuf=np.full((wh*AA,ww*AA),-1.e7,np.float32)
            raster(zoom[i],local,pic,zbuf,AA*mat,AA*offset)
            pic=cv2.resize(pic,(ww,wh),interpolation=cv2.INTER_AREA)
            for point,color in [(arm.translation,BLUE),(local.oMf[lens[i]].translation,LENS_COLOR)]:
                mark(pic,(mat@point+offset)[:2],color)
            y=144+376*i
            out[y:y+wh,802:802+ww]=pic
        image=Image.fromarray(out)
        if commands is None:
            return image
        d=ImageDraw.Draw(image)
        label(d,35,119,'全身',24,INK,True)
        label(d,110,120,'右前方视角',19,GREY)
        t=k*.01
        first,last=episode
        total=len(commands)-1
        title='起点过渡' if k<first-100 else '起点保持' if k<first else '第 034 集' if k<last else '终点保持'
        if fractions is not None:
            for j,(_,_,color) in enumerate(SIDES):
                yy=119+380*j
                value=fractions[k,j]
                label(d,1238,yy-5,f'开度   {value:5.1%}',21,color,True,'rm')
                d.rounded_rectangle((1093,yy+13,1238,yy+18),2,RULE)
                d.rounded_rectangle((1093,yy+13,1093+145*value,yy+18),2,color)
            if first-100<=k<first:
                title='开度过渡'
            elif k>=last:
                title='双爪复开'
        label(d,35,890,title,24,TEAL,True)
        l,p,y=commands[k,:3]
        p,y=[a if abs(a)>=.05 else 0. for a in (p,y)]
        for x,txt in ((296,f'{l:.1f} mm'),(578,f'{p:+.1f}°'),(866,f'{y:+.1f}°')):
            label(d,x,889,txt,22,INK,True)
        label(d,1565,889,f'计划时间    {t:06.2f}   /   {total*.01:.2f} s',22,INK,True,'rm')
        end=35+1530*k/total
        d.rounded_rectangle((35,924,1565,932),4,RULE)
        d.rectangle((35,924,end,932),TEAL)
        for idx in (first,last):
            x=35+1530*idx/total
            d.line((x,919,x,937),ORANGE,3)
        d.ellipse((end-7,921,end+7,935),INK)
        return image
    return render

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--video',action='store_true')
    ap.add_argument('--corrected',action='store_true',help='使用修正版轨迹，视频以 4 倍速播放')
    ap.add_argument('--from-end',action='store_true',help='从换轴修正版末帧起步，视频以 4 倍速播放')
    ap.add_argument('--openings',action='store_true',help='仅配合 --from-end，按左右归一化开度演示手指运动')
    ap.add_argument('--workers',type=int,default=6)
    args=ap.parse_args()
    if args.openings and not args.from_end:
        ap.error('--openings 要求同时指定 --from-end')
    tag='openings_' if args.openings else ''
    if args.from_end:
        from umi_replay.planning import repeat_034 as plan
        out,speed=plan.OUT,4
    elif args.corrected:
        from umi_replay.planning import corrected_034 as plan
        out,speed=plan.OUT,4
    else:
        plan=snap
        out,speed=OUT,1
    out.mkdir(exist_ok=True,parents=True)
    frame=prep(args.corrected,args.from_end,args.openings)
    total=plan.SAMPLES-1
    if not args.video:
        with np.load(plan.PATH,allow_pickle=False) as f:
            first=f['knot_indices'][0]
        for k in (0,2500,first,9100,13680,total):
            stamp=time.monotonic()
            frame(k).save(out/f'pose_{tag}{k:05}.png')
            print(k,round(time.monotonic()-stamp,3),flush=True)
        return
    fps=12
    knots=np.rint(np.linspace(0,total,round(total*.01*fps/speed))).astype(int)
    start=time.monotonic()
    proc=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{W}x{H}','-framerate',str(fps),'-i','-','-an','-c:v','libx264','-threads','3',
        '-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(out/f'skye_034_{tag}{speed}x.mp4')],stdin=subprocess.PIPE)
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            for i in range(0,len(knots),36):
                for im in pool.map(frame,knots[i:i+36]):
                    proc.stdin.write(im.tobytes())
                print(i+len(knots[i:i+36]),'/',len(knots),round(time.monotonic()-start,2),flush=True)
    finally:
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('encoding failed')
if __name__=='__main__':
    main()
