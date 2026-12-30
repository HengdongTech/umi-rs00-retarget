"""Render the four original cameras and a model comparison at recorded state times."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import hashlib
import json
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from umi_replay.planning import snapshot_034 as snap
from umi_replay.visualization.preview_mount_034 import prep, label, TEAL, ORANGE, INK, GREY, LENS_COLOR, BLUE

ROOT = snap.ROOT/'gento-neck-replay-10'
OUT = snap.OUT/'fisheye_034'
STREAMS = ('head_left','head_right','left_wrist','right_wrist')
N = 281
FPS = 30
RESIZE = getattr(Image,'Resampling',Image).LANCZOS

def data():
    manifest=json.loads((ROOT/'video-manifest.json').read_text())
    with np.load(ROOT/'ep_034.npz',allow_pickle=False) as recording, np.load(snap.PATH,allow_pickle=False) as plan:
        assert int(recording['episode_index'])==34
        np.testing.assert_array_equal(recording['frame_index'],np.arange(N))
        np.testing.assert_allclose(recording['state_time_s'],np.arange(N)/FPS,rtol=0,atol=1e-6)
        np.testing.assert_allclose(plan['source_s'][:-1],recording['state_time_s'],rtol=0,atol=1e-6)
        np.testing.assert_allclose(recording['base_T_tcp_state_m'][1:],recording['base_T_tcp_action_m'][:-1],atol=1.e-6)
        indices=plan['knot_indices'][:-1]
        opening=recording['state20'][:,[9,19]]
        np.testing.assert_array_equal(opening,plan['recorded_opening_lr'][:-1])
        assert indices.shape==(N,) and (np.diff(indices)>0).all()
        np.savetxt(OUT/'timestamps.csv',np.c_[np.arange(N),np.arange(N)/FPS,indices,plan['time_s'][indices],opening],
                   fmt=['%d','%.6f','%d','%.2f','%.6f','%.6f'],delimiter=',',comments='',
                   header='frame_0based,video_s,command_index,plan_s,left_opening,right_opening')
    paths=[]
    for stream in STREAMS:
        path=ROOT/'videos/ep_034'/(stream+'.mp4')
        record,=[r for r in manifest['clips'] if r['episode']==34 and r['stream']==stream]
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
        assert record['frames']==N and manifest['fps']==FPS
        output=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-of','json',
               '-show_entries','frame=best_effort_timestamp_time',str(path)],stderr=subprocess.PIPE,text=True)
        info=json.loads(output[output.index('{'):])
        np.testing.assert_allclose([float(r['best_effort_timestamp_time']) for r in info['frames']],
                                   np.arange(N)/FPS,atol=1e-6,rtol=0)
        paths.append(path)
    return indices,opening,paths

@contextmanager
def writer(name,size):
    proc=subprocess.Popen(['ffmpeg','-nostdin','-loglevel','error','-y','-f','rawvideo','-s',size,
        '-pix_fmt','rgb24','-r',str(FPS),'-i','-','-an','-c:v','libx264','-crf','16','-threads','2',
        '-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/(name+'.mp4'))],stdin=subprocess.PIPE)
    try:
        yield proc.stdin
    finally:
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('Encoding failed '+name)

def background(tiled):
    image=Image.new('RGB',(1280,1064) if tiled else (1920,1080),(248,251,253))
    d=ImageDraw.Draw(image)
    if tiled:
        for x,y,title in [(0,0,'头戴左目'),(640,0,'头戴右目'),(0,532,'左腕'),(640,532,'右腕')]:
            label(d,x+19,y+25,title,24,INK,True)
        label(d,1248,25,'034     /     UMI 原片',21,GREY,True,'rm')
    else:
        for x,title,col in [(20,'左腕鱼眼',TEAL),(660,'头戴左目',INK),(1300,'右腕鱼眼',ORANGE)]:
            label(d,x,32,title,26,col,True)
        label(d,20,587,'左腕模型',24,TEAL,True)
        label(d,1300,587,'右腕模型',24,ORANGE,True)
        label(d,660,587,'Skye  034',24,INK,True)
        label(d,20,944,'RS00    /    当前模型绕法兰 Z 轴 180°',24,INK,True)
        label(d,20,992,'两侧夹爪固定全开',22,GREY)
        for x,c,s in ((33,LENS_COLOR,'相机镜头'),(226,BLUE,'法兰中心')):
            d.ellipse((x-9,1041-9,x+9,1041+9),fill=c)
            label(d,x+20,1041,s,21,GREY)
        label(d,1300,944,'录制开度',24,INK,True)
        label(d,1300,992,'左',22,TEAL,True)
        label(d,1300,1041,'右',22,ORANGE,True)
    return image

def corrected_preview():
    from umi_replay.kinematics.retarget_034_offline import CANDIDATE, corrected_targets
    from umi_replay.visualization.preview_mount_034 import render_poses
    from umi_replay.validation.verify_whole_body_mesh import load_plan
    q,target=load_plan(CANDIDATE,False)
    t,wanted,opening=corrected_targets()
    np.testing.assert_allclose(target,wanted,rtol=0,atol=1.e-10)
    with np.load(CANDIDATE,allow_pickle=False) as plan:
        assert bool(plan['offline_only']) and not bool(plan['retimed'])
        np.testing.assert_array_equal(plan['source_s'],t)
        np.testing.assert_array_equal(plan['recorded_opening_lr'],opening)
    return render_poses(q)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mirrored-v1',action='store_true')
    corrected=parser.parse_args().mirrored_v1
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True,parents=True)
    ix,opening,paths=data()
    print('4 streams verified; first and last state', ix[[0,-1]]*.01,flush=True)
    render=corrected_preview() if corrected else prep()
    if corrected:
        ix=np.arange(N)
    grid,base=background(True),background(False)
    with ExitStack() as stack:
        caps=[]
        for path in paths:
            cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
            if not cap.isOpened(): raise OSError(path)
            stack.callback(cap.release)
            caps.append(cap)
        raw=None if corrected else stack.enter_context(writer('cameras_034','1280x1064'))
        name='aligned_034' if corrected else 'compare_034'
        compare=stack.enter_context(writer(name,'1920x1080'))
        pool=stack.enter_context(ThreadPoolExecutor(6))
        for first in range(0,N,18):
            for k,model in enumerate(pool.map(render,ix[first:first+18]),start=first):
                views=[]
                for cam in caps:
                    ok,bgr=cam.read()
                    if not ok: raise OSError(f'Failed at {k}')
                    if bgr.shape[:2]==(960,1280):
                        bgr=cv2.resize(bgr,(640,480),interpolation=cv2.INTER_AREA)
                    assert bgr.shape==(480,640,3)
                    views.append(Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
                stamp=f'{k:03d} / 280    ·    {k/FPS:.2f} s'
                if raw is not None:
                    four=grid.copy()
                    for j,v in enumerate(views):
                        four.paste(v,(j%2*640,52+(j//2)*532))
                    label(ImageDraw.Draw(four),615,25,stamp,21,GREY,True,'rm')
                    raw.write(four.tobytes())
                sheet=base.copy()
                for j,v in enumerate((views[2],views[0],views[3])):
                    sheet.paste(v,(640*j,64))
                for j,y in enumerate([144,520]):
                    sheet.paste(model.crop((802,y,1569,y+330)).resize((640,275),RESIZE),(1280*j,626))
                sheet.paste(model.crop((16,138,758,850)).resize((455,437),RESIZE),(732,631))
                d=ImageDraw.Draw(sheet)
                label(d,1260,32,'原片    '+stamp,23,GREY,True,'rm')
                note='左右手分别换轴   /   离线重算' if corrected else f'对应计划时间    {ix[k]*.01:.2f} s'
                label(d,1260,587,note,22,TEAL if corrected else GREY,True,'rm')
                label(d,1900,587,'双爪全开',21,GREY,False,'rm')
                for j,col in enumerate([TEAL,ORANGE]):
                    f=float(opening[k,j])
                    y=992+49*j
                    label(d,1460,y,f'{100*f:.1f}%',24,col,True,'rm')
                    d.rounded_rectangle((1485,y-7,1897,y+7),7,(210,223,229))
                    d.rounded_rectangle((1485,y-7,1485+round(f*412),y+7),7,col)
                compare.write(sheet.tobytes())
            print(min(N,first+18),'/',N,flush=True)
        assert not any(c.read()[0] for c in caps)
if __name__=='__main__':
    main()
