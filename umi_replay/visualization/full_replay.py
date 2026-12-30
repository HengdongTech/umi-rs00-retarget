"""All source knots in chapter order. Offline only. No inter-episode motion."""
import argparse
from umi_replay.grippers.replay_payload import default_payload, PROFILE_SHA256
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from umi_replay import ROOT

DATA = ROOT/'gento-neck-replay-10'
WORK = Path('/tmp/skye_fixed')
OUT = ROOT/'prepared/fixed_replay'
from umi_replay.kinematics.fixed_base import CHAPTERS as EPS, require_fixed, check_base
SOURCES = ('head_left','left_wrist','right_wrist')
FPS = 30
W,H = 1440,840
BG = (247,250,252)
INK = (17,41,62)
MUTED = (78,101,120)
PALE = (218,229,236)
TEAL,ORANGE = (0,135,137),(219,86,34)
RGB = (TEAL,ORANGE)
AA = cv2.LINE_AA


def load(ep):
    if ep not in EPS:
        raise ValueError(f'第 {ep:03} 集没有已核对的固定底盘章节')
    with np.load(DATA/f'ep_{ep:03}.npz',allow_pickle=False) as src:
        ts = np.r_[src['state_time_s'][0],src['action_target_time_s']]
        tcp = np.concatenate((src['base_T_tcp_state_m'][:1],src['base_T_tcp_action_m']))
        opening = np.vstack((src['state20'][:1],src['action20']))[:,[9,19]]
        np.testing.assert_allclose(src['base_T_tcp_state_m'][1:],tcp[1:-1],atol=1.e-10,rtol=0)
    np.testing.assert_allclose(ts,np.arange(len(ts))/FPS,rtol=0,atol=1.e-9)
    if ep == 0:
        path = ROOT/'prepared/ep_000_from_home_retimed.npz'
    else:
        path = ROOT/f'prepared/whole_body/ep_{ep:03}.npz'
    base = np.zeros((len(ts),2))
    with np.load(path,allow_pickle=False) as p:
        check_base(p)
        np.testing.assert_allclose(p['source_s'],ts,atol=1e-9,rtol=0)
        np.testing.assert_array_equal(p['recorded_opening_lr'],opening)
        if ep == 0:
            joints = np.zeros((len(ts),17))
            joints[:,0] = float(p['lift_mm'])/1000
            joints[:,3:] = np.radians(p['joints_deg']).reshape(len(ts),14)
        else:
            joints = require_fixed(p)
            target = p['poses_m']
            np.testing.assert_allclose(target,tcp,atol=1e-10,rtol=0)
    require_fixed(dict(q_si=joints, base_xy_m=base))
    if joints.shape != (len(ts),17) or not np.isfinite(joints).all():
        raise ValueError('Invalid pose sequence')
    return dict(episode=np.full(len(ts),ep), source_s=ts, world_T_tcp_m=tcp, q_si=joints,
                base_xy_m=base, recorded_opening_lr=opening,
                has_observation=np.arange(len(ts))<len(ts)-1)


@lru_cache(None)
def font(size,bold):
    weight='Bold' if bold else 'Regular'
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+weight+'.ttc',size,index=2)


def label(draw,x,y,s,size=19,color=INK,bold=False,anchor='lm'):
    draw.text((x,y),s,fill=color,font=font(size,bold),anchor=anchor)


def number(img,x,y,s,size=.63,color=INK,width=1):
    cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_DUPLEX,size,color,width,AA)


def background(ep,top):
    image=Image.new('RGB',(W,H),BG)
    p=ImageDraw.Draw(image)
    label(p,30,45,'Gento Skye',34,INK,True)
    label(p,260,45,f'第 {ep:03} 集',27,INK,True)
    label(p,408,45,'全身轨迹回放',24,MUTED)
    label(p,1408,45,'离线模型     /     原始时间     /     30 帧每秒',20,MUTED,True,'rm')
    p.line((30,87,1410,87),PALE,2)
    for x in (601,935):p.line((x,110,x,733),PALE,2)
    label(p,30,123,'固定底盘',20,INK,True)
    label(p,565,123,'夹爪全开',18,MUTED,False,'rm')
    label(p,627,123,'双手目标  /  俯视',20,INK,True)
    label(p,907,123,'前方 ↑',17,MUTED,False,'rm')
    label(p,963,123,'原始录像',20,INK,True)
    label(p,1410,123,'头部左相机',17,MUTED,False,'rm')
    label(p,963,524,'左腕相机',18,TEAL,True)
    label(p,1195,524,'右腕相机',18,ORANGE,True)
    for x in range(638,911,24):p.line((x,165,x,375),(226,234,239))
    for y in range(165,376,24):p.line((628,y,911,y),(226,234,239))
    label(p,627,400,'原始坐标系  ·  每格 10 厘米',17,MUTED)
    p.line((626,426,909,426),PALE,2)
    label(p,627,456,'双手位置  /  毫米',19,INK,True)
    for i,axis in enumerate('XYZ'):label(p,717+74*i,492,axis,16,MUTED,True,'mm')
    for i,side in enumerate(('左','右')):
        label(p,631,528+i*36,side,18,RGB[i],True)
        label(p,631,661+i*42,side,18,RGB[i],True)
    p.line((626,592,909,592),PALE,2)
    label(p,627,620,'记录开度  /  仅显示',19,INK,True)
    p.line((30,747,1410,747),PALE,2)
    label(p,31,779,'进度',18,MUTED,True)
    label(p,308,779,'目标帧',18,MUTED)
    label(p,625,779,'本集时间',18,MUTED)
    label(p,1410,779,'仿真画面与原始录像同步',18,MUTED,False,'rm')
    for i in range(len(EPS)):
        c=TEAL if i < EPS.index(ep) else PALE
        p.rounded_rectangle((30+i*173,808,193+i*173,815),3,c)
    static=np.array(image)
    for side,color in enumerate(RGB):
        cv2.polylines(static,[top[:,side].copy()],False,tuple(int(178+.27*x) for x in color),3,AA)
    p=Image.new('RGB',(448,336), (233,240,245))
    label(ImageDraw.Draw(p),224,168,'最后一个目标没有对应录像',19,MUTED,True,'mm')
    return static,np.array(p)


def camera_paths(ep, count):
    manifest=json.loads((DATA/'video-manifest.json').read_text())
    clips={c['stream']:c for c in manifest['clips'] if c['episode']==ep}
    for stream in SOURCES:
        path=DATA/f'videos/ep_{ep:03}/{stream}.mp4'
        if clips[stream]['frames']!=count or hashlib.sha256(path.read_bytes()).hexdigest()!=clips[stream]['sha256']:
            raise ValueError(f'Unexpected recording {path}')
        yield path


def render(ep):
    cv2.setNumThreads(1)
    data=load(ep)
    ts=data['source_s']
    n=len(ts)
    xyz=data['world_T_tcp_m'][:,:,:3,3]
    top=np.rint([721,376]-xyz[:,:,[1,0]]*240).astype(np.int32)
    static,empty=background(ep,top)
    paths=[WORK/f'robot_{ep:03}.mp4',*camera_paths(ep,n-1)]
    caps=[cv2.VideoCapture(str(path),cv2.CAP_FFMPEG) for path in paths]
    for cap,count,path in zip(caps,[n,n-1,n-1,n-1],paths):
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))!=count or abs(cap.get(cv2.CAP_PROP_FPS)-FPS)>.001:
            raise ValueError(f'Invalid video {path}')
    frames=[(0,145,600,600),(962,153,448,336),(962,551,216,162),(1194,551,216,162)]
    cmd=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-s',f'{W}x{H}',
         '-r',str(FPS),'-i','-','-an','-c:v','libx264','-threads','2','-preset','veryfast','-crf','18',
         '-pix_fmt','yuv420p','-movflags','+faststart',str(WORK/f'chapter_{ep:03}.mp4')]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
        for k in range(n):
            img=static.copy()
            for i,(cap,(x,y,w,h)) in enumerate(zip(caps,frames)):
                if i and k==n-1:
                    img[y:y+h,x:x+w]=empty if i==1 else (233,240,245)
                    continue
                ok,shot=cap.read()
                if not ok:raise IOError(f'Short read {ep} frame {k}')
                if i:shot=cv2.resize(shot,(w,h),interpolation=cv2.INTER_AREA)
                cv2.cvtColor(shot,cv2.COLOR_BGR2RGB,dst=img[y:y+h,x:x+w])
            for a,col in enumerate(RGB):
                cv2.polylines(img,[top[:k+1,a].copy()],False,col,3,AA)
                pos=top[k,a]
                cv2.circle(img,pos,9,(255,255,255),-1,AA)
                cv2.circle(img,pos,6,col,-1,AA)
                for j,mm in enumerate(xyz[k,a]*1000):
                    number(img,686+j*74,536+a*36,f'{mm:5.0f}',.59)
                opening=data['recorded_opening_lr'][k,a]
                y=661+42*a
                cv2.rectangle(img,(669,y-6),(828,y+6),PALE,-1)
                if opening>0:cv2.rectangle(img,(669,y-6),(669+round(159*opening),y+6),col,-1)
                number(img,840,y+7,f'{100*opening:3.0f}%',.57,col)
            j=EPS.index(ep)
            number(img,97,787,f'{j+1:02d} / {len(EPS):02d}',.73)
            number(img,393,787,f'{k+1:03d} / {n}',.72)
            number(img,740,787,f'{ts[k]:05.2f} / {ts[-1]:05.2f} s',.70)
            x=30+j*173
            cv2.rectangle(img,(x,808),(x+int(163*(k+1)/n),815),TEAL,-1)
            if k==n//2:cv2.imwrite(str(WORK/f'check_{ep:03}.png'),img[:,:,::-1])
            enc.stdin.write(memoryview(img))
    for cap in caps:cap.release()
    if enc.returncode:raise IOError(f'Video encoder failed {ep}')
    print(f'ep_{ep:03}  {n} poses',flush=True)
    return n


def assemble():
    items=[load(ep) for ep in EPS]
    data={k:np.concatenate([p[k] for p in items]) for k in items[0]}
    count=len(data['episode'])
    if count!=1965 or int(data['has_observation'].sum())!=1957:
        raise ValueError('Missing samples or observations')
    data['video_s']=np.arange(count)/FPS
    data['virtual_base']=np.zeros(count,dtype=bool)
    data['chapter_start']=data['source_s']==0.
    np.savez_compressed(OUT/'offline_full.npz', offline_only=True,
                        rs00_expected=default_payload(), rs00_profile_sha256=PROFILE_SHA256, **data)
    offset=0
    with (WORK/'sequence.txt').open('w') as playlist,(WORK/'chapters.txt').open('w') as meta, (OUT/'chapters.csv').open('w') as f:
        print(';FFMETADATA1','title=Gento Skye 全身轨迹回放 · 离线模型',sep='\n',file=meta)
        writer=csv.writer(f)
        writer.writerow(['episode','start_frame','start_video_s','source_duration_s','targets','virtual_base_xy'])
        for ep,item in zip(EPS,items):
            n=len(item['source_s'])
            title=f'第 {ep:03} 集'
            writer.writerow([f'{ep:03}',offset,offset/FPS,item['source_s'][-1],n,0])
            print(f"file 'chapter_{ep:03}.mp4'",file=playlist)
            print('[CHAPTER]','TIMEBASE=1/30',f'START={offset}',f'END={offset+n}',f'title={title}',sep='\n',file=meta)
            offset+=n
    output=OUT/'Gento_Skye_fixed_8.mp4'
    subprocess.run(['ffmpeg','-nostdin','-y','-v','error','-f','concat','-safe','1','-i',str(WORK/'sequence.txt'),
                    '-f','ffmetadata','-i',str(WORK/'chapters.txt'),'-map','0:v:0','-map_metadata','1',
                    '-map_chapters','1','-c:v','copy','-video_track_timescale','30','-movflags','+faststart',str(output)],check=True)
    info=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_chapters','-show_frames',
            '-show_entries','frame=best_effort_timestamp_time:stream=width,height','-of','json',str(output)])
    probe=json.loads(info[info.index(b'{'):])
    pts=np.array([float(f['best_effort_timestamp_time']) for f in probe['frames']])
    np.testing.assert_allclose(pts,data['video_s'],rtol=0,atol=1e-6)
    chapters=[float(c['start_time']) for c in probe['chapters']]
    np.testing.assert_allclose(chapters,data['video_s'][data['chapter_start']],rtol=0,atol=.001)
    print(f'PASS {len(chapters)} chapters, {len(pts)} video frames, {len(pts)/FPS:.2f}s, all timestamps verified')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--join-only',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    if not args.join_only:
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(render,EPS))
    assemble()
