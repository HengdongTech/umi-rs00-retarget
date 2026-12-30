"""Reconstruct the 22:14 Skye 034 body feedback at fourfold speed. Offline only."""
import hashlib
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import ImageDraw
import numpy as np

import preview_mount_034 as pv

ROOT = Path(__file__).resolve().parent
LOG = ROOT/'runs/WHOLE_034_1798553680892500387.npz'
OUT = ROOT/'prepared/skye_rs00/repeat_034/measured'
VIDEO = OUT/'skye_034_measured_2214_4x.mp4'
SHA256 = 'd73655424a315f032415a7ab15c9326cd8ed993380039319dbe0e039c853ec8b'


def load():
    if hashlib.sha256(LOG.read_bytes()).hexdigest() != SHA256:
        raise ValueError('Unexpected log')
    pv.verify_v2_034_meshes()
    with np.load(LOG, allow_pickle=False) as log, np.load(
            ROOT/'prepared/skye_rs00/corrected_034/timed_034.npz',allow_pickle=False) as plan:
        feedback = log['actual']
        samples = log['read_s']
        times = samples-samples[0]
        submitted = log['submitted_s']
        knots = plan['knot_indices']
        np.testing.assert_array_equal(log['head_target_deg'],pv.snap.HEAD_DEG)
        np.testing.assert_array_equal(log['target'],plan['command_mm_deg'])
        np.testing.assert_array_equal(plan['urdf_sha256'],pv.V2_034_MODEL_SHA256)
        np.testing.assert_array_equal(knots[[0,-1]],[5190,18738])
        if (log['complete'] or str(log['last_phase'])!='idle waist'
                or feedback.shape!=(18839,17) or times.shape!=(len(feedback),)
                or submitted.shape!=(len(feedback),4)
                or not np.isfinite(feedback).all() or not np.isfinite(submitted).all()
                or not np.all(np.diff(log['serial'])>0)
                or not np.all(np.diff(submitted.ravel())>0)
                or not np.all(submitted>samples[:,None])
                or not np.all(abs(np.diff(times)-.01)<.001)):
            raise ValueError('Unexpected or incomplete position stream')
        print(LOG.name, 'body samples',len(times),'duration',times[-1], 's. Aborted after final hold on switch to idle.',flush=True)
        return feedback, times, tuple(knots[[0,-1]])


def main():
    actual,times,bounds=load()
    si=actual/np.r_[1000.,np.full(16,180./np.pi)]
    frame=pv.render_poses(si,actual,episode=bounds)
    OUT.mkdir(exist_ok=True,parents=True)
    fps=12
    timeline=np.linspace(0,times[-1],round(times[-1]*fps/4))
    right=np.clip(np.searchsorted(times,timeline),1,len(times)-1)
    indices=np.where(abs(times[right-1]-timeline)<abs(times[right]-timeline),right-1,right)
    def render(k):
        im=frame(k)
        draw=ImageDraw.Draw(im)
        bg=(248,251,253)
        draw.rectangle((0,0,pv.W-1,80),fill=bg)
        pv.label(draw,35,41,'034    /    17 轴编码器反馈重建',30,pv.INK,True)
        pv.label(draw,521,42,'上次记录    12 月 29 日 22:14    ·    4 倍速',21,pv.GREY)
        pv.label(draw,1565,42,'模型假设双爪固定全开    ·    非实拍',22,pv.ORANGE,True,'rm')
        draw.rectangle((1010,858,1598,918),fill=bg)
        pv.label(draw,1565,889,f'反馈时间    {times[k]:06.2f}   /   {times[-1]:.2f} s',22,pv.INK,True,'rm')
        if k in (indices[0],indices[len(indices)//2],indices[-1]):
            im.save(OUT/f'frame_{k:05d}.png')
        return im
    start=time.monotonic()
    command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{pv.W}x{pv.H}','-framerate',str(fps),'-i','-','-an','-c:v','libx264','-threads','3',
        '-preset','veryfast','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart',str(VIDEO)]
    proc=subprocess.Popen(command,stdin=subprocess.PIPE)
    try:
        with ThreadPoolExecutor(8) as pool:
            for i in range(0,len(indices),32):
                for im in pool.map(render,indices[i:i+32]):
                    proc.stdin.write(im.tobytes())
                print(min(i+32,len(indices)),len(indices),round(time.monotonic()-start,2),flush=True)
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('encoding failed')
    np.savetxt(OUT/'frame_times.csv', np.column_stack([np.arange(len(indices))/fps,indices,times[indices]]),
               delimiter=',',header='video_s,feedback_index,relative_read_s',comments='',fmt=['%.6f','%d','%.6f'])
    print(VIDEO)


if __name__=='__main__':
    main()
