"""下载源分片并裁剪所选 episode 的四路相机和四路触觉视频。"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
REVISION = '26b6bfaa930b5507d88323be50240da3ced2f9b5'
DATASET = 'm1necgA/xtac-umi-g1-flip-261214'
STREAMS = ('head_left','head_right','left_wrist','right_wrist',
           'left_tactile_left','left_tactile_right',
           'right_tactile_left','right_tactile_right')


def run(args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def count_frames(path):
    info = json.loads(run(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=nb_frames,r_frame_rate,duration',
        '-of','json',str(path)]))['streams'][0]
    if info['r_frame_rate'] != '30/1':
        raise ValueError(f'{path} 帧率为 {info["r_frame_rate"]}')
    return int(info['nb_frames'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path(tempfile.gettempdir())/'bitacverse-video-cache')
    parser.add_argument('--proxy', help='可选 HTTP 代理，例如 http://127.0.0.1:7897')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    episodes = pq.read_table(ROOT/'source-meta/episodes.parquet').to_pandas().set_index('episode_index')
    manifest = json.loads((ROOT/'manifest.json').read_text())
    selected = [x['episode'] for x in manifest['episodes']]
    sources = {}
    jobs = []
    for ep in selected:
        row = episodes.loc[ep]
        n = int(row['length'])
        with np.load(ROOT/f'ep_{ep:03d}.npz') as traj:
            if n != len(traj['frame_index']):
                raise ValueError(f'episode {ep} 轨迹帧数不匹配')
        for stream in STREAMS:
            col = f'videos/observation.images.{stream}/'
            chunk = int(row[col+'chunk_index'])
            file = int(row[col+'file_index'])
            start = float(row[col+'from_timestamp'])
            end = float(row[col+'to_timestamp'])
            if abs((end-start)*30-n)>1e-4:
                raise ValueError(f'episode {ep} {stream} 时间范围与帧数不匹配')
            key = (stream,chunk,file)
            src = args.cache_dir/stream/f'chunk-{chunk:03d}'/f'file-{file:03d}.mp4'
            sources[key] = src
            jobs.append((ep,stream,n,start,src))

    def download(key, dest):
        if dest.is_file() and count_frames(dest)>0:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        path = f'videos/observation.images.{key[0]}/chunk-{key[1]:03d}/file-{key[2]:03d}.mp4'
        url = f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{path}'
        temp = dest.with_suffix('.part')
        cmd = ['curl','-fsSL','--retry','3','--max-time','240']
        if args.proxy:
            cmd += ['--proxy',args.proxy]
        run(cmd+[url,'-o',str(temp)])
        count_frames(temp)
        temp.replace(dest)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download,key,dest):key for key,dest in sources.items()}
        for f in as_completed(futures):
            f.result()
            print('已获取',futures[f],flush=True)

    def clip(job):
        ep,stream,n,start,src=job
        begin=round(start*30)
        if abs(begin/30-start)>1e-5 or begin+n>count_frames(src):
            raise ValueError(f'episode {ep} {stream} 超出源分片')
        dest=ROOT/'videos'/f'ep_{ep:03d}'/(stream+'.mp4')
        if dest.is_file() and count_frames(dest)==n:
            return (ep,stream,n,dest.stat().st_size)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp=dest.with_suffix('.part.mp4')
        run(['ffmpeg','-hide_banner','-loglevel','error','-y',
             '-ss',f'{begin/30:.9f}','-i',str(src),'-map','0:v:0',
             '-frames:v',str(n),'-vf','setpts=PTS-STARTPTS','-an',
             '-c:v','libx264','-preset','veryfast','-crf','20',
             '-pix_fmt','yuv420p','-vsync','0',str(temp)])
        if count_frames(temp)!=n:
            raise ValueError(f'episode {ep} {stream} 裁剪帧数不符')
        temp.replace(dest)
        return (ep,stream,n,dest.stat().st_size)

    records=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(clip,job) for job in jobs]
        for f in as_completed(futures):
            record=f.result()
            records.append(record)
            print('已裁剪',record[:3],flush=True)
    records.sort()
    (ROOT/'video-manifest.json').write_text(json.dumps({
        'source_dataset':DATASET,'revision':REVISION,'fps':30,
        'streams':STREAMS,'clips':[dict(episode=e,stream=s,frames=n,bytes=b)
                                for e,s,n,b in records]},indent=2))
    print('完成',len(records),'段视频')


if __name__=='__main__':
    main()
