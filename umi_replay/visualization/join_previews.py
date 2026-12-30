"""Join the seven checked offline Skye previews and verify every video frame."""
import csv
import json
from pathlib import Path
import subprocess
import tempfile
from fractions import Fraction
from umi_replay import ROOT

OUT = ROOT/'prepared'/'whole_body'


def info(path):
    result = subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
             '-show_entries','stream=r_frame_rate,width,height,nb_frames','-show_chapters',
             '-of','json',str(path)])
    # The Jetson FFmpeg build emits an EGL diagnostic before its JSON on a headless host.
    probe = json.loads(result[result.index(b'{'):])
    stream, = probe['streams']
    if (stream['width'], stream['height'], Fraction(stream['r_frame_rate'])) != (1280,800,16):
        raise ValueError(f'Inconsistent video format {path.name}')
    return int(stream['nb_frames']), probe['chapters']


def main():
    with (OUT/'timing.csv').open() as fp:
        items = list(csv.DictReader(fp))
    if [item['episode'] for item in items] != ['034','068','102','170','204','238','272']:
        raise ValueError('Unexpected episode order')
    with tempfile.TemporaryDirectory() as d:
        concat = Path(d)/'clips.txt'
        metadata = Path(d)/'chapters.txt'
        total = 0
        with concat.open('w') as clips, metadata.open('w') as titles:
            print(';FFMETADATA1', file=titles)
            print('title=Gento Skye 全身轨迹 · 7 倍速离线预览', file=titles)
            for item in items:
                ep = item['episode']
                path = OUT/f'preview_{ep}.mp4'
                n, _ = info(path)
                if n != round(float(item['total_s'])*16/7)+1:
                    raise ValueError(f'Incomplete video {ep} with {n} frames')
                print(f"file '{path}'", file=clips)
                print('[CHAPTER]', 'TIMEBASE=1/16', f'START={total}', f'END={total+n}',
                      f'title=第 {ep} 集', sep='\n', file=titles)
                total += n
        movie = OUT/'preview_sequence.mp4'
        subprocess.run(['ffmpeg','-nostdin','-loglevel','error','-y','-f','concat','-safe','0',
                        '-i',str(concat),'-f','ffmetadata','-i',str(metadata),'-map','0:v:0',
                        '-map_metadata','1','-map_chapters','1','-c:v','copy','-movflags',
                        '+faststart',str(movie)],check=True)
        n, chapters = info(movie)
        if n != total or len(chapters) != len(items):
            raise ValueError(f'Unexpected length or chapter count {n} {len(chapters)}')
        subprocess.run(['ffmpeg','-nostdin','-xerror','-v','error','-i',str(movie),
                        '-map','0:v:0','-f','null','-'], check=True)
        print(f'Validated {movie} with {n} frames, {len(chapters)} chapters, {n/16:.2f} seconds')


if __name__ == '__main__':
    main()
