"""核对轨迹与视频，并生成可搬运的完整回放数据包。"""
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import numpy as np

ROOT = Path(__file__).resolve().parent
ZIP = ROOT.parent/'gento-neck-replay-10-with-videos.zip'


def video_info(path):
    result = subprocess.run(['ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=nb_frames,r_frame_rate,duration',
        '-of','json',str(path)],check=True,capture_output=True,text=True)
    return json.loads(result.stdout)['streams'][0]


def main():
    tracks = json.loads((ROOT/'manifest.json').read_text())
    videos = json.loads((ROOT/'video-manifest.json').read_text())
    expected = {(e['episode'],stream) for e in tracks['episodes']
                for stream in videos['streams']}
    actual = {(e['episode'],e['stream']) for e in videos['clips']}
    assert actual == expected and len(videos['clips']) == 80
    total_frames = 0
    for clip in videos['clips']:
        ep, stream = clip['episode'],clip['stream']
        path = ROOT/'videos'/f'ep_{ep:03d}'/(stream+'.mp4')
        count = next(e['frames'] for e in tracks['episodes'] if e['episode']==ep)
        info = video_info(path)
        assert info['r_frame_rate']=='30/1'
        assert int(info['nb_frames'])==count==clip['frames']
        assert abs(float(info['duration'])-count/30)<1e-5
        assert path.stat().st_size==clip['bytes']
        clip['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        total_frames+=count
    for episode in tracks['episodes']:
        ep = episode['episode']
        with np.load(ROOT/f'ep_{ep:03d}.npz') as data:
            n=episode['frames']
            assert data['base_T_tcp_state_m'].shape==data['base_T_tcp_action_m'].shape==(n,2,4,4)
            np.testing.assert_allclose(data['action20'][:-1],data['state20'][1:],atol=1e-10,rtol=0)
            np.testing.assert_allclose(data['action_target_time_s'],(data['frame_index']+1)/30)
    (ROOT/'video-manifest.json').write_text(json.dumps(videos,indent=2))
    with ZipFile(ZIP,'w') as archive:
        for path in sorted(ROOT.rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts:
                compression = ZIP_STORED if path.suffix in ('.mp4','.npz') else ZIP_DEFLATED
                archive.write(path,'gento-neck-replay-10/'+str(path.relative_to(ROOT)),compress_type=compression)
    with ZipFile(ZIP) as archive:
        assert archive.testzip() is None
        assert len([x for x in archive.namelist() if x.endswith('.mp4')]) == 80
    print(f'已验证 10 条轨迹、80 段视频、{total_frames} 个视频帧，完整包 {ZIP.stat().st_size/1e6:.1f} MB')


if __name__=='__main__':
    main()
