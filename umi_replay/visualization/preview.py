"""第 000 集历史姿态与新模型指心 finger_tcp 的几何对照，附原头部相机录像。"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from umi_replay.validation.check_model import JointLayout, URDF, pin
from umi_replay.kinematics.fixed_base import check_base
from umi_replay.visualization.preview_034 import font, history_notice
from umi_replay import ROOT

CAMERA = ROOT / 'gento-neck-replay-10/videos/ep_000/head_left.mp4'
OUT = ROOT / 'prepared'
INK = (63, 45, 27)
GRAY = (129, 111, 91)
LIGHT = (234, 229, 222)
COLORS = [(156, 129, 0), (55, 97, 215)]  # BGR
AA = cv2.LINE_AA


def label(img, x, y, text, size=.55, color=INK, width=1):
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, width, AA)


def paths(joints, lift):
    """Compute geometry only, retaining the original, possibly out-of-range J1."""
    joints = np.asarray(joints)
    if (joints.ndim != 3 or joints.shape[1:] != (2,7) or not len(joints)
            or not np.isfinite(joints).all() or not np.isfinite(float(lift))):
        raise ValueError('历史计划必须包含有限的升降位置和双臂角度')
    model = pin.buildModelFromUrdf(str(URDF))
    d = model.createData()
    layout = JointLayout(model)
    q = layout.open_q()
    q[layout.moving[0]] = float(lift) / 1000
    ids = [[model.getFrameId(f'Link{n}_{s}') for n in (1, 3, 4, 7)] + [tip]
           for s, tip in zip('LR', layout.tips, strict=True)]
    frames = []
    for row in joints:
        q[layout.arms] = np.radians(row).ravel()
        pin.framesForwardKinematics(model, d, q)
        frames.append([[d.oMf[i].translation.copy() for i in arm] for arm in ids])
    return np.array(frames)


def draw_view(img, points, k, y0, title, spacing):
    label(img, 50, y0, title, .56, GRAY)
    for x in range(75, 790, spacing):
        cv2.line(img, (x, y0+18), (x, y0+340), LIGHT, 1)
    for y in range(y0+28, y0+341, spacing):
        cv2.line(img, (55, y), (796, y), LIGHT, 1)
    cv2.line(img, tuple(points[k, 0, 0]), tuple(points[k, 1, 0]), GRAY, 12, AA)
    for a, color in enumerate(COLORS):
        cv2.polylines(img, [points[:, a, -1].copy()], False,
                      tuple(int(175+.30*c) for c in color), 3, AA)
        cv2.polylines(img, [points[:k+1, a, -1].copy()], False, color, 3, AA)
        arm = points[k, a]
        cv2.polylines(img, [arm[:4]], False, color, 10, AA)
        cv2.line(img, tuple(arm[3]), tuple(arm[4]), color, 4, AA)
        for p in arm[[0, 2, 3]]:
            cv2.circle(img, tuple(p), 9, color, -1, AA)
            cv2.circle(img, tuple(p), 4, (255, 255, 255), -1, AA)
        cv2.circle(img, tuple(arm[-1]), 8, color, -1, AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for start in ('from-snapshot', 'from-stop', 'from-home', 'resume-99'):
        modes.add_argument('--' + start, dest='start', action='store_const', const=start)
    parser.add_argument('--output-dir', type=Path, default=OUT/'geometry')
    args = parser.parse_args()
    entry = args.start
    stem = 'ep_000' + ('_' + entry.replace('-', '_') if entry else '')
    stem += {'from-home':'_retimed','resume-99':'_slow'}.get(entry,'')
    args.output_dir.mkdir(exist_ok=True, parents=True)
    output = args.output_dir / f'{stem}_tcp_geometry.mp4'
    if output.exists():
        raise FileExistsError(f'几何预览已存在 {output}。请用 --output-dir 指定其他输出目录。')
    with np.load(OUT / f'{stem}.npz') as plan:
        check_base(plan)
        opening = plan['recorded_opening_lr']
        source, replay = plan['source_s'], plan['replay_s']
        speed = (source[-1] - source[0]) / (replay[-1] - replay[0])
        lead = round(replay[0] * 30 * speed)
        lead_times = np.linspace(0, replay[0], lead, endpoint=False)
        joints = plan['joints_deg']
        if lead:
            ids = np.searchsorted(plan['tick_s'], lead_times)
            joints = np.concatenate([plan['command_deg'][ids], joints])
            replay = np.r_[lead_times, replay]
        xyz = paths(joints, plan['lift_mm'])
    notice = history_notice(joints[:, 0, 0])
    print(f'{notice}。仅供几何对照。输出文件 {output}')
    top = np.rint([362, 426] - xyz[..., [1, 0]] * 450).astype(np.int32)
    if entry:
        top = np.rint([362, 426] - xyz[..., [1, 0]] * 320).astype(np.int32)
    rear = np.rint([344, 1326] - xyz[..., [1, 2]] * 540).astype(np.int32)
    # The camera has no observation for the final action. Leave that frame
    # without a camera image instead of presenting a fabricated final observation.
    overlay = (f'[1:v]trim=start_frame={round(source[0]*30)},scale=544:408,setpts=PTS-STARTPTS+{lead/30}/TB[cam];'
               '[0:v][cam]overlay=844:142:eof_action=pass')
    cmd = ['ffmpeg', '-loglevel', 'error', '-n', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
           '-s', '1440x900', '-r', '30', '-i', '-', '-i', str(CAMERA),
           '-filter_complex', overlay,
           '-an', '-c:v', 'libx264', '-threads', '4', '-preset', 'veryfast', '-crf', '18',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(output)]
    base = Image.new('RGB', (1440, 900), (250, 250, 250))
    canvas = ImageDraw.Draw(base)
    canvas.text((844, 744), '历史姿态仅供几何对照，夹爪模型保持全开', fill=(176,62,22),
                font=font(21,True),anchor='lm')
    canvas.text((50, 850), notice, fill=(176,62,22),font=font(20,True),anchor='lm')
    canvas.text((50, 878), '指心 finger_tcp 沿 arm_tcp 的 +Z 偏移，沿用旧 EEF 方向，未经实测标定', fill=GRAY[::-1],
                font=font(18),anchor='lm')
    base = cv2.cvtColor(np.asarray(base), cv2.COLOR_RGB2BGR)
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        for k in range(len(replay)):
            j = k - lead
            img = base.copy()
            label(img, 48, 57, 'Gento Skye   /   000', 1.02, INK, 2)
            label(img, 480, 51, 'LEFT', .65, COLORS[0], 2)
            label(img, 582, 51, 'RIGHT', .65, COLORS[1], 2)
            label(img, 844, 51, 'OFFLINE    /    SOURCE SPEED', .70, INK, 2)
            cv2.line(img, (49, 83), (1390, 83), LIGHT, 2)
            draw_view(img, top, k, 119, 'TOP VIEW     /     forward is up     /     10 cm grid', 32 if entry else 45)
            draw_view(img, rear, k, 493, 'REAR VIEW     /     height above base     /     10 cm grid', 54)
            label(img, 844, 119, 'RECORDED HEAD CAMERA    /    LEFT', .56, GRAY)
            label(img, 925, 350, 'Approach to first pose' if j < 0 else 'Final target only', .75, GRAY)
            label(img, 844, 602, 'RECORDED OPENING    /    saved only', .56, GRAY)
            for a, color in enumerate(COLORS):
                if j < 0:
                    break
                y = 645 + 45*a
                label(img, 844, y, ['L', 'R'][a], .58, color, 2)
                cv2.rectangle(img, (880, y-13), (1290, y), LIGHT, -1)
                cv2.rectangle(img, (880, y-13), (880+int(410*opening[j, a]), y), color, -1)
                label(img, 1324, y, f'{100*opening[j, a]:.0f}%', .57, color, 2)
            label(img, 844, 800, f'Arm plan  {replay[k]:6.2f} s' if j < 0 else f'Source  {source[j]:5.2f} s      Arm plan  {replay[k]:6.2f} s', .67, INK, 2)
            cv2.line(img, (845, 852), (1388, 852), LIGHT, 6)
            cv2.line(img, (845, 852), (845+int(543*k/(len(replay)-1)), 852), INK, 6)
            encoder.stdin.write(img.tobytes())
    if encoder.returncode:
        raise RuntimeError('Preview encoding failed')


if __name__ == '__main__':
    main()
