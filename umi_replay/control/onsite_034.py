"""Local terminal for the supervised 034 trial. No motion without local input."""
import argparse
import json
from pathlib import Path
import select
import signal
import sys
import time

from umi_replay.control import control_034 as trial
from umi_replay.grippers.replay_payload import bundled_profile
from umi_replay.kinematics.robot_description import require_rs00_plan
from umi_replay.control.skye import ROOT


def field(prompt):
    print(prompt, flush=True)
    if not select.select([sys.stdin], [], [], 180.)[0]:
        raise RuntimeError('现场输入超时，已取消。')
    reply = sys.stdin.readline().strip()
    if not reply:
        raise RuntimeError('空白输入，已取消。')
    return reply


def row(text):
    values = [float(x) for x in text.replace('，', ' ').replace(',', ' ').split()]
    if len(values) != 10:
        raise ValueError('每侧应有 10 个参数。')
    return values


def onsite_reference():
    print('Gento Skye  •  034 低速试跑  •  尚未连接机器人\n'
          '请核对本机左右 RS00 全开空载、相机和转接件与所选配置一致。\n'
          '共用模型每侧 0.965 kg，尚未做本机安装标定。\n'
          '留空回车可取消。输入数据后还需通过预检和现场启动确认。')
    source = field('输入 R 使用共用 RS00 模型，输入 M 手动录入，或输入负载 JSON 路径。')
    if source.upper() == 'R':
        info = bundled_profile()
    elif source.upper() == 'M':
        print('按 SDK 法兰端面坐标系录入，每侧一行，可用空格或逗号分隔。\n'
              '质量 (kg)，质心 X Y Z (mm)，关于端面原点的惯量 '
              'Ixx Ixy Ixz Iyy Iyz Izz (kg·m²)。')
        info = dict(robot='V3.0_M6SC-696-V4.0', mount='RS00',
                    left_tool=row(field('左侧 10 项')), right_tool=row(field('右侧 10 项')))
    else:
        try:
            info = json.loads(Path(source).expanduser().read_text())
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise ValueError(f'无法读取负载 JSON。{error}') from error
    expected = trial.validate_reference(info)
    # 记录选用的配置，不能把模型标成实机标定。
    label = info.get('profile') or info.get('calibration_id')
    label = label.strip() if isinstance(label, str) else None
    return label or None, expected


def interrupted(signum, frame):
    raise KeyboardInterrupt('Terminal closed or interrupted')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', required=True)
    parser.parse_args()
    # All input methods select dynamics for the same legacy motion plan.
    require_rs00_plan()
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        raise RuntimeError('需要现场交互终端。')
    signal.signal(signal.SIGHUP, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGQUIT, interrupted)
    while True:
        try:
            identity, expected = onsite_reference()
            break
        except ValueError as error:
            print('未连接机器人。', error, '请重新选择或留空取消。', flush=True)
    q, ix, plan = trial.verified_commands()
    trial.assert_plan(q)
    print('所选左右负载参数', expected, flush=True)
    print('开始预检。请保持终端打开，约 30 秒后查看结果。', flush=True)
    # 审计日志仅记录本次使用的参数。
    audit = ROOT/'runs'/f'onsite_034_{time.time_ns()}.json'
    with audit.open('x') as f:
        json.dump(dict(operator_reference=identity, submitted_parameters=expected.tolist(),
                       plan_sha256=trial.COMMAND_HASH), f, ensure_ascii=False, indent=2)
    trial.connected(q, ix, plan, execute=True, expected=expected)


if __name__ == '__main__':
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print('流程中止。请确认设备已停止。', error, file=sys.stderr, flush=True)
        time.sleep(6.)
        raise SystemExit(2)
    time.sleep(3.)
