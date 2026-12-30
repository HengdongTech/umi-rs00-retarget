"""Capture the stationary Skye pose for offline planning. No mode or parameter writes."""
import time

import numpy as np

from umi_replay.control import controller
from umi_replay.control.inspect_034 import IDLE, check_idle, guard
from umi_replay.grippers.rs00_payload import BASE, identify, link, save, timestamp
from umi_replay.validation.simulate_034 import NAMES
from umi_replay.kinematics.robot_description import verify_v2_034_meshes, V2_034_MODEL_SHA256
from umi_replay.grippers.replay_payload import default_payload
from umi_replay.control.control_034 import ENTRY_TOL, check_tool_frames
from umi_replay.planning import snapshot_034 as snapshot


def capture():
    verify_v2_034_meshes()
    robot = link()
    try:
        identify(robot)
        check_tool_frames(robot)
        rt = controller.feedback(robot)
        start = np.array([*rt['lift']['fb_pos'], *rt['body']['fb_pos'],
                          *(x for arm in rt['arms'] for x in arm['fb']['fb_pos'])])
        print('测得 17 轴', start, '头部', rt['head']['fb_pos'], flush=True)
        serial = rt['frame_serial']
        for _ in range(2):
            guard(rt, IDLE, start, ENTRY_TOL, from_snapshot=True)
            static = check_idle(robot, start, from_snapshot=True)
            if not np.allclose(static, default_payload(), atol=1.e-6, rtol=1.e-5):
                raise RuntimeError(f'RS00 负载回读不同 {static}')
            check_tool_frames(robot)
            rt = controller.feedback(robot, serial)
            serial = rt['frame_serial']
        guard(rt, IDLE, start, ENTRY_TOL, from_snapshot=True)
        path = BASE/f'stationary_034_{time.time_ns()}.json'
        save(path, dict(utc=timestamp(), model_sha256=V2_034_MODEL_SHA256,
                        axes=NAMES, units=['mm']+['deg']*16, measured=start.tolist(),
                        head_deg=rt['head']['fb_pos'], head_target_deg=snapshot.HEAD_DEG,
                        frame=serial, tool_dyna=static.tolist()))
        print(path, '未使能，未发送位置或写入配置。')
    finally:
        robot.unlink()
        robot.cleanup()


if __name__ == '__main__':
    capture()
