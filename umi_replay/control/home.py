"""Return only the arms from the verified second stop to Skye v1 Home."""
import argparse
from umi_replay.grippers.replay_payload import add_payload_argument, selected_payload
import ipaddress
import sys

import numpy as np

from umi_replay.control.replay import RESUME_POSE, approach, check_model
from umi_replay.control.skye import offline, forward_tcp, home_angles

def prepare_home():
    goal = home_angles()
    print('Home joint angles (degrees)\n', goal.round(3))
    duration = float(np.ceil(1.875 * np.max(np.abs(goal - RESUME_POSE)) / 3.0))
    ticks, commands = approach(goal, RESUME_POSE, duration)
    checkpoints = commands[np.unique(np.r_[0:len(commands):25, len(commands)-1])]
    robot = offline()
    try:
        if robot.get_sdk_version() != '00040701':
            raise RuntimeError('Unexpected SDK version')
        poses = forward_tcp(robot, checkpoints)
    finally:
        robot.cleanup()
    check_model(commands, poses, checkpoints)
    xyz = poses[:, :, :3, 3]
    print('Sampled left/right TCP min and max XYZ (mm)\n', xyz.min(0).round(1), xyz.max(0).round(1))
    print(f'Home transition {duration:.1f} s')
    return poses, checkpoints, ticks, commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--inspect', type=ipaddress.IPv4Address)
    modes.add_argument('--execute', type=ipaddress.IPv4Address)
    add_payload_argument(parser)
    args = parser.parse_args()
    expected = selected_payload(parser, args)
    if args.execute and not sys.stdin.isatty():
        parser.error('Physical motion requires an interactive terminal')
    plan = prepare_home()
    if args.execute or args.inspect:
        from umi_replay.control.controller import connected_run
        connected_run(args.execute or args.inspect, bool(args.execute), *plan, expected=expected,
                      seeds=None, operation='HOME')
    else:
        print('Offline only. No robot connection.')


if __name__ == '__main__':
    main()
