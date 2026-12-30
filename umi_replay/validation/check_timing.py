"""Offline 100 Hz feedback timing probe. No driver connection or motion."""
import argparse
import time
import numpy as np
from umi_replay.control.controller import DEADLINE_S, ROBOT_RT, guard, motion_feedback, wait_tick
from umi_replay.control.skye import LIFT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--realtime', action='store_true')
    args = parser.parse_args()
    if args.realtime:
        from umi_replay.control.pacing import request_realtime, verify_realtime
        request_realtime()
    raw = ROBOT_RT()
    raw.m_LIFT.m_LIFT_OUT.m_LIFT_FBK_Joint_Pos[0] = LIFT
    target = np.zeros((2, 7))
    timings = np.empty((2500, 3))
    origin = time.monotonic() + .02
    for i in range(len(timings)):
        deadline = origin + i * .010
        wake = wait_tick(deadline)
        rt = motion_feedback(raw)
        read = time.monotonic()
        guard(rt, [0, 0], target, .75)
        timings[i] = wake - deadline, read - wake, time.monotonic() - deadline
    if args.realtime:
        verify_realtime()
    missed = np.sum(timings[:, 2] > DEADLINE_S)
    print('Offline only. Milliseconds for wake delay, feedback copy and total delay')
    for p, row in zip([50, 99, 100], np.percentile(timings*1000, [50, 99, 100], axis=0)):
        print(f'{p}%: {row.round(3)}')
    print(f'Over {1000*DEADLINE_S:g} ms: {missed} of {len(timings)}')
    if missed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
