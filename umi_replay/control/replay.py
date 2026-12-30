"""Prepare Gento Skye episode 000 offline. Only --execute can issue motion."""
import argparse
from umi_replay.grippers.replay_payload import add_payload_argument, selected_payload, default_payload
import hashlib
import ipaddress
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.optimize import brentq

from umi_replay.control.skye import ROOT, LIFT, SEEDS, arm_params, offline, solve, home_angles

SOURCE = ROOT / 'gento-neck-replay-10/ep_000.npz'
SHA = '6617133211c88a3bc0ba79dde501c058332216e5c9162ce9970af1c070c283bc'
OUTPUT = ROOT / 'prepared'
SPEED = 0.03
PERIOD = 0.010
# /tj/info/joint_feedback, 2026-12-25. This is a single measured
# snapshot, never a command to move from an unknown pose.
SNAPSHOT = np.rad2deg([
    [1.58074617, -1.13428617, -1.17642367, -1.5546304, -.42651629, -.14420569, .30209953],
    [-1.57545233, -1.13328755, 1.17993414, -1.56060922, .42616755, -.14381441, -.30141392],
])
# Stationary SDK readings after the interrupted approach, verified after reset.
STOPPED = np.array([
    [92.769333, -62.485538, -67.178047, -92.178009, -31.770010, -10.586412, 13.778585],
    [-93.556572, -65.934456, 69.004456, -92.837868, 29.183519, -7.555078, -15.673137],
])
FOLDED_SEEDS = [[121, -30, -64, -133, -127, -41, -32],
                [-136, -79, 87, -137, 91, 1, 5]]
# The second stop was near sample 99.47, before sample 100 was reached.
RESUME_INDEX = 99
RESUME_POSE = np.array([
    [125.439163, -29.616581, -66.648552, -130.620255, -117.878540, -31.558413, -21.911587],
    [-131.103790, -77.466324, 87.773651, -124.199577, 79.545021, -7.614301, -30.374018],
])
# Stationary readback after the repeated-frame stop during the Home approach.
FRAME_STOP_POSE = np.array([
    [99.485527, -54.153927, -66.589386, -102.883118, -55.517780, -18.229189, 2.152723],
    [-104.046989, -69.051598, 73.557327, -104.337074, 44.545837, -5.465184, -10.356166],
])
# Read back after the right J1 stop, just before the measured pose reached knot 30.
TRACKING_STOP_POSE = np.array([
    [125.097267, -29.214403, -67.236801, -133.012146, -127.126404, -39.719017, -32.586739],
    [-141.591949, -77.733925, 89.517342, -140.713196, 87.098839, -3.881593, -2.338735],
])
TRACKING_RESUME_INDEX = 30
TRACKING_RESUME_RATE = .75
APPROACH_S = 52.
RESUME_APPROACH_S = 3.
HOLD_S = 1.


def load_targets():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA:
        raise ValueError('Expected the reviewed ep_000.npz. File contents changed.')
    with np.load(SOURCE, allow_pickle=False) as d:
        t = np.r_[d['state_time_s'][0], d['action_target_time_s']]
        state, action = d['base_T_tcp_state_m'], d['base_T_tcp_action_m']
        np.testing.assert_allclose(t, np.arange(263) / 30, atol=1e-9)
        np.testing.assert_allclose(state[1:], action[:-1], atol=1e-10)
        poses = np.concatenate((state[:1], action))
        poses[:, :, :3, 3] *= 1000.
        openings = np.vstack((d['state20'][:1], d['action20']))[:, [9, 19]]
    if not np.isfinite(poses).all() or not ((0 <= openings) & (openings <= 1)).all():
        raise ValueError('Invalid target data')
    return t, poses, openings


def interpolate(t, joints):
    knots = (t - t[0]) / SPEED
    spline = CubicSpline(knots, joints, bc_type='clamped')
    # Include every knot in limit and collision checks, as well as each command.
    ticks = np.linspace(0, knots[-1], int(np.ceil(knots[-1] / PERIOD)) + 1)
    sample = np.union1d(ticks, knots)
    q, v, acc = (spline(sample, n) for n in range(3))
    check_limits(q, v, acc)
    return ticks, spline(ticks), q


def retime_about_one_minute(t, joints, *, rate=1.):
    """Keep the joint path and reduce speed where the joints change fastest."""
    source = t - t[0]
    spline = CubicSpline(source, joints, bc_type='clamped')
    grid = np.linspace(0, source[-1], int(np.ceil(source[-1] / .001)) + 1)
    limits = np.array([arm_params(a)['PNVA'][:7] for a in (0, 1)])
    velocity_stretch = np.abs(spline(grid, 1)).max(axis=(1, 2)) / 6.8
    acceleration_stretch = np.sqrt(
        (np.abs(spline(grid, 2)) / (.07 * limits[:, :, 3])).max(axis=(1, 2)))
    # Smooth the local time stretch ahead of sharp bends, with room for
    # acceleration introduced by changes in the time stretch itself.
    stretch = np.maximum(1., np.maximum(velocity_stretch, acceleration_stretch))
    stretch = gaussian_filter1d(maximum_filter1d(stretch, size=29), sigma=7)
    retimed = cumulative_trapezoid(stretch, grid, initial=0) / rate
    to_source = PchipInterpolator(retimed, grid, extrapolate=False)
    knots = np.empty_like(source)
    knots[0], knots[-1] = 0., retimed[-1]
    # Invert the monotone map so the knot times reproduce the exact targets.
    interior = np.searchsorted(grid, source[1:-1])
    for k, (src, i) in enumerate(zip(source[1:-1], interior), start=1):
        knots[k] = brentq(lambda x: to_source(x) - src, retimed[i-1], retimed[i])
    ticks = np.linspace(0, retimed[-1], int(np.ceil(retimed[-1] / PERIOD)) + 1)
    fine = np.linspace(0, retimed[-1], int(np.ceil(retimed[-1] / .001)) + 1)
    sample = np.unique(np.concatenate((ticks, retimed, knots, fine)))
    u = to_source(sample)
    v = to_source(sample, 1)[:, None, None]
    a = to_source(sample, 2)[:, None, None]
    derivative = spline(u, 1)
    check_limits(spline(u), derivative * v, spline(u, 2) * v**2 + derivative * a,
                 speed_limit=6.85 * rate)
    # Use the same last-command comparison as the streaming guard. Stress
    # continuation beyond the ~117 ms lag observed near the J1 stop.
    lag_s = .150 if rate == TRACKING_RESUME_RATE else .104
    lagged = spline(to_source(np.maximum(sample - lag_s, 0.)))
    previous = spline(to_source(np.maximum(sample - ticks[1], 0.)))
    peak_error = np.max(np.abs(previous - lagged))
    if not peak_error <= .72:
        raise ValueError(f'Retimed path exceeds tracking test budget: {peak_error:.3f} deg')
    np.testing.assert_allclose(spline(to_source(knots)), joints, atol=1e-8, rtol=0)
    print(f'Retimed episode {ticks[-1]:.2f} s, simulated {lag_s*1000:.0f} ms lag error {peak_error:.3f} deg')
    commands = spline(to_source(ticks))
    return ticks, commands, np.concatenate((commands, joints)), knots


def approach(first, start=SNAPSHOT, duration=APPROACH_S):
    """Rest-to-rest transition for this specific configuration only."""
    t = np.arange(round(duration / PERIOD) + 1) * PERIOD
    f = t[:, None, None] / duration
    delta = first - start
    q = start + delta * (10*f**3 - 15*f**4 + 6*f**5)
    v = delta * 30*f**2*(1-f)**2 / duration
    acc = delta * 60*f*(1-f)*(1-2*f) / duration**2
    check_limits(q, v, acc)
    if not np.max(np.abs(v)) <= 4.:
        raise RuntimeError('Transition exceeds 4 degrees/s')
    return t, q


def check_limits(q, v, acc, speed_limit=5.):
    params = [arm_params(a) for a in range(2)]
    limits = np.array([arm['PNVA'][:7] for arm in params])
    margin = np.minimum(limits[:, :, 0] - q, q - limits[:, :, 1]).min()
    # Evaluate SDK BD67 polynomials for the upper/lower J7 bounds at each J6.
    wrist = np.inf
    for a, arm in enumerate(params):
        j6, j7 = q[:, a, 5], q[:, a, 6]
        pp, np_, nn, pn = arm['BOUND']
        upper = np.where(j6 >= 0, np.polyval(pp, j6), np.polyval(np_, j6))
        lower = np.where(j6 >= 0, np.polyval(pn, j6), np.polyval(nn, j6))
        wrist = np.minimum(wrist, np.minimum(upper - j7, j7 - lower).min())
    if not (margin >= 2. and wrist >= 2.):
        raise ValueError(f'Insufficient joint clearance: {margin}, wrist {wrist} degrees')
    if not np.all(np.abs(v) <= speed_limit):
        raise ValueError(f'Plan exceeds {speed_limit} degrees/s')
    if not (np.all(np.abs(v) < limits[:, :, 2] * .10) and
            np.all(np.abs(acc) < limits[:, :, 3] * .10)):
        raise ValueError('Command path exceeds 10% SDK velocity or acceleration bounds')
    print(f'Peak {np.max(np.abs(v)):.2f} deg/s, {np.max(np.abs(acc)):.2f} deg/s², '
          f'minimum joint margin {margin:.2f} deg')


def check_model(q, poses, joints):
    # Keep Pinocchio/Coal and the vendor shared library in separate processes.
    with TemporaryDirectory() as tmp:
        path = f'{tmp}/model_input.npz'
        np.savez(path, samples=q, poses=poses, joints=joints, lift_mm=LIFT)
        subprocess.run([sys.executable, '-m', 'umi_replay.validation.check_model', path], check=True)


def prepare(from_snapshot=False, from_stop=False, resume=False, from_home=False,
            about_one_minute=False, from_frame_stop=False, resume_30=False, expected=None):
    approaches = (from_snapshot, from_stop, resume, from_home, from_frame_stop, resume_30)
    if sum(approaches) > 1:
        raise ValueError('Choose one fixed approach')
    if about_one_minute and not (from_home or from_frame_stop):
        raise ValueError('The retimed episode requires the verified Home or frame-stop start')
    with_approach = any(approaches)
    t, poses, opening = load_targets()
    robot = offline()
    try:
        if robot.get_sdk_version() != '00040701':
            raise RuntimeError('Expected SDK 00040701')
        joints = solve(robot, poses, FOLDED_SEEDS if with_approach else SEEDS)
    finally:
        robot.cleanup()
    # Solve the whole episode first so the redundant joints stay on the
    # same IK branch as the previous run, even when resuming mid-episode.
    if resume or resume_30:
        index = TRACKING_RESUME_INDEX if resume_30 else RESUME_INDEX
        t, poses, opening, joints = (x[index:] for x in (t, poses, opening, joints))
    if about_one_minute or resume_30:
        rate = TRACKING_RESUME_RATE if resume_30 else 1.
        ticks, commands, samples, replay_times = retime_about_one_minute(t, joints, rate=rate)
    else:
        ticks, commands, samples = interpolate(t, joints)
        replay_times = (t - t[0]) / SPEED
    offset = 0.
    stem = 'ep_000'
    if with_approach:
        duration = RESUME_APPROACH_S if resume else APPROACH_S
        if resume_30:
            start = TRACKING_STOP_POSE
            duration = 2.
            stem += '_resume_30'
        elif from_frame_stop:
            start = FRAME_STOP_POSE
            # Quintic peak rate is 1.875 times the displacement divided by time.
            duration = float(np.ceil(1.875 * np.max(np.abs(joints[0] - start)) / 3.7))
            stem += '_from_frame_stop'
        elif from_home:
            start = home_angles()
            stem += '_from_home'
        elif resume:
            start = RESUME_POSE
            stem += '_resume_99'
        elif from_stop:
            start = STOPPED
            stem += '_from_stop'
        else:
            start = SNAPSHOT
            stem += '_from_snapshot'
        print(f'Checking {duration:g} s transition and {HOLD_S:g} s hold')
        lead_t, lead_q = approach(joints[0], start, duration)
        offset = duration + HOLD_S
        hold_t = duration + np.arange(1, round(HOLD_S / PERIOD)) * PERIOD
        ticks = np.concatenate([lead_t, hold_t, ticks + offset])
        hold_q = np.repeat(joints[:1], len(hold_t), axis=0)
        commands = np.concatenate([lead_q, hold_q, commands])
        samples = np.concatenate([lead_q, samples])
    stem += '_retimed' if about_one_minute or resume_30 else '_slow'
    replay_times += offset
    check_model(samples, poses, joints)
    OUTPUT.mkdir(exist_ok=True)
    names = [f'{side}_j{i}_deg' for side in ('left', 'right') for i in range(1, 8)]
    header = ['source_s', 'replay_s', *names, 'left_opening_recorded', 'right_opening_recorded']
    np.savetxt(OUTPUT / f'{stem}.csv',
               np.column_stack((t, replay_times, joints.reshape(len(t), 14), opening)),
               delimiter=',', header=','.join(header), comments='', fmt='%.10f')
    np.savez_compressed(OUTPUT / f'{stem}.npz', source_s=t, replay_s=replay_times,
                        joints_deg=joints, recorded_opening_lr=opening,
                        tick_s=ticks, command_deg=commands, lift_mm=LIFT,
                        rs00_expected=default_payload() if expected is None else expected)
    print(f'{len(t)} poses, {len(ticks)} commands, {ticks[-1]:.3f} s. Arms only.')
    print('Initial left/right joint angles (degrees)\n', commands[0].round(3))
    return poses, joints, ticks, commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group()
    start.add_argument('--from-home', action='store_true',
                       help='include transition from the installed Skye v1 Home keyframe')
    start.add_argument('--from-snapshot', action='store_true',
                       help='include checked 52 s transition from the measured Dec 25 pose')
    start.add_argument('--from-stop', action='store_true',
                       help='start only at the verified Dec 25 16:53 stopped pose')
    start.add_argument('--resume-99', action='store_true',
                       help='only from the second stop posture, return to sample 99 then continue')
    start.add_argument('--from-frame-stop', action='store_true',
                       help='continue from the verified repeated-frame stop before the first target')
    start.add_argument('--resume-30', action='store_true',
                       help='resume the retimed path from the verified J1 stop at reduced speed')
    parser.add_argument('--about-one-minute', action='store_true',
                        help='time the episode for about one minute from Home or the frame stop')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--inspect', type=ipaddress.IPv4Address, metavar='IP',
                      help='request controller ownership and check feedback without motion')
    mode.add_argument('--execute', type=ipaddress.IPv4Address, metavar='IP',
                      help='physical replay from the exact starting pose after operator confirmation')
    add_payload_argument(parser)
    args = parser.parse_args()
    expected = selected_payload(parser, args)
    if args.execute and not sys.stdin.isatty():
        parser.error('Physical replay requires an interactive operator terminal')
    if args.about_one_minute and not (args.from_home or args.from_frame_stop):
        parser.error('--about-one-minute requires --from-home or --from-frame-stop')
    plan = prepare(from_snapshot=args.from_snapshot, from_stop=args.from_stop,
                   resume=args.resume_99, from_home=args.from_home,
                   about_one_minute=args.about_one_minute, from_frame_stop=args.from_frame_stop,
                   resume_30=args.resume_30, expected=expected)
    if not (args.inspect or args.execute):
        print('Offline checks complete. No connection or hardware commands.')
        return
    from umi_replay.control.controller import connected_run
    with_approach = any((args.from_snapshot, args.from_stop, args.resume_99, args.from_home,
                         args.from_frame_stop, args.resume_30))
    connected_run(args.inspect or args.execute, bool(args.execute), *plan, expected=expected,
                  seeds=FOLDED_SEEDS if with_approach else SEEDS)


if __name__ == '__main__':
    main()
