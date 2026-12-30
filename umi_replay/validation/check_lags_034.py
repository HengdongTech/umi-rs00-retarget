"""Simulate delays from a full command stream, independently of the idle transition."""
import argparse
import numpy as np
from umi_replay.planning import corrected_034 as corrected
from umi_replay.planning import repeat_034 as repeat
from umi_replay.planning import snapshot_034 as snapshot


def estimate(from_end=False):
    from umi_replay.validation.simulate_034 import delayed
    file = 'WHOLE_034_1798553680892500387.npz' if from_end else 'WHOLE_034_1798550177671050567.npz'
    with np.load(snapshot.ROOT/'runs'/file, allow_pickle=False) as last:
        command, actual = last['target'], last['actual']
        if from_end:
            # The trajectory finished and held. The later switch to idle faulted.
            command.setflags(write=False)
            corrected.assert_path(command)
            if (last['last_phase'] != 'idle waist' or last['submitted_s'].shape != (len(command),4)
                    or not np.isfinite(last['submitted_s']).all() or actual.shape != command.shape):
                raise ValueError('Incomplete corrected command stream')
        elif not last['complete'] or corrected.digest(command) != snapshot.HASH:
            raise ValueError('Unexpected prior session')
        if not np.isfinite(actual).all() or not (np.abs(np.diff(last['read_s'])-.01)<.005).all():
            raise ValueError('Unexpected feedback')
    candidates = np.arange(0,301,5)
    wire = command.astype('f').astype(float)
    costs = np.array([np.mean((actual-delayed(wire,np.full(17,t)))**2,axis=0) for t in candidates])
    return candidates[costs.argmin(0)]


def main():
    import subprocess
    import sys
    import tempfile
    from pathlib import Path
    from umi_replay.validation.simulate_034 import delayed, SCALE, TRACK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-end', action='store_true')
    args = parser.parse_args()
    profile = repeat if args.from_end else corrected
    with np.load(profile.PATH, allow_pickle=False) as data:
        q = data['command_mm_deg']
        q.setflags(write=False)
        profile.assert_path(q)
    lag = estimate(args.from_end)
    pred = delayed(q.astype('f').astype(float), lag)
    err = abs(pred[1:]-q[:-1]).max(0)
    print('Estimated delays ms, lift, waist and arms',lag,flush=True)
    print('Approximate peak deviations mm/deg',err,flush=True)
    if not np.all(err < TRACK):
        raise ValueError('Predicted tracking error violation')
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)/'estimated_feedback.npz'
        np.savez(path,q_si=pred/SCALE)
        subprocess.run([sys.executable,'-B','-m', 'umi_replay.validation.verify_whole_body_mesh',
                        '--dense','--transition','--snapshot-head',str(path)],check=True)


if __name__ == '__main__':
    main()
