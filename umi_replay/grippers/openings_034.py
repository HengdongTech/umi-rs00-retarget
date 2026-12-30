"""Normalized RS00 openings on the pinned 034 repeat clock. No device access."""
import numpy as np

from umi_replay.planning import corrected_034 as original
from umi_replay.planning import repeat_034 as repeat
HASH = "be20e77d7821c82e59e0451c1cf74390352e23574312aaa467424280b4b8c4ee"


def schedule():
    """Left/right columns, 0 closed and 1 open. Knots are in 10 ms arm cycles."""
    with np.load(repeat.PATH,allow_pickle=False) as f:
        q, ix, values = f['command_mm_deg'], f['knot_indices'], f['recorded_opening_lr']
        q.setflags(write=False)
        repeat.assert_path(q)
        repeat.check_targets(ix, f['poses_m'])
        np.testing.assert_array_equal(f['time_s'], np.arange(len(q))*.01)
        np.testing.assert_array_equal(f['revision'], repeat.REVISION)
        _, plan = original.inputs()
        np.testing.assert_array_equal(values, plan['recorded_opening_lr'])
        np.testing.assert_array_equal(f['source_s'], plan['source_s'])
    if values.shape != (282,2) or not np.all((values>=0) & (values<=1)):
        raise ValueError('Invalid gripper targets')
    targets = np.ones((len(q),2))
    first, last = ix[0], ix[-1]
    ticks = np.arange(first,last+1)
    for j in range(2):
        targets[first:last+1,j] = np.interp(ticks, ix, values[:,j])
    u = np.linspace(0.,1.,101)[:,None]
    smooth = u**3*(10. - 15.*u + 6.*u**2)
    targets[first-100:first] = 1. + (values[0]-1.)*smooth[:-1]
    targets[last+1:] = values[-1]+(1.-values[-1])*smooth[1:]
    np.testing.assert_array_equal(targets[ix], values)
    np.testing.assert_array_equal(targets[[0,-1]], np.ones((2,2)))
    if not np.all(np.abs(np.diff(targets,axis=0)) <= .004):
        raise ValueError('Unexpected gripper target step')
    if original.digest(targets) != HASH:
        raise ValueError("双爪开度与核对过的第 034 集不符")
    targets.setflags(write=False)
    return targets


if __name__ == '__main__':
    openings = schedule()
    path = repeat.OUT/'openings_034.csv'
    np.savetxt(path,np.column_stack([np.arange(len(openings))*.01,openings]),delimiter=',',
               header='plan_s,left_opening,right_opening',comments='',fmt=['%.2f','%.10f','%.10f'])
    print(path,len(openings),original.digest(openings))
    print('Minimum opening L/R',openings.min(0),'at',openings.argmin(0)*.01,'s')
