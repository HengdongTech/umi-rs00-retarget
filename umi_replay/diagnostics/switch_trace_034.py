"""Bounded numeric storage for 034 state changes. Decode only after streaming."""
from math import ceil

import numpy as np


_ARM_FIELDS = ('fb_pos', 'fb_vel', 'cmd_pos', 'input_pos',
               'fb_sensor', 'fb_ext_torque', 'fb_gravity_torque')
_ARM = np.dtype([(key, 'f8', 7) for key in _ARM_FIELDS] + [('present', '?', len(_ARM_FIELDS))])
_ROW = np.dtype([
    ('gid', 'i8'), ('enable', '?'), ('stamp', 'f8'), ('elapsed', 'f8'),
    ('serial', 'i8'), ('pdo', 'i8', 3), ('states', 'i8', (5, 3)),
    ('arms', _ARM, 2), ('head', 'f8', 2), ('body', 'f8', 8), ('lift', 'f8', 2),
    # The in-memory test drive supplies these extra diagnostic channels.
    ('has_user', '?'), ('types', 'i8', 4), ('channels', 'f8', (4, 8)),
])


class SwitchTrace:
    """One entry per observed switch tick, including the sample that trips a guard."""

    def __init__(self, groups, period, timeout, ready, confirm):
        # Each group enters and leaves position mode once. Allow two boundary
        # ticks per switch for the first observation and settling quantization.
        enter = ceil((timeout + ready + confirm) / period) + 2
        leave = ceil((timeout + confirm) / period) + 2
        self.rows = np.empty(groups * (enter + leave) * 2 + 3, dtype=_ROW)
        self.rows.view(np.uint8).fill(0)  # Touch the pages before the first switch.
        self.count = 0

    def __len__(self):
        return self.count

    def record(self, gid, enable, stamp, elapsed, rt):
        if self.count >= len(self.rows):
            raise RuntimeError('Switch feedback trace capacity exceeded')
        row = self.rows[self.count]
        row['gid'], row['enable'] = gid, enable
        row['stamp'], row['elapsed'] = stamp, elapsed
        row['serial'], row['pdo'] = rt['frame_serial'], rt['pdo_state']
        left, right = rt['arms']
        head, body, lift = rt['head'], rt['body'], rt['lift']
        states = row['states']
        for j, part in enumerate((left, right, head, body, lift)):
            state = part['state']
            states[j] = state['cur'], state['cmd'], state['err']
        arms = row['arms']
        for j, part in enumerate((left, right)):
            fb, arm = part['fb'], arms[j]
            present = arm['present']
            for k, key in enumerate(_ARM_FIELDS):
                if key in fb:
                    arm[key] = fb[key]
                    present[k] = True
        row['head'] = head['fb_pos']
        row['body'] = (*body['fb_vel'], *body['unused'], *body['fb_pos'])
        row['lift'] = (*lift['unused'], *lift['fb_pos'])
        user = rt.get('system_user_fbk')
        if user is not None:
            row['has_user'] = True
            row['types'], row['channels'] = user['types'], user['chn']
        self.count += 1

    def __iter__(self):
        """Restore the original switch_frames tuples for Log.save()."""
        for row in self.rows[:self.count]:
            states = [dict(cur=cur, cmd=cmd, err=err)
                      for cur, cmd, err in row['states'].tolist()]
            arms = []
            for i, arm in enumerate(row['arms']):
                fb = {name: arm[name].tolist() for name, present in
                      zip(_ARM_FIELDS, arm['present']) if present}
                arms.append(dict(state=states[i], fb=fb))
            body, lift = row['body'].tolist(), row['lift'].tolist()
            rt = dict(frame_serial=int(row['serial']), pdo_state=row['pdo'].tolist(),
                      arms=arms, head=dict(state=states[2], fb_pos=row['head'].tolist()),
                      body=dict(state=states[3], fb_vel=body[:2], unused=body[2:6], fb_pos=body[6:]),
                      lift=dict(state=states[4], unused=lift[:1], fb_pos=lift[1:]))
            if row['has_user']:
                rt['system_user_fbk'] = dict(types=row['types'].tolist(), chn=row['channels'].tolist())
            yield int(row['gid']), bool(row['enable']), float(row['stamp']), float(row['elapsed']), rt
