"""Optional Linux RealtimeKit scheduling for the 100 Hz replay thread only."""
import os
import resource
import threading


def request_realtime():
    import dbus

    bus = dbus.SystemBus()
    name = 'org.freedesktop.RealtimeKit1'
    obj = bus.get_object(name, '/org/freedesktop/RealtimeKit1')
    props = dbus.Interface(obj, 'org.freedesktop.DBus.Properties')
    cap = int(props.Get(name, 'RTTimeUSecMax'))
    if cap != 200000:
        raise RuntimeError(f'Unexpected continuous CPU time limit: {cap} us')
    # RealtimeKit requires a finite bound on uninterrupted RT use. The
    # loop blocks on sleep every 10 ms. Do not raise any existing limit.
    soft, hard = resource.getrlimit(resource.RLIMIT_RTTIME)
    if any(x != resource.RLIM_INFINITY and x < cap for x in (soft, hard)):
        raise RuntimeError('Existing RT runtime limit below tested value')
    resource.setrlimit(resource.RLIMIT_RTTIME, (cap, cap))
    dbus.Interface(obj, name).MakeThreadRealtime(
        dbus.UInt64(threading.get_native_id()), dbus.UInt32(1))
    verify_realtime()
    print('RealtimeKit: replay thread SCHED_RR priority 1', flush=True)


def verify_realtime():
    policy = os.sched_getscheduler(0) & ~os.SCHED_RESET_ON_FORK
    if policy != os.SCHED_RR or os.sched_getparam(0).sched_priority != 1:
        raise RuntimeError('Realtime scheduling unavailable for replay thread')
