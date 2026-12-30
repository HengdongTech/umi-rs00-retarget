"""ROS2 child. Only the site-confirmed 034 repeat may request PRIME over its inherited fd."""
import csv
import secrets
import socket
import sys
import time

from umi_replay.grippers.hands_034 import (ROOT, WATCH, PRIME, STOP, OFF, STARTING, READY, STOPPED, FAILED,
                       COMMAND, REPLY, TIMEOUT)
from umi_replay.grippers.read_hands_034 import reader, SIDES
from umi_replay.grippers.openings_034 import schedule


def trigger(opening):
    if not 0. <= opening <= 1.:
        raise ValueError('开度越界')
    return 1. - float(opening)


class Writers:
    """One node, four private writers. Never advertise to the Apex/VR namespace."""
    def __init__(self, node, namespace):
        from std_msgs.msg import Bool,Float32
        from rclpy.qos import QoSProfile,ReliabilityPolicy
        self.node = node
        self.targets,self.gates = [],[]
        self.gate = (Bool(data=False),Bool(data=True))
        self.message = Float32
        qos = QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
        for suffix in ('L','R'):
            root = '/'+namespace+'/control/'
            self.gates.append(node.create_publisher(Bool,root+'enable'+suffix,qos))
            self.targets.append(node.create_publisher(Float32,root+'gripperValue'+suffix,qos))

    def check(self):
        for i,side in enumerate(SIDES):
            for writer in (self.gates[i],self.targets[i]):
                topic = writer.topic_name
                pub = self.node.get_publishers_info_by_topic(topic)
                sub = self.node.get_subscriptions_info_by_topic(topic)
                if (len(pub)!=1 or len(sub)!=1 or writer.get_subscription_count()!=1
                        or pub[0].node_name!=self.node.get_name() or pub[0].node_namespace!='/'
                        or sub[0].node_name!='follower_sensors' or sub[0].node_namespace!='/taccap/'+side):
                    raise RuntimeError('ROS 夹爪控制端缺失或存在重复端点 '+topic)

    def publish(self, pair):
        values = tuple(trigger(x) for x in pair)
        for gate in self.gates:
            gate.publish(self.gate[1])
        for writer,x in zip(self.targets,values,strict=True):
            writer.publish(self.message(data=x))

    def release(self):
        for gate in self.gates:
            gate.publish(self.gate[0])


class Sequence:
    """Motor enable, bumpless start, open under idle-body supervision, then follow ticks."""
    def __init__(self, commands):
        self.commands = commands
        self.phase = OFF
        self.index = WATCH
        self.beat = None
        self.ramp = self.settled = None
        self.was_enabled = [False,False]

    def accept(self, i, stamp, now, permit):
        if not 0 <= now-stamp <= TIMEOUT or (self.beat is not None and stamp <= self.beat):
            raise RuntimeError('无效机身心跳')
        if i == WATCH and self.phase == OFF:
            self.beat = stamp
            return
        if not permit:
            raise RuntimeError('本次仅允许检查')
        if i == PRIME and self.index in (WATCH, PRIME):
            if self.phase == OFF:
                self.phase = STARTING
                self.begin = now
                self.start = None
        elif (self.phase != READY or not 0 <= i < len(self.commands)
              or not (i == self.index+1 or i == self.index == len(self.commands)-1)):
            raise RuntimeError(f'开度时间索引异常 {self.index} -> {i}')
        self.index,self.beat = i,stamp

    def target(self, sample, now):
        actual = tuple(row[0] for row in sample)
        enabled = [bool(row[1]) for row in sample]
        if self.phase == OFF:
            if any(enabled) or any(abs(row[2])>.2 for row in sample):
                raise RuntimeError('预检期间夹爪已使能或未静止')
            return None
        if not 0 <= now-self.beat <= TIMEOUT:
            raise RuntimeError('机身心跳超时')
        if any(a and not b for a,b in zip(self.was_enabled,enabled)):
            raise RuntimeError('夹爪意外失能')
        self.was_enabled = enabled
        if self.phase == STARTING:
            if self.start is None:
                if any(enabled) or any(abs(row[2])>.2 for row in sample):
                    raise RuntimeError('预开时双爪应静止且未使能')
                self.start = actual
            if self.ramp is None and all(enabled):
                self.ramp = now
            if self.ramp is None:
                if now-self.begin > 2.:
                    raise RuntimeError('未确认两侧夹爪使能')
                result = self.start
            else:
                u = min(1.,(now-self.ramp)/5.)
                w = min(1.,u**3*(10.-15.*u+6.*u*u))
                result = tuple(x+(1.-x)*w for x in self.start)
                if u == 1. and min(actual)>=.97 and all(abs(s[2]) < .2 for s in sample):
                    if self.settled is None:
                        self.settled = now
                    if now-self.settled >= .30:
                        self.phase = READY
                else:
                    self.settled = None
                if self.phase != READY and now-self.ramp > 6.5:
                    raise RuntimeError('双爪未确认张开并停稳')
        else:
            result = self.commands[max(0,self.index)]
        if any(abs(a-b) > .07 for a,b in zip(actual,result,strict=True)):
            raise RuntimeError(f'夹爪开度未跟随 {actual} / {result}')
        if self.phase == READY and (self.index<=0 or self.index==len(self.commands)-1) and min(actual)<.97:
            raise RuntimeError('机身切换模式时夹爪未保持张开')
        return result


def release(t,writers,arming):
    # Keep sending false, including during a possibly pending serial enable.
    start = time.monotonic()
    # Initial enable is serialized in the driver. Leave the false gates live
    # throughout the enable timeout if either side was still starting.
    earliest = start + (2. if arming else .4)
    settled = None
    next_send = start
    while time.monotonic()-start < 2.5:
        if time.monotonic() >= next_send:
            writers.release()
            next_send = time.monotonic()+.02
        try:
            t.spin()
            sample = t.sample()
        except (ValueError, RuntimeError):
            settled = None
            continue
        if any(s[1] for s in sample):
            settled = None
        elif settled is None:
            settled = time.monotonic()
        elif time.monotonic()-settled >= .4 and time.monotonic() >= earliest:
            return sample
    raise RuntimeError('未确认两侧电机禁用，请立即使用独立停止装置核查')


def reply(sock,phase,sample):
    sock.send(REPLY.pack(phase,time.monotonic(),sample[0][0],sample[1][0]))


def follow(sock,t,writers,seq,rows):
    sock.setblocking(False)
    sample = t.ready()
    seq.target(sample,time.monotonic())
    if writers:
        writers.check()
    reply(sock,OFF,sample)
    graph_due = send_due = 0.
    previous = None
    while True:
        t.spin()
        now = time.monotonic()
        pending = False
        if seq.phase != OFF and now-seq.beat > TIMEOUT:
            raise RuntimeError('回放心跳中断')
        while True:
            try:
                packet = sock.recv(128)
            except BlockingIOError:
                break
            if not packet:
                return
            i,stamp = COMMAND.unpack(packet)
            if i == STOP:
                return
            seq.accept(i,stamp,time.monotonic(),writers is not None)
            pending = True
        if now >= graph_due:
            if writers:
                writers.check()
            t.graph()
            graph_due = now+.20
        sample = t.sample()
        target = seq.target(sample,time.monotonic())
        if target is not None and now >= send_due:
            if previous is not None and any(abs(x-y)>.025 for x,y in zip(previous,target)):
                raise RuntimeError('双爪指令步长异常')
            writers.publish(target)
            rows.append((time.monotonic(),seq.index,*target,*sample[0],*sample[1]))
            previous = target
            send_due = now+.018
        if pending:
            reply(sock,seq.phase,sample)


def run(sock,permit):
    commands = schedule()
    namespace = 'umi034_'+secrets.token_hex(8) if permit else None
    rows = []
    seq = Sequence(commands)
    with reader(namespace) as t:
        writers = Writers(t.node,namespace) if permit else None
        try:
            follow(sock,t,writers,seq,rows)
        except BaseException:
            try:
                reply(sock,FAILED,[(0.,),(0.,)])
            except OSError:
                pass
            raise
        finally:
            try:
                if seq.phase != OFF:
                    sample = release(t,writers,seq.phase == STARTING)
                    print('双爪电机均已回读禁用',flush=True)
                elif sys.exc_info()[0] is not None:
                    # Failed before authorization, no active inputs to release.
                    sample = None
                else:
                    sample = t.sample()
                    if any(r[1] for r in sample):
                        raise RuntimeError('夹爪被外部使能')
                try:
                    if sample is not None:
                        reply(sock,STOPPED,sample)
                except OSError:
                    pass
            finally:
                if rows:
                    path = ROOT/'runs'/f'HANDS_034_{time.time_ns()}.csv'
                    with path.open('x') as f:
                        log = csv.writer(f)
                        log.writerow('monotonic_s tick cmd_L cmd_R actual_L enabled_L velocity_L torque_L actual_R enabled_R velocity_R torque_R'.split())
                        log.writerows(rows)
                    print('夹爪记录',path,flush=True)


if __name__ == '__main__':
    if len(sys.argv)!=3 or sys.argv[2] not in ('inspect','operator'):
        raise SystemExit('仅由 umi_replay/control/control_034.py 调用')
    with socket.socket(fileno=int(sys.argv[1])) as sock:
        if sock.family != socket.AF_UNIX or sock.type != socket.SOCK_SEQPACKET:
            raise RuntimeError('无效父进程接口')
        run(sock,sys.argv[2]=='operator')
