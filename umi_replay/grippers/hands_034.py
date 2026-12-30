"""Private nonblocking link between the 100 Hz Skye loop and its RS00 worker."""
from contextlib import contextmanager
import select
import socket
import struct
import subprocess
import sys
import time
from umi_replay import ROOT

# The child accepts only an index, never arbitrary targets.
STOP, WATCH, PRIME = -3, -2, -1
OFF, STARTING, READY, STOPPED, FAILED = range(5)
COMMAND = struct.Struct('!id')
REPLY = struct.Struct('!iddd')
TIMEOUT = .080


class Link:
    def __init__(self, sock, execute):
        self.sock = sock
        self.execute = execute
        self.sock.setblocking(False)
        self.last = 0.
        self.state = None
        self.actual = None
        self.active = self.stopping = False

    def receive(self):
        while True:
            try:
                data = self.sock.recv(128)
            except BlockingIOError:
                return
            if not data or len(data) != REPLY.size:
                raise RuntimeError('夹爪进程失联')
            state,stamp,left,right = REPLY.unpack(data)
            if (state not in (OFF,STARTING,READY,STOPPED) or not self.last <= stamp <= time.monotonic()
                    or not (0 <= left <= 1 and 0 <= right <= 1)):
                raise RuntimeError('夹爪联锁异常，请查看夹爪日志')
            self.last,self.state,self.actual = stamp,state,(left,right)
            if state == STOPPED:
                return

    def send(self, i):
        msg = COMMAND.pack(i, time.monotonic())
        if self.sock.send(msg) != len(msg):
            raise RuntimeError('夹爪通信未完成')

    def wait_off(self, startup=False):
        # No pending targets are allowed while waiting for the operator.
        if not startup:
            self.receive()
            self.send(WATCH)
        if not select.select([self.sock],[],[],15. if startup else .3)[0]:
            raise RuntimeError('等待双爪空闲反馈超时')
        self.receive()
        if self.state != OFF or time.monotonic()-self.last > TIMEOUT:
            raise RuntimeError('两只夹爪未确认空闲')
        return self.actual

    def pulse(self,i):
        if self.stopping or (i != WATCH and not self.execute):
            raise RuntimeError('禁止夹爪使能')
        self.receive()
        if time.monotonic()-self.last > TIMEOUT:
            raise RuntimeError('夹爪心跳超时')
        if i == WATCH:
            if self.active or self.state != OFF:
                raise RuntimeError('双爪必须未使能')
        elif i == PRIME:
            self.active = True
            if self.state not in (OFF,STARTING,READY):
                raise RuntimeError('夹爪准备异常')
        elif not self.active or self.state != READY:
            raise RuntimeError('夹爪未就绪')
        self.send(i)
        return self.state == READY

    def request_stop(self):
        if not self.stopping:
            self.stopping = True
            try:
                self.send(STOP)
            except OSError:
                # EOF is also a stop condition in the child.
                self.sock.close()

    def finish(self):
        self.request_stop()
        end = time.monotonic()+3.
        while time.monotonic()<end and self.sock.fileno() >= 0:
            if select.select([self.sock],[],[],.05)[0]:
                self.receive()
                if self.state == STOPPED:
                    self.active = False
                    return
        raise RuntimeError('未收到双爪禁用回读，立即核实夹爪独立急停')


@contextmanager
def session(execute):
    left,right = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with left,right:
        cmd = ['bash',str(ROOT/'umi_replay/grippers/hands_034_env.bash'),
               '-m', 'umi_replay.grippers.hands_worker_034',str(right.fileno()),
               'operator' if execute else 'inspect']
        worker = subprocess.Popen(cmd,pass_fds=(right.fileno(),),stdin=subprocess.DEVNULL,
                                  start_new_session=True)
        right.close()
        link = Link(left,execute)
        try:
            link.wait_off(startup=True)
            yield link
        finally:
            had_error = sys.exc_info()[0] is not None
            try:
                if not link.stopping or link.active:
                    link.finish()
            except (RuntimeError,OSError):
                if link.active:
                    print('双爪停止状态未确认，请立即核实，必要时使用夹爪独立急停。',file=sys.stderr)
                if not had_error:
                    raise
            finally:
                left.close()
                try:
                    rc = worker.wait(timeout=9.)
                except subprocess.TimeoutExpired:
                    raise RuntimeError('夹爪进程未正常退出，请现场确认设备状态')
                if rc and not had_error:
                    raise RuntimeError('夹爪子进程异常结束，请检查上方记录')
