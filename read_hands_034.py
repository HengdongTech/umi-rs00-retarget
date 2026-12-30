"""Isolated ROS2 feedback for the two RS00s. Standalone mode never creates command writers."""
import math
import os
from pathlib import Path
import signal
import subprocess
import time
from contextlib import contextmanager
from functools import partial

SIDES = ('left', 'right')
# Site-specific identifiers are intentionally omitted from the public snapshot.
SERIAL = (os.getenv('RS00_LEFT_SERIAL'), os.getenv('RS00_RIGHT_SERIAL'))
TRAVEL = (1.170746, 1.175733)  # live calibrated shafts, 2026-12-29
DRIVER = '/home/nvidia/taccap_ws/install/taccap_follower_sensors/lib/taccap_follower_sensors/publish_sensors'


def check_ports():
    if not all(sn and sn.strip() == sn for sn in SERIAL) or SERIAL[0] == SERIAL[1]:
        raise RuntimeError('缺少独立核对的左右 RS00 设备序列号，或序列号重复')
    config = Path('/etc/apex/tool/generated/current/runtime.env').read_text().splitlines()
    if [s for s in config if s.startswith('APEX_TOOL_TYPE=')] != ['APEX_TOOL_TYPE=none']:
        raise RuntimeError('Apex Tool 配置不是 none')
    ports = [Path('/dev/xense', side, 'mcu').resolve(strict=True) for side in SIDES]
    if len(set(ports)) != 2 or not all(p.is_char_device() for p in ports):
        raise RuntimeError('两侧 USB 串口缺失或重复')
    r = subprocess.run(['fuser', *ports], capture_output=True)
    if r.returncode != 1 or r.stdout or r.stderr:
        raise RuntimeError(f'夹爪串口占用或无法检查 {r.stdout!r} {r.stderr!r}')


@contextmanager
def reader(namespace=None):
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    if (os.getenv('ROS_DOMAIN_ID') != '86' or os.getenv('ROS_LOCALHOST_ONLY') != '1' or
            os.getenv('RMW_IMPLEMENTATION') != 'rmw_cyclonedds_cpp' or 'CYCLONEDDS_URI' in os.environ):
        raise RuntimeError('夹爪程序必须使用隔离的本机 ROS 环境')
    check_ports()
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('rs00_replay_watch', use_global_arguments=False)
    child = None
    try:
        telemetry = Telemetry(node)
        params = ['side:=both','wrist:=false','tactile:=false','inference:=false','mcu_hz:=50',
                  'control:=false','skye_teleop:=' + ('true' if namespace else 'false')]
        if namespace:
            if not namespace.startswith('umi034_') or not namespace.isidentifier():
                raise ValueError('无效夹爪命名空间')
            params.append('apex_namespace:='+namespace)
        child = subprocess.Popen([DRIVER, '--ros-args', *[a for p in params for a in ('-p',p)]],
                                 start_new_session=True,stdin=subprocess.DEVNULL)
        telemetry.child = child
        yield telemetry
    finally:
        if child is not None and child.poll() is None:
            child.send_signal(signal.SIGINT)
            child.wait(timeout=5)
        node.destroy_node()
        rclpy.shutdown()


class Telemetry:
    def __init__(self,node):
        import rclpy
        from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
        from diagnostic_msgs.msg import DiagnosticArray
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float64
        self.node = node
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(node)
        self.info = [None,None]
        self.status = [None,None]
        self.motor = [None,None]
        self.opening = [None,None]
        self.count = [0,0]
        sensor = QoSProfile(depth=2,reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.topics = {}
        for i, side in enumerate(SIDES):
            for suffix, kind, cb, qos in [('info',DiagnosticArray,self.identity,latched),
                                         ('motor/status',DiagnosticArray,self.state,sensor),
                                         ('motor/joint_state',JointState,self.joint,sensor),
                                         ('motor/opening',Float64,self.extent,sensor)]:
                topic = f'/taccap/{side}/{suffix}'
                self.topics[topic] = side
                node.create_subscription(kind,topic,partial(cb,i),qos)

    def spin(self,timeout=.002):
        if self.child.poll() is not None:
            raise RuntimeError('夹爪驱动意外退出')
        self.executor.spin_once(timeout_sec=timeout)

    def identity(self,i,msg):
        d, = msg.status
        values = {p.key:p.value for p in d.values}
        if (d.hardware_id != SERIAL[i] or values['serial'] != SERIAL[i] or values['side'] != SIDES[i]
                or d.level != b'\0' or values['calibration_valid'] != '1'
                or float(values['min_open_rad']) != 0.
                or values["model"] != "RS00" or values["reverse"] != str(1-i)
                or not math.isclose(float(values["max_open_rad"]),TRAVEL[i],abs_tol=2.e-6)):
            raise RuntimeError(f'{SIDES[i]} 标定或序列号不符 {values}')
        if self.info[i] is not None and self.info[i] != values:
            raise RuntimeError('夹爪信息变化')
        self.info[i] = values

    @staticmethod
    def stamp(msg):
        stamp = msg.header.stamp
        return stamp.sec + stamp.nanosec*1e-9

    def state(self,i,msg):
        d, = msg.status
        v = {p.key:int(p.value) for p in d.values}
        if d.hardware_id != SERIAL[i] or d.level != b'\0' or v['status'] not in (0,1) or v['fault_code'] or not v['monitor_version'] or (v['monitor_flags'] & 5) != 1:
            raise RuntimeError(f'{SIDES[i]} 夹爪状态异常 {d.message} {v}')
        self.status[i] = (self.stamp(msg),v)
        self.count[i] += 1

    def extent(self,i,msg):
        if not 0. <= msg.data <= 1.:
            raise RuntimeError('无效开度')
        self.opening[i] = (time.monotonic(),msg.data)

    def joint(self,i,msg):
        pos, = msg.position
        vel, = msg.velocity
        torque, = msg.effort
        if not all(math.isfinite(x) for x in (pos,vel,torque)):
            raise RuntimeError('无效电机反馈')
        self.motor[i] = (self.stamp(msg),pos,vel,torque)

    def sample(self):
        if not all(self.info+self.status+self.motor+self.opening):
            raise RuntimeError('夹爪反馈不完整')
        wall,mono = time.time(),time.monotonic()
        out = []
        for i in range(2):
            stamp,flags = self.status[i]
            tj,q,v,tau = self.motor[i]
            to,opening = self.opening[i]
            if (not -.01 < wall-stamp < .100 or not -.01 < wall-tj < .100
                    or not 0 <= mono-to < .100 or abs(stamp-tj) > .05):
                raise RuntimeError(f'{SIDES[i]} 夹爪反馈超时')
            shaft = (-q if int(self.info[i]['reverse']) else q)/float(self.info[i]['max_open_rad'])
            if not -.03 <= shaft <= 1.03 or abs(shaft-opening) > .05:
                raise RuntimeError(f'{SIDES[i]} 轴角与标定开度不符 {shaft} {opening}')
            out.append((opening,flags['enabled'],v,tau))
        return out

    def graph(self):
        for topic,side in self.topics.items():
            pubs = self.node.get_publishers_info_by_topic(topic)
            if (len(pubs)!=1 or pubs[0].node_name!='follower_sensors'
                    or pubs[0].node_namespace!='/taccap/'+side):
                raise RuntimeError('夹爪反馈来源不符 '+topic)

    def ready(self):
        end = time.monotonic()+10
        while time.monotonic()<end:
            self.spin()
            if all(self.info) and min(self.count) >= 25:
                self.graph()
                reading = self.sample()
                for i,s in enumerate(reading):
                    print(SIDES[i],SERIAL[i],'RS00，标定行程',TRAVEL[i],f'rad，实测开度 {s[0]:.2%}，使能 {s[1]}，当前故障 0',flush=True)
                return reading
        raise RuntimeError(f'等待夹爪标定或反馈超时 {self.count} {self.info}')


if __name__ == '__main__':
    with reader() as t:
        t.ready()
        end = time.monotonic()+2.
        while time.monotonic()<end:
            t.spin()
            t.sample()
        print('只读夹爪反馈', t.count,t.sample())
