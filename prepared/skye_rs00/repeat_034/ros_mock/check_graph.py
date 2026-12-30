"""Loopback to private dummy subscribers only. No serial drivers or SDK link."""
import os
import secrets
import sys
import time
from pathlib import Path

if os.environ.get('ROS_LOCALHOST_ONLY') != '1':
    raise SystemExit('Use umi_replay/grippers/hands_034_env.bash')
os.environ['ROS_DOMAIN_ID']='87'
import rclpy
from std_msgs.msg import Bool,Float32
from rclpy.qos import QoSProfile,ReliabilityPolicy
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from umi_replay.grippers.hands_worker_034 import Writers, schedule

commands=schedule()
rclpy.init(args=[])
node=rclpy.create_node('rs00_replay_watch')
ns='umi034_mock_'+secrets.token_hex(16)
qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
writers=Writers(node,ns)
sides=[]
readback=[{},{}]
for i,side in enumerate(('left','right')):
    n=rclpy.create_node('follower_sensors',namespace='/taccap/'+side)
    for kind,key in [(Bool,'enable'),(Float32,'gripperValue')]:
        def capture(j,key):
            return lambda message: readback[j].update({key:message.data})
        n.create_subscription(kind,'/'+ns+'/control/'+key+'LR'[i],capture(i,key),qos)
    sides.append(n)

def pump():
    for n in sides:
        for _ in range(2):
            rclpy.spin_once(n,timeout_sec=.005)

try:
    for _ in range(25):
        pump()
    writers.check()
    for index in range(0,len(commands),2):
        writers.publish(commands[index])
        pump()
        for i in range(2):
            assert readback[i]['enable'] is True and abs(1.-readback[i]['gripperValue']-commands[index,i]) < 1e-6
    writers.release()
    pump()
    assert all(not d['enable'] for d in readback)
    print('PASS. Localhost domain 87. Four private dummy subscriptions, 8668 paired synthetic targets and both releases.')
finally:
    for n in [*sides,node]:
        n.destroy_node()
    rclpy.shutdown()
