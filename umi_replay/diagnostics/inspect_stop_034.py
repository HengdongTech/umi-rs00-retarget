"""Read Skye group and drive status after a stop. No mode changes or commands."""
import time
import numpy as np
from umi_replay.control import controller
from umi_replay.grippers.rs00_payload import BASE, identify, link, save, timestamp


def capture():
    robot = link()
    try:
        identify(robot)
        utc = timestamp()
        rows = []
        last = None
        for i in range(101):
            if i:
                time.sleep(.01)
            feedback = controller.feedback(robot,last)
            last = feedback['frame_serial']
            rows.append(feedback)
        codes = [robot.get_servo_error_codes(i) for i in range(5)]
        states = [[item['state'] for item in (*rt['arms'],rt['head'],rt['body'],rt['lift'])]
                  for rt in rows]
        names = ['left','right','head','waist','lift']
        for name, state, info in zip(names,states[-1],codes):
            print(name, state, 'query rc',info[0],info[1].splitlines())
        print('All sampled states constant',all(s==states[0] for s in states))
        print('frame range',rows[0]['frame_serial'],last)
        print('L2 range', np.min([r['arms'][0]['fb']['fb_pos'][1] for r in rows]),
              np.max([r['arms'][0]['fb']['fb_pos'][1] for r in rows]))
        path=BASE/f'post_stop_034_{time.time_ns()}.json'
        save(path,dict(utc=utc,group_order=names,drives=codes,frames=rows))
        print(path)
    finally:
        robot.unlink()
        robot.cleanup()


if __name__ == '__main__':
    capture()
