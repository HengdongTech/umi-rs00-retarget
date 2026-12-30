"""已停用旧的底盘平移求解入口。"""


def solve(*args, **kwargs):
    raise ValueError('已固定底盘，不能用平移补偿。请使用 umi_replay/kinematics/fixed_base.py 的 17 轴求解。')


if __name__ == '__main__':
    raise SystemExit('此入口已停用。底盘固定，未生成轨迹。')
