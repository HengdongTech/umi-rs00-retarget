"""固定底盘离线求解。可调整升降、腰部两轴、双臂各七轴。"""
import numpy as np
from scipy.interpolate import CubicSpline


# 项目内有原录像且已有固定底盘计划的章节。其余回合由批处理单独报告。
CHAPTERS = (0, 34, 68, 102, 170, 204, 238, 272)


def require_fixed(data):
    """拒绝含底盘补偿的旧文件，不允许丢弃平移后继续回放。"""
    q = np.asarray(data['q_si'])
    if q.ndim != 2 or q.shape[1] != 17 or not len(q) or not np.isfinite(q).all():
        raise ValueError('轨迹必须是有限的 N×17 数组')
    check_base(data)
    return q


def check_base(data):
    """旧数据可以带零值占位，但不能含平移、偏航或底盘控制字段。"""
    if 'virtual_base' in data and np.any(data['virtual_base']):
        raise ValueError('禁止使用虚拟底盘轨迹')
    for key in ('base_xy_m', 'base_yaw_rad', 'base_xy', 'base_yaw'):
        if key in data and np.any(np.asarray(data[key]) != 0):
            raise ValueError('底盘必须保持零位移、零转角')
    if any(k in data for k in ('wheel_cmd', 'wheel_velocity', 'base_twist')):
        raise ValueError('禁止轮组或底盘命令')


def residual(kin, poses, q):
    from umi_replay.kinematics import whole_body as wb
    if q.shape != (len(poses), 17) or wb.DOF != 17 or not np.isfinite(q).all():
        raise ValueError('只接受固定底盘的 17 轴解')
    err, _ = kin.linearize(q, poses)
    mm = np.linalg.norm(err[:, :, :3], axis=2).max() * 1000
    deg = np.degrees(np.linalg.norm(err[:, :, 3:], axis=2)).max()
    return float(mm), float(deg)


def candidates(kin, poses, seed, exhaustive=False):
    """所有尝试都保持原世界系目标。仅使用旧关节姿态作为数值初值。"""
    from umi_replay.kinematics import whole_body as wb
    if wb.DOF != 17 or seed.shape != (len(poses), 17):
        raise ValueError('初值必须为 17 轴')
    n = len(poses)
    bounds = wb.bounds(n, True)
    weights = wb.WEIGHTS
    polish = [(10,.0004,.007,.00002), (10,.0001,.0001,0.),
              (10,.00001,.000001,0.), (8,1e-6,1e-8,0.)]
    yield 'warm', wb.optimize(kin, poses, seed, *bounds, weights, polish, .25)
    # 在稀疏节点上筛选不同肩、腰和升降初值，再对原始全部目标细化。
    ids = np.unique(np.r_[0:n:10, n-1])
    coarse = poses[ids]
    schedule = [(15,.002,.008,.00015), (10,.0003,.0001,1e-6), (8,.00001,1e-7,0.)]
    variants = []
    for j, (h, pitch, yaw, left, right) in enumerate([
            (.55,-1,0,0,0), (.78,-4,16,0,1), (.20,-15,8,1,1),
            (.76,-3,-18,1,0), (.43,-33,-10,0,1), (.83,-2,0,1,1)]):
        ref = wb.seed(1)
        ref[:3] = [h, np.radians(pitch), np.radians(yaw)]
        if left:
            ref[3:10] = np.radians([-75,-60,80,-100,110,12,6])
        if right:
            ref[10:] = np.radians([-82,-55,80,-95,76,22,-31])
        q = wb.optimize(kin, coarse, ref, *wb.bounds(len(ids),True), weights, schedule, .35)
        mm, deg = residual(kin, coarse, q)
        variants.append((max(mm,10*deg), j, q))
    for score, j, coarse_q in sorted(variants)[:(4 if exhaustive else 2)]:
        if score > 15 and not exhaustive:
            continue
        ref = CubicSpline(ids,coarse_q,axis=0)(np.arange(n))
        yield f'seed{j}', wb.optimize(kin, poses, ref, *bounds, weights, polish, .25)


def solve_fixed(kin, poses, seed, exhaustive=True):
    """返回固定底盘的位姿候选，未达到精度时不返回关节序列。"""
    mm, deg = residual(kin, poses, seed)
    if (mm < .05 and deg < .005 and
            np.all((seed >= kin.layout.lower) & (seed <= kin.layout.upper))):
        return seed
    best = (mm, deg)
    for _, q in candidates(kin, poses, seed, exhaustive):
        mm, deg = residual(kin, poses, q)
        if mm < .05 and deg < .005:
            return q
        if max(mm, deg*10) < max(best[0], best[1]*10):
            best = (mm, deg)
    raise ValueError(f'固定底盘求解未达标，最佳位置误差 {best[0]:.5f} mm，姿态误差 {best[1]:.5f}°')
