"""所有回放入口共用的 RS00 参数与反馈校验，无硬件依赖。"""
import hashlib
import json
from pathlib import Path

import numpy as np
from umi_replay import ROOT

PROFILE = ROOT / 'rs00_open.json'
PROFILE_SHA256 = 'b1ddf037ad64f377080e7443d0ea54cea8f3727f149ff6b6bb1d09e69c0c801d'


def bundled_profile():
    """锁定官方全开空载模型及已审阅的端面惯量近似，避免误用其他安装。"""
    raw = PROFILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PROFILE_SHA256:
        raise ValueError('RS00 共用配置已改变，请重新核对模型和安装。')
    return json.loads(raw)


def default_payload():
    return validate_tools(bundled_profile())


def stable_payload(before, after):
    return (before.shape == (2, 10) and np.array_equal(after, before) and
            np.isfinite(after).all() and np.all(after[:, 0] > 0))


def reference(path):
    if path is None:
        raise ValueError('请指定 RS00 负载文件。')
    return validate_reference(json.loads(Path(path).read_text()))


def validate_reference(info):
    """只接受固定版本的项目配置或独立的安装数据，拒绝历史回读。"""
    if not isinstance(info, dict):
        raise ValueError('请提供左右 RS00 的负载参数 JSON 对象。')
    if "profile" in info:
        if info != bundled_profile():
            raise ValueError("负载配置与项目内置的 RS00 版本不一致。")
        return validate_tools(info)
    if info.get('source') == 'open gripper model with adapter' or 'full_model' in info:
        raise ValueError('所选文件是 RS00 模型配置，只能用于对照。请使用本机已核验的负载数据。')
    if ('tool_dyna' in info or 'submitted_parameters' in info or
            info.get('installation_calibration_verified') is False):
        raise ValueError('所选文件是回读或运行记录，请使用本机已核验的负载数据。')

    return validate_tools(info)


def validate_tools(info):
    if info.get('robot') != 'V3.0_M6SC-696-V4.0' or info.get('mount') != 'RS00':
        raise ValueError('请核对 robot 机型和 mount 夹爪型号。')
    if 'left_tool' not in info or 'right_tool' not in info:
        raise ValueError('负载参数必须同时包含 left_tool 和 right_tool。')
    try:
        data = np.asarray([info['left_tool'], info['right_tool']], dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError('左右负载参数各需要 10 个数值。') from error
    if not stable_payload(data, data):
        raise ValueError('左右负载参数各需要 10 个有限数值，质量必须大于零。')
    for r in data:
        # 先检查端面原点的惯量，再移到质心检查。
        inertia = r[[4,5,6,5,7,8,6,8,9]].reshape(3,3)
        center = r[1:4] / 1000.
        central = inertia - r[0] * ((center @ center)*np.eye(3) - np.outer(center, center))
        for tensor in (inertia, central):
            axes = np.linalg.eigvalsh(tensor)
            if axes[0] <= 0 or axes[2] > axes[0] + axes[1]:
                raise ValueError('负载惯量未通过端面和质心处的物理检查。')
    return data


def require_payload(expected, static, internal):
    if not stable_payload(expected, expected) or not stable_payload(static, static):
        raise RuntimeError('No verified tool mass on one or both arms')
    if not np.allclose(static, expected, rtol=1e-5, atol=1.e-6):
        raise RuntimeError('Controller tool dynamics differ from the selected RS00 profile')
    # 内部反馈只提供质量、质心和三个对角惯量。
    if (internal.shape != (2, 7) or not np.isfinite(internal).all()
            or not np.allclose(internal, expected[:, [0,1,2,3,4,7,9]], rtol=1e-5, atol=1.e-6)):
        raise RuntimeError('Internal payload feedback disagrees with the selected RS00 profile')


def add_payload_argument(parser):
    parser.add_argument('--calibration', type=Path, help='负载 JSON，默认使用共用 RS00 全开空载参数')


def selected_payload(parser, args):
    try:
        expected = reference(args.calibration) if args.calibration else default_payload()
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print('负载来源', args.calibration or 'RS00 全开空载模型（含相机和转接件）',
          '左右质量 kg', expected[:, 0])
    return expected
