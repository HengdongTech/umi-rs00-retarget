# UMI → RS00 轨迹重定向

将 TacCap UMI 录制的左右手位姿转换为 RS00 工具目标，在 Gento Skye 上离线求解固定底盘的 17 轴轨迹。这里提供源码、测试和技术文档。**仓库不包含机器人模型、轨迹、录像、设备配置或原始运行日志。**

## 先验证左右手坐标

旧版导出对两手使用相同的轴映射。对于这里的 `mirrored-v1` 数据，在 IK 前将左手工具绕局部 Z 轴转 +90°，右手转 −90°。修正保持参考点位置和指尖前向。已经修正过的目标无需重复处理。

[独立示例](examples/hand_axes/README.md) 只需要 Python 3 和 NumPy。以下测试使用合成矩阵，不加载 SDK 或连接设备。

```bash
python3 -m unittest discover -s examples/hand_axes -v
```

## 代码导航

| 环节 | 入口 | 功能 |
| --- | --- | --- |
| 数据对照 | [audit_axes_034.py](audit_axes_034.py) | 核对原始采集坐标与旧导出 |
| 双手换轴 | [retarget_034_offline.py](retarget_034_offline.py) | 修正第 034 集左右工具方向并离线重算 |
| 全身 IK | [whole_body.py](whole_body.py) · [fixed_base.py](fixed_base.py) | 联合优化升降、腰部两轴、左右臂各七轴 |
| 模型与检查 | [robot_description.py](robot_description.py) · [check_model.py](check_model.py) · [SDK 复核](verify_whole_body_sdk.py) | 构建本地模型，核对姿态、关节限位和几何间距 |
| 时序 | [plan_034.py](plan_034.py) · [repeat_034.py](repeat_034.py) · [openings_034.py](openings_034.py) | 关节轨迹插值、末帧过渡和双爪开度同步 |
| 反馈与执行 | [inspect_034.py](inspect_034.py) · [control_034.py](control_034.py) · [夹爪进程](hands_worker_034.py) | 项目设备专用的状态检查与回放程序 |

## 本地依赖与范围

- 全身求解用到 NumPy、SciPy、Pinocchio 和本地 Skye + RS00 URDF。第 034 集脚本还校验原始数据版本与模型摘要。详见[固定底盘说明](FIXED_BASE.md)、[录制数据结构](gento-neck-replay-10/README.md)和[换轴依据](prepared/skye_rs00/start_1798546946813836310/fisheye_034/README.md)。
- 硬件相关模块依赖现场 Gento SDK、控制器配置、ROS 2 和夹爪驱动。部分测试需要本地设备配置或历史录制。公开版本使用环境变量 `RS00_LEFT_SERIAL`、`RS00_RIGHT_SERIAL` 校验夹爪，缺失或重复时拒绝连接。示例和单元测试不需要真实序列号。
- [历史回放笔记](REPLAY_NOTES.md)和各子目录的文档保留了多次实验与旧版命令。文中标为本地文件的资源未随仓库提供。HTML 预览页需对应的本地媒体或测量数据。
- **控制程序是开发快照。** 当前静止与左臂切换检查沿用 ±1.1°/s，部分保护测试仍以 ±0.5°/s 为基准，两者尚未统一。离线测试不能验证实机使能和制动。请勿将历史命令或这些参数直接用于其他设备。
