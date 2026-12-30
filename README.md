# UMI → RS00 轨迹重定向

将 TacCap UMI 录制的左右手位姿转换为 RS00 工具目标，在 Gento Skye 上离线求解固定底盘的 17 轴轨迹。这里提供源码、测试、模型和离线轨迹。录像、原始真机日志、设备序列号和现场配置留在本地。

## Python 目录与命令

从项目根目录运行模块。原来的脚本参数保持不变。例如，查看第 034 集控制程序的帮助可用 `python3 -B -m umi_replay.control.control_034 --help`。控制模块依赖本机 SDK。

| 目录 | 内容 |
| --- | --- |
| [control](umi_replay/control/) | SDK 接口、[第 034 集预检](umi_replay/control/inspect_034.py)与[回放控制](umi_replay/control/control_034.py) |
| [planning](umi_replay/planning/) | 起点快照、过渡与轨迹定时 |
| [kinematics](umi_replay/kinematics/) | 左右手坐标修正、机器人模型与全身逆解 |
| [grippers](umi_replay/grippers/) | RS00 开度、负载及 ROS 进程 |
| [validation](umi_replay/validation/) | 轨迹、网格、动力学与时序检查 |
| [diagnostics](umi_replay/diagnostics/) | 坐标核对、反馈与停机分析 |
| [visualization](umi_replay/visualization/) | 预览、渲染与相机对照 |
| [tests](tests/) | 单元测试和离线回归测试 |

## 先验证左右手坐标

旧版导出对两手使用相同的轴映射。对于这里的 `mirrored-v1` 数据，在 IK 前将左手工具绕局部 Z 轴转 +90°，右手转 −90°。修正保持参考点位置和指尖前向。已经修正过的目标无需重复处理。

[独立示例](examples/hand_axes/README.md) 只需要 Python 3 和 NumPy。以下测试使用合成矩阵，不加载 SDK 或连接设备。

```bash
python3 -m unittest discover -s examples/hand_axes -v
```

## 下载后核对轨迹和模型

| 文件 | 如何使用 |
| --- | --- |
| [10 集笛卡尔目标](gento-neck-replay-10/README.md) · [逐集索引](gento-neck-replay-10/summary.csv) | 每集提供 CSV 和 NPZ，保留原导出坐标约定，未做分侧换轴。 |
| [Skye v2.0 + RS00](models/skye_gripper/README.md) · [URDF](models/skye_gripper/skye_replay.urdf) | 用 `models/skye_gripper/source` 解析网格。另有原平行夹爪对照版。 |
| [034 换轴后 IK](prepared/skye_rs00/start_1798546946813836310/fisheye_034/mirrored_v1_offline_034.npz) | 282 组双手目标与关节解。升降用米，16 个旋转轴用弧度。 |
| [034 首次过渡](prepared/skye_rs00/corrected_034/timed_034.npz) · [末帧重播](prepared/skye_rs00/repeat_034/timed_034.npz) · [双爪开度](prepared/skye_rs00/repeat_034/openings_034.csv) | 两条计划的正片相同，过渡起点不同。100 Hz，升降用毫米，角度用度。双爪开度对应末帧重播的时间轴。 |

第 034 集的 IK 和定时计划已修正左右手方向，**不要二次换轴**。所有计划仅供离线分析。未收录旧模型的历史计划或停机恢复轨迹。

在仓库根目录用 Python 3.10+ 和 NumPy 检查 10 集数据、网格引用以及修正前后的关节和夹爪目标。此检查无需 SDK、现场起点快照或硬件。

```bash
python3 -m unittest -v tests.test_public_assets
```

数据来源和修改说明见[轨迹说明](gento-neck-replay-10/README.md)和[模型说明](models/skye_gripper/README.md)。上游数据集的许可仅对应其数据，不覆盖其他来源的模型。

## 代码导航

| 环节 | 入口 | 功能 |
| --- | --- | --- |
| 数据对照 | [audit_axes_034.py](umi_replay/diagnostics/audit_axes_034.py) | 核对原始采集坐标与旧导出 |
| 双手换轴 | [retarget_034_offline.py](umi_replay/kinematics/retarget_034_offline.py) | 修正第 034 集左右工具方向并离线重算 |
| 全身 IK | [whole_body.py](umi_replay/kinematics/whole_body.py) · [fixed_base.py](umi_replay/kinematics/fixed_base.py) | 联合优化升降、腰部两轴、左右臂各七轴 |
| 模型与检查 | [robot_description.py](umi_replay/kinematics/robot_description.py) · [check_model.py](umi_replay/validation/check_model.py) · [SDK 复核](umi_replay/validation/verify_whole_body_sdk.py) | 构建本地模型，核对姿态、关节限位和几何间距 |
| 时序 | [plan_034.py](umi_replay/planning/plan_034.py) · [repeat_034.py](umi_replay/planning/repeat_034.py) · [openings_034.py](umi_replay/grippers/openings_034.py) | 关节轨迹插值、末帧过渡和双爪开度同步 |
| 反馈与执行 | [inspect_034.py](umi_replay/control/inspect_034.py) · [control_034.py](umi_replay/control/control_034.py) · [夹爪进程](umi_replay/grippers/hands_worker_034.py) | 项目设备专用的状态检查与回放程序 |

## 本地依赖与范围

- 全身求解用到 NumPy、SciPy、Pinocchio 和本地 Skye + RS00 URDF。第 034 集脚本还校验原始数据版本与模型摘要。详见[固定底盘说明](FIXED_BASE.md)、[录制数据结构](gento-neck-replay-10/README.md)和[换轴依据](prepared/skye_rs00/start_1798546946813836310/fisheye_034/README.md)。
- 硬件相关模块依赖现场 Gento SDK、控制器配置、ROS 2 和夹爪驱动。部分测试需要本地设备配置或历史录制。公开版本使用环境变量 `RS00_LEFT_SERIAL`、`RS00_RIGHT_SERIAL` 校验夹爪，缺失或重复时拒绝连接。示例和单元测试不需要真实序列号。
- [历史回放笔记](REPLAY_NOTES.md)和各子目录的文档保留了多次实验与旧版命令。文中标为本地文件的资源以本页下载清单为准。HTML 预览页需对应的本地媒体或测量数据。
- **控制程序是开发快照。** 当前静止与左臂切换检查沿用 ±1.1°/s，部分保护测试仍以 ±0.5°/s 为基准，两者尚未统一。离线测试不能验证实机使能和制动。请勿将历史命令或这些参数直接用于其他设备。
