# UMI mirrored-v1 双手坐标轴修正

用于 TacCap UMI 旧导出中双手统一采用 `[Y, Z, X]` 的 RS00 目标。原导出保留了指尖前向，却将夹爪开合轴转了 90°。在 IK 前对工具局部坐标系做一次修正，保留参考点位置、前向和齐次矩阵末行。

| 手 | RS00 的三个轴在原始 UMI 坐标系中的表示 | 相对旧导出绕工具局部 Z 轴 |
| --- | --- | --- |
| 左 | Z, −Y, X | +90° |
| 右 | −Z, Y, X | −90° |

该转换不修改法兰安装角或夹爪开度。请勿对原始 UMI 旋转矩阵、其他导出约定或已修正的数据再次应用。

## 离线使用

`mirrored_v1.py` 提取自第 034 集的 `umi_replay/planning/corrected_034.py`，与 `umi_replay/kinematics/retarget_034_offline.py` 的分侧换轴等价。输入为左手在前的浮点数组，形状为 `(N, 2, 4, 4)`。只依赖 NumPy。

```python
import numpy as np
from mirrored_v1 import corrected_poses

with np.load("gento-neck-replay-10/ep_034.npz", allow_pickle=False) as data:
    old = np.concatenate((data["base_T_tcp_state_m"][:1], data["base_T_tcp_action_m"]))
targets = corrected_poses(old)
```

## 验证

在本目录运行 `python3 -m unittest -v`。另可安装 PyArrow，使用本地原始数据分片与旧导出核对 281 帧观测和 281 帧动作。核对脚本沿用第 034 集分片的文件摘要和索引检查，不依赖 SDK 或机器人。

```bash
python3 audit_axes_034.py /path/to/gento-neck-replay-10 /path/to/data/chunk-000/file-000.parquet
```

本目录只处理离线坐标转换。原始录制、机器人模型和控制程序均未包含。
