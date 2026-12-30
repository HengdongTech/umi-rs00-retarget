# Gento Skye v2.0 搭载千觉 RS00

[项目 URDF](skye_replay.urdf) · [网格与上游文件](source/) · [平行夹爪对照版](skye_parallel.urdf)

![Skye v2.0 全身及左右 RS00 腕部](rs00_assembly.png)

## 如何加载

项目使用 `skye_replay.urdf`，网格搜索目录为本目录下的 `source/`。如需独立 ZIP，可在备有配套 SDK 配置的环境里从项目根目录运行 `python3 -m umi_replay.kinematics.robot_description --archive` 生成。ZIP 含 103 个 STL，解压后将 `Gento_Skye_v2_RS00.urdf` 与 `meshes/` 放在同一层。Pinocchio 加载独立版几何时，向 `buildGeomFromUrdf` 传入 `package_dirs=[解压目录的绝对路径]`。两版模型仅网格路径格式不同。

## 来源与许可

机身及手臂来自项目使用的 Gento Skye V2.0 模型包，参见 [Gento 仿真资源](https://docs.gentorobotics.ai/zh-CN/resources/downloads/)。该包内未附单独的再分发许可声明。RS00 组件的 [MIT 许可](source/taccap_slave_rs00_description/LICENSE)与[第三方声明](source/taccap_slave_rs00_description/NOTICE.md)仅适用于相应组件。装配和限位修改见下文。

## 装配约定

- 使用用户提供的 `/home/nvidia/Downloads/Gento Skye urdf(gripper).rar` 中的[整机文件](source/Gento%20Skye%20urdf/urdf/Gento%20Skye%20urdf.urdf)。原始文件保持不变。[生成程序](../../umi_replay/kinematics/robot_description.py)把两侧肩部相对腰部的安装高度统一为 433.5 毫米，左肩首轴按指定 SDK 设置为 ±170°。缺失的右侧 TCP 网格沿用同包整机副本。
- 每侧从 `TCP_Link` 起卸下原平行夹爪、支架和配套腕部相机，换成千觉原厂各自的左右模型，包含转接件、电机、相机和旋转手指。标准模型的 `arm_tcp_L/R` 分别与 `TCP_Link_L/R` 重合，腕部已含 95 毫米。转接件在此处绕 Z 轴旋转 180°，模型自身包含 12 毫米厚度。
- `finger_tcp_L/R` 与各侧 `taccap_eef_link` 重合，取千觉定义的闭合指尖前端中心。相对 `arm_tcp` 平移 (−34.85, 0, 221.25775) 毫米，绕 Z 轴旋转 180°。此坐标固定，夹爪全开时指尖实际位置随转角改变。详见[千觉坐标定义](source/taccap_slave_rs00_description/docs/TACCAP_FLANGE_FRAMES-zh.md)。[平行夹爪版](PARALLEL.md)的 169.25 毫米偏移只用于原装平行夹爪。
- 每个 RS00 的右指为主动关节，左指按 −1 倍跟随。全开时两指依次为左 −0.50474922、右 +0.50474922 弧度。所有回放检查按全开空载处理，夹爪开合目标保存在轨迹中。程序不控制夹爪、底盘、头部。
- 几何来自本机 [XTac-UMI-Description v0.4.1](source/taccap_slave_rs00_description/UPSTREAM.txt) 的 [RS00 发布模型](source/taccap_slave_rs00_description/NOTICE.md)。项目负载参考（本地文件）引用 v0.4.2。已从装配后的 URDF 复算并比对两侧 `full_model`，含相机与转接件每侧 0.965 kg。控制器对照值沿用该文件顶层的惯量近似，Ixy 和 Iyz 为零。模型参数和控制器配置都不能代替本机安装核验。

## 修正版现场试跑

第 034 集换轴修正版从 2026 年 12 月 29 日 21:56 的实测姿态起步。以原目标的局部 Z 轴为准，左手转 +90°，右手转 −90°。该变化只用于录制数据的坐标转换。底盘和头部固定，双爪空载全开，运动组为左右臂、腰部和升降。

请在运动范围外对照此起点的安装方向图（本地文件）。两腕镜头、转接件和手指都需与左栏的 180° 模型相符。仅看指尖朝下无法判断安装角。任一侧不一致或无法确认时请勿启动。核对两侧工具参数、制动、升降及腰部状态，固定底盘，排除其他控制客户端。清空整个动作范围，并确认线缆不会卷入。计划第 87 秒附近右夹爪在模型中的最低点为底座坐标系 Z 约 712 mm，尤其注意桌面。请由受训操作员监护并可立即触及硬件急停。参见 [Skye 维护与安全](https://docs.gentorobotics.ai/zh-CN/skye/maintenance/)。

仅预检时，程序读取控制器与工具反馈，临时选择并恢复诊断通道，不使能或写入运动目标。

```bash
cd /home/nvidia/Projects/umi_replay
OPENBLAS_NUM_THREADS=1 python3 -B -m umi_replay.control.control_034 --rs00-v2 --corrected --inspect
```

起点容差为升降 ±0.09 mm、腰部 ±0.024°、手臂 ±0.045°，头部相对 (−0.107872°, −0.022604°) 各 ±0.01°。如果设备已移动，应从新的实测姿态重做过渡和验证。起点快照位于 `runs/rs00/v2_start_034_*.json`。

预检通过且已核对实际安装及现场条件后，在现场终端单独执行下方命令。程序会重做约 30 秒的空闲预检。等到启动提示出现后，在 90 秒内输入 `SKYE 034` 一次并回车。提前输入、重复输入或超时均可能取消。

```bash
OPENBLAS_NUM_THREADS=1 python3 -B -m umi_replay.control.control_034 --rs00-v2 --corrected --execute
```

保持终端打开。运动中回车或 Ctrl+C 会请求停止四个轴组，软件返回值无法证明制动已完成。遇到危险立即使用硬件急停。中止后按厂家流程检查，禁止自动重启。日志位于 `runs/WHOLE_034_*.npz`。

## 历史起点与离线对照

下文数据均使用修正前的坐标转换。旧版已禁用真机启动，保留历史记录供核查。

## 2026 年 12 月 29 日 20:22 实测起点

两份现场快照的 17 轴位置一致到 0.00005° 以内，升降相同。仅以帧 92040 为指定起点，不自动选用最近的文件。头部保持该帧实测的 (−0.107872°, −0.022604°)，两轴分别允许 ±0.01°。程序不控制头部。原第 000 集过渡的检查条件保持不变。

新的过渡为 48.68 秒，起止各保持 1 秒，第 034 集正片仍为 131.63 秒，共 182.31 秒。正片的所有关节指令与原低速方案一致。实测起点方案在模型中对 267 对涉及头部的零件额外增加 1 毫米检查距离。所有 18,232 帧按 float32 核对。离线检查未覆盖实物负载、外部障碍物或制动。

含过渡的预览，7 倍速（本地文件） · 逐帧检查记录（本地文件） · [工具参数对照](../../prepared/skye_rs00/start_1798546946813836310/tool_comparison.md)

两次快照均显示静态负载不匹配。现场设备静止、无人处在运动范围、其他控制客户端退出后，使用以下命令复检。只做预检，不启动运动。

```bash
cd /home/nvidia/Projects/umi_replay
OPENBLAS_NUM_THREADS=1 python3 -B -m umi_replay.control.control_034 --rs00-v2 --from-snapshot --inspect
```

若静态负载不匹配，且起点、头部、空闲状态及驱动检查通过，程序临时选择空闲诊断通道，读取控制器内部负载并恢复通道，保存到 `runs/rs00/v2_start_034_*.diagnostic.json`，随后仍会返回 BLOCKED。不会改写工具参数。需要现场确认控制器和 Apex Core 均使用适用于本机的工具配置。任何预检失败时均不得启动。以下历史起点的命令不适用于此次快照。

## 第 034 集原第 000 集终点方案

`prepared/skye_rs00/ep_034.npz` 是新版模型重新求解的离线结果，SDK 复算 282 组原始双手目标，最大位置偏差 0.01201 毫米。真机预检使用已锁定的 `prepared/whole_body` 数据和独立重建的低速时序，保持 17,528 帧与原计划一致。在新模型上重新检查了实际 float32 指令，SDK 在原始目标处最大偏差 0.01224 毫米以内。

逐帧自碰撞复核（本地文件）覆盖 1,357 对几何体，常规距离 15 毫米，腕部 Link5/7 检查接触。排除刚性装配、固定底盘内部、直接相邻的配合件及同一夹爪的内部手指连杆。模型检查不覆盖外部物体、布线、两帧之间的连续空间、实际跟踪和制动。升降轴 URDF 未给出正的额定推力上限，无法据此推断余量。

从第 000 集实测终点过渡 41.64 秒，保持 1 秒，正片 131.63 秒，终点保持 1 秒，共 175.27 秒。若实际姿态不同，程序会中止。不得直接跳至首点或强制修改容差。

### 离线重建与验证

```bash
cd /home/nvidia/Projects/umi_replay
source /opt/ros/humble/setup.bash
export OPENBLAS_NUM_THREADS=1
python3 -B -m umi_replay.kinematics.robot_description --archive
python3 -B -m unittest tests.test_skye_urdf
python3 -B -m umi_replay.kinematics.whole_body 34
python3 -B -m umi_replay.validation.verify_whole_body_sdk prepared/skye_rs00/ep_034.npz
python3 -B -m umi_replay.validation.verify_whole_body_mesh --dense prepared/skye_rs00/ep_034.npz
python3 -B -m umi_replay.validation.verify_rs00_mesh
python3 -B -m umi_replay.control.control_034 --rs00-v2
```
