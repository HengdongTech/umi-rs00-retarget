# Gento Skye 轨迹回放

**12 月 29 日 22:44 试跑中止。** 双爪已完成预张开，左臂 L2 在切换到位置模式时触发程序保护，机身尚未提交轨迹位置。22:45 只读复查各组空闲。请先排查使能瞬间的速度变化，暂勿重启回放。[本次记录和逐帧对照](runs/rs00/stop_034_1798555434551199863.md)

## 当前机身与工具

**第 034 集修正版从末帧重播一次** · 全程预览（本地文件） · 末帧安装对照图（本地文件） · [验证和上次停止记录](prepared/skye_rs00/repeat_034/README.md)

**双爪开合** · 4 倍速预览（本地文件） · 左右目标曲线（本地文件） · [现场启动和停止](prepared/skye_rs00/repeat_034/README.md#现场同步开合)

12 月 29 日 22:17 的回放已走完正片，在腰部切回空闲时超时。现场完成排查和清错后，22:27 机身预检和 22:37 机身与双爪联合预检均通过。联合预检未使能任何电机。左爪开度约 56.67%，右爪约 51.05%。当前应选末帧起步，增加 `--grippers` 才会接入独立的 ROS 2 双爪进程。以下命令仅用于联合预检。

```bash
cd /home/nvidia/Projects/umi_replay
OPENBLAS_NUM_THREADS=1 python3 -B -m umi_replay.control.control_034 --rs00-v2 --corrected --from-end --grippers --inspect
```

下方 21:56 的固定起点用于首次回放，不能用于从修正版末帧重播。

### 首次修正版试跑记录

[12 月 29 日 22:05 左臂使能中止记录](runs/rs00/stop_034_1798553120137505240.md)

**第 034 集换轴修正版** · 实测起点双腕对照（本地文件） · 含过渡的 4 倍速全程预览（本地文件） · [鱼眼对照和换轴依据](prepared/skye_rs00/start_1798546946813836310/fisheye_034/README.md) · [现场操作](models/skye_gripper/README.md#修正版现场试跑)

本次从 12 月 29 日 21:56 的固定实测姿态（本地文件） 起步，机器人处在上次第 034 集回放的终点附近。新版逐侧修正手持采集坐标，未改变 RS00 的法兰安装角。过渡 50.90 秒，停稳 1 秒，正片 135.48 秒，末尾保持 1 秒。已禁用原导出姿态的真机启动命令。当前预检使用 `OPENBLAS_NUM_THREADS=1 python3 -B -m umi_replay.control.control_034 --rs00-v2 --corrected --inspect`。

**Skye v2.0 + 左右千觉 TacCap G1 RS00** · 项目 URDF（本地文件） · 独立模型包（本地文件） · 双腕装配图（本地文件） · [模型细节与终端预检](models/skye_gripper/README.md)

两肩均为 433.5 毫米，左肩首轴按 SDK 限位 ±170°。RS00 的固定 EEF 相对腕端平移 (−34.85, 0, 221.25775) 毫米，绕 Z 轴旋转 180°。[原平行夹爪](models/skye_gripper/PARALLEL.md)和它的 169.25 毫米偏移仅保留作对照。

新版核对记录包括 SDK 复算（本地文件）、全程逐点网格检查（本地文件）、按上次反馈估算延迟的模拟（本地文件）、关节负载估算（本地文件） 和 双工具的模型范围（本地文件）。这些记录均不包含外部障碍物。升降轴模型未列出额定推力。

## 历史记录与旧 RS00 模型

以下计划、回放命令、验证结果和负载数据均针对旧模型。请勿据此启动当前模型的真机回放。

[原 RS00 共用负载与控制流程](RS00_统一回放.md) · 原全开空载配置（本地文件）

**固定底盘模式**。仅允许升降、腰部两轴与左右臂各七轴参与求解。原世界系目标保持不变。第 136 和 306 集未通过固定底盘求解，已从旧十集预览入口排除。历史文件保留，不再用于新回放。详见 [固定底盘说明](FIXED_BASE.md)。

第 000 集后续已完成双臂真机回放，详见最后一次记录（本地文件）。下方的停机记录、快照和执行命令属于此前的第 000 集操作。它们不适用于第 034 集或当前实机姿态。

**双臂已配置 RS00 运行时负载，每侧 0.965 千克。** 断开 SDK 并重新连接后，静态和内部参数均匹配。此次采用全开夹爪模型，未做实机动态辨识，未使能第 034 集。[负载配置与复核记录](runs/rs00/README.md) · [此前全身预检](prepared/whole_body/README.md) · 034 离线预览（本地文件） · 全身离线时间表（本地文件）

## 第 000 集双臂方案与历史记录

Watch the offline preview（本地文件） · Joint and gripper targets（本地文件） · 100 Hz arm plan（本地文件）

This plan uses both arms with the RS00 grippers **already secured fully open**. The program neither drives nor reads the grippers. It preserves their recorded openings for analysis. The base, lift, torso and head stay stationary. No controller connection or motion is required for preparation.

## 12 月 25 日真机尝试记录

**过渡中断，第 000 集的正式轨迹还未开始。** 主机控制循环在发送关节指令前超过 5 毫秒的迟到上限，程序发出了双臂急停请求。SDK 返回掩码 0x03。两次只读复查中两臂均处于状态 100，错误码 110（关闭伺服时响应异常），14 轴驱动器查询均为 0x0000。不能据此推断已断电或可重新使能。应由现场人员按厂商流程核实制动和伺服状态、排除故障。

停后实测姿态已偏离下列原始快照，不能直接重跑。下列方案仅适用于对应起点。不得用跳过检查或直接发送首帧的方式恢复。

控制循环现改为提前唤醒、仅复制必要反馈、记录分阶段超时信息，保留 5 毫秒保护。使能前增加 10 秒空闲反馈计时测试。`python3 -m umi_replay.validation.check_timing` 可离线测试调度和反馈处理，不连接设备。该测试不含实际驱动写入、UDP 和伺服响应，不能保证在真机上满足实时要求。

## 从 12 月 25 日实测姿态进入第 000 集

含过渡段的离线预览，按计划的 10 倍速显示（本地文件） · 完整关节指令（本地文件） · 第 000 集目标与夹爪记录（本地文件）

真机反馈来自 `/tj/info/joint_feedback`，控制器版本为 4.7.1。实测双臂与下文原方案的起点相差很大。加上 `--from-snapshot` 后，程序采用另一组肩关节逆解，保持第 000 集的双手目标不变。程序只接受各关节与以下快照偏差均不超过 0.25° 的起始姿态。若现场状态变化，需要重新规划并核验，禁止直接发送首行角度。

| 快照角度（度） | J1 | J2 | J3 | J4 | J5 | J6 | J7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 左 | 90.570 | -64.990 | -67.404 | -89.074 | -24.438 | -8.262 | 17.309 |
| 右 | -90.267 | -64.933 | 67.605 | -89.416 | 24.418 | -8.240 | -17.270 |

过渡段用时 26 秒，峰值关节速度 7.41°/秒。保持 1 秒后以 10% 速度回放，全程 114.33 秒。NPZ 文件的 `command_deg` 包含过渡段和保持段，CSV 从第 27 秒的第一个目标开始。离线模型的 11,596 次采样未发现所检查连杆间的碰撞，最大位置误差 0.01134 毫米。模型不包含桌面、人员、线缆等外部物体。过渡时末端在底盘前方最远约 800 毫米。预览只显示关节中心和工具路径。

仅做离线检查时使用 `python3 -m umi_replay.control.replay --from-snapshot`。生成预览时使用 `python3 -m umi_replay.visualization.preview --from-snapshot`。现场人员确认工具标定、急停、空载夹爪固定全开、底盘固定、完整扫掠区域清空，并正常交接 Apex 控制权后，才可使用原生 SDK 检查。即使只检查，SDK 也会请求独占控制权。不得与 Apex 争用端口，也不要强行杀掉控制进程。

本节方案的检查命令为 `python3 -m umi_replay.control.replay --from-snapshot --inspect 6.6.7.190`。完成现场验证且检查通过后，执行入口为 `python3 -m umi_replay.control.replay --from-snapshot --execute 6.6.7.190`。程序会再次核验姿态并等待操作员确认。下文不带此参数的命令、角度和时长仅适用于已位于原方案起点的情况。

## Rebuild offline

Use the existing Orin environment with NumPy, SciPy and Pinocchio. OpenCV and FFmpeg are used only by the preview.

```bash
cd /home/nvidia/Projects/umi_replay
python3 -m umi_replay.control.replay
python3 -m unittest -v
python3 -m umi_replay.visualization.preview
```

The SDK is loaded from `/home/nvidia/Desktop/1.0.7.1/00040701/00040701` with the sibling `cfg_default/robot.ini`. The previous plan used the Skye RS00 model（本地文件）, XTac meshes and installed Apex robot meshes. Current Pinocchio model paths are defined in [robot_description.py](umi_replay/kinematics/robot_description.py).

The preview runs at source speed. Teal is the left arm and orange is the right. The head camera shows the original operator recording. The bars show recorded openings. The last action has no matching observation.

## Before attempting physical motion

The arm-only replay was tested with simulated feedback and subsequently on the Skye. Have a qualified operator verify the installation, tool calibration, payload settings, safeguards and full swept volume under the site's robot commissioning procedure. Keep people outside the motion envelope and have a working hardware emergency stop available. See [OSHA guidance on robot system safety](https://www.osha.gov/otm/section-4-safety-hazards/chapter-4).

- Verify the actual tool axes and grasp reference. The [dataset notes](gento-neck-replay-10/README.md) identify the UMI-to-RS00 mapping as provisional. Model agreement cannot confirm this calibration. Verify the two grippers are mechanically held open and empty.
- Check the room, work surface, fixtures and cables independently. The **right TCP reaches 754 mm to the right of the base center and descends to 956 mm above the base plane**. These are separate extrema. The full arm and open fingers extend beyond the TCP.
- Verify a stationary base, lift at 659.942 mm (±1 mm), torso and head at zero (±0.1°), and all components idle. Confirm no competing control client or teleoperation session. The SDK requests controller ownership even for inspection.
- Use an independently verified approach to the initial pose. No approach from the current pose or return home is programmed. The program rejects a start error over 0.25° on any joint. Do not send the first row as a step command.

| Arm in degrees | J1 | J2 | J3 | J4 | J5 | J6 | J7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Left | -58.685 | 29.871 | 115.743 | -132.512 | -127.233 | -40.681 | -32.014 |
| Right | 43.652 | 78.914 | -92.813 | -137.299 | 91.070 | 1.305 | 5.038 |

### Controller inspection

Replace `CONTROLLER_IP` with the verified IPv4 address. Inspection requests the SDK connection, reads configuration and feedback, reports the start error and disconnects. It does not change modes, clear faults or send motion.

```bash
python3 -m umi_replay.control.replay --inspect CONTROLLER_IP
```

### Supervised run

Only after commissioning and successful inspection, from a local interactive terminal, use

```bash
python3 -m umi_replay.control.replay --execute CONTROLLER_IP
```

The script checks the controller model, version, DOFs, limits, live IK and starting feedback. Entering `REPLAY 000` authorizes position mode and motion. Any other response cancels. Feedback is checked again before enabling the arms. The run lasts 87.33 seconds at 10% speed. Each tick sends left and right positions in succession. Python and UDP do not guarantee simultaneous delivery or hard real-time timing.

During motion, Enter or Ctrl+C requests an SDK stop for both arms. A repeated feedback frame triggers a short wait for a fresh frame within the same cycle's 5 ms deadline. The program checks measured joint angles against the last sent command with a 0.75° limit. It also bounds each new command increment to 7°/s times the planned interval, which is 0.07° at 100 Hz. Faults, stale feedback at the deadline, violations of either limit, and missed command deadlines trigger a stop request. A software request may fail, particularly after link loss. Use the physical emergency stop if needed. After normal completion the program waits for final settling and requests idle on both arms.

## Plan and limits

- The 263 samples are the initial state followed by all 262 actions, including the last unobserved target. `source_s` is the dataset time. `replay_s` is slowed by 10×. The NPZ includes `command_deg` with shape (8735, 2, 7), `tick_s`, and the original `recorded_opening_lr` with 0 closed and 1 open.
- SDK body FK is translated by (180.48, 0, 362.13) mm into base_link. The SDK wrist-to-face distance already includes the 7 mm beyond the URDF flange. The remaining face-to-EEF offset is (−34.85, 0, 221.258) mm with a 180° rotation about Z. Elbow directions were selected for this episode. The exported Cartesian targets are unchanged.
- Joint interpolation uses a clamped cubic spline with zero endpoint velocity. The plan peaks at 16.06°/s and 37.72°/s². The closest joint bound is 2.96° away. Both the SDK and the URDF reproduce the original targets within 0.01 mm and 0.002° in the model.
- The sampled screen covers 8,995 distinct command and target times with 673 mesh pairs per sample. It uses 15 mm clearance except for the nested wrist links 5 and 7, which are checked for contact. It excludes fixed or directly adjacent links, stationary-body pairs and the two fingers within each fixed gripper whose CAD meshes overlap at the drive. These checks cannot establish continuous clearance, physical tracking, dynamic feasibility or external obstacle clearance.
- This arm-only program covers episode 000. Other recordings have separate [offline whole-body plans](prepared/whole_body/README.md).
