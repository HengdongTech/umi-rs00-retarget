# Skye 第 034 集工具配置核对

**2026 年 12 月 29 日 21:12，第 034 集空闲预检通过。** 现场确认两侧安装角均为绕 Z 轴 180°。通过 SDK 00040701 在空闲时将左右臂运行时 ToolD 更新为 Apex 第 4 版与回放程序共用的 RS00 全开空载配置，每侧 0.965 kg。两臂 ToolK 保持零偏置。

写入前备份（本地文件） · 写入后回读（本地文件） · 重连后核对（本地文件） · 预检起点帧 114542（本地文件）

重新连接后 20 项静态参数和 14 项内部诊断值与配置一致。控制器内部通道只报告三个对角惯量。配置沿用 Ixy、Iyz 置零的历史近似。未测试断电保持或运动中的补偿精度。完整程序核对了 17 轴起点、驱动状态和 282 组轨迹点，3,000 次空闲采样峰值延迟 1.784 ms，发送位置指令 0 条。未启动运动。

## 同步前记录

**20:44 的真机回读** 帧 95824（本地文件） 的 20 项静态负载与 14 项内部反馈（本地文件）各自和 20:31 相同。当时两臂仍为 0.734032 kg，头部与 17 轴过渡起点通过。只读负载检查不会把 Apex 配置写入控制器。

**20:39 已更新 Apex Core。** 第 4 版核对记录（本地文件）包含旧值、已应用的新值和备份路径。正式接口只改动了 `Gento_skye_v1` 左右两组工具参数，保存前后的源配置与生成文件均已比较。配置版本和已应用版本同为 4，无待重启模块。当前每侧 0.965 kg，质心及惯量与下表的 RS00 参考列相同。

应用时 Robot 和 Teleop 都已停止，接口返回 `service_inactive` 并跳过 Robot 服务。此次配置操作未向控制器下发参数。第 3 版已归档在 `~/.tj_config/apex-core/history/config-000003.yaml`。如需回退，使用 Apex 的历史版本功能，核实实际工具和应用条件后再应用。

## 千觉 RS00 官方模型复核

[千觉夹爪 SDK 中文说明](https://github.com/XenseRobotics-AI/taccap-gripper/blob/eeb00d9f835fe4860b6ba6868e3751b7d8f367fc/README-zh.md#L357)指向独立的模型仓库。[SDK 标定说明](https://github.com/XenseRobotics-AI/taccap-gripper/blob/eeb00d9f835fe4860b6ba6868e3751b7d8f367fc/docs/CALIBRATION.md)涉及夹爪编码器零位，未提供这台 Skye 的负载标定数据。

本次核对使用 [XTac-UMI-Description v0.4.2](https://github.com/XenseRobotics-AI/xtac-umi-description/blob/v0.4.2/README-zh.md#L82)，提交为 `1a01220cd1430b93b71a39f658deca9c457f066d`。[左侧 URDF](https://github.com/XenseRobotics-AI/xtac-umi-description/blob/v0.4.2/ros/taccap_slave_rs00_description/urdf/taccap_g1_slave_rs00_left_with_mount.urdf)和[右侧 URDF](https://github.com/XenseRobotics-AI/xtac-umi-description/blob/v0.4.2/ros/taccap_slave_rs00_description/urdf/taccap_g1_slave_rs00_right_with_mount.urdf)与项目 v0.4.1 逐项比较，差异仅为新增的无质量 IMU 坐标系及其固定关节。[更新记录](https://github.com/XenseRobotics-AI/xtac-umi-description/blob/v0.4.2/CHANGELOG.md#L3-L21)与此一致。

[千觉的来源说明](https://github.com/XenseRobotics-AI/xtac-umi-description/blob/v0.4.2/ros/taccap_slave_rs00_description/NOTICE.md#L12-L15)说明右爪质量来自称重，质心与惯量来自 CAD。左爪的动力学数据由右爪镜像得到。每侧本体 199 g、电机 397 g、手指各 158 g、相机 18 g，合计 930 g。转接件另加 35 g，合计 965 g。

以下为静态全开、空载、带相机和转接件的**模型计算值**。按[千觉安装坐标约定](https://github.com/XenseRobotics-AI/xtac-umi-description/blob/v0.4.2/docs/TACCAP_FLANGE_FRAMES-zh.md#L12-L29)，安装角由装配决定。采用[项目 Skye v2.0 装配](../../../umi_replay/kinematics/robot_description.py#L130-L133)中的绕法兰 Z 轴 180°，以 `arm_tcp` 端面中心为原点。12 mm 转接件已计入。将每个连杆的惯量旋转到法兰轴向，再按平行轴定理移到端面原点并相加。若真机安装角不同，需重新变换质心和惯量。

| 量 | 左侧 | 右侧 |
|---|---:|---:|
| 质量 kg | 0.965 | 0.965 |
| 质心 X mm | −24.373019 | −24.373019 |
| 质心 Y mm | −0.200135 | +0.200135 |
| 质心 Z mm | +68.409583 | +68.409583 |
| Ixx kg·m² | 0.007256224677 | 0.007256224677 |
| Ixy kg·m² | −0.000009694209 | +0.000009694209 |
| Ixz kg·m² | 0.001695504325 | 0.001695504325 |
| Iyy kg·m² | 0.007430235531 | 0.007430235531 |
| Iyz kg·m² | +0.000005789405 | −0.000005789405 |
| Izz kg·m² | 0.002083582908 | 0.002083582908 |

两侧各 10 项与项目 full_model（本地文件） 一致。Apex 第 4 版和回放程序使用的顶层配置将 Ixy 和 Iyz 置零，原因见[历史回读记录](../../../runs/rs00/README.md#L13-L17)。千觉资料没有说明 Gento 控制器能否采用这种近似。现场应按 [Gento 末端工具配置说明](https://docs.gentorobotics.ai/zh-CN/integration/end-effectors/)核对装配与控制器实际采用的参数。此处不包含实机动力学辨识或参数写入。

## 离线复核第 034 集

在项目目录运行以下命令，使用本目录中的 Apex 版本记录、20:44 的控制器快照和诊断结果。命令不连接设备，不改变生效配置。

```bash
OPENBLAS_NUM_THREADS=1 python3 -B -m umi_replay.control.control_034 --compare-controller
```

第 3 版和第 4 版每侧相差约 231 克，左右质心分别相距 30.169 和 30.163 毫米。对含过渡的 18,232 帧逐帧计算，两种模型对升降轴的重力载荷估算相差 4.530 N，腰部、左肩和右肩的重力矩差峰值分别为 2.322、1.159 和 1.162 N·m。结果只包含静态重力项，不含加速和接触力，不能代替现场测量或作为启动依据。

## 修改前的记录

**20:31 现场复检仍因负载不符而停止。** 帧 93397（本地文件） 的左右静态配置各 10 项、内部诊断（本地文件）各 7 项，都与 Apex Core 已应用版本 3 的 Gento 默认参数一致。按 SDK float32 和 6 位小数显示精度比较。内部诊断涵盖质量、三维质心、三个对角惯量，不含交叉惯量。没有写入日志可以确定谁在何时更改了控制器。

Apex Core 现场核对草稿（本地文件）中的 candidate 与12 月 25 日的 RS00 回读（本地文件）相符。已在内存副本中以本机 Apex 校验器检查参数格式。没有保存、应用或重启 Apex，也没有写入控制器。

| 项目 | Apex 第 3 版 | 左静态回读 | 右静态回读 | 左 RS00 参考 | 右 RS00 参考 |
|---|---:|---:|---:|---:|---:|
| mass_kg | 0.73403243 | 0.734032 | 0.734032 | 0.965 | 0.965 |
| cx_mm | 0.00948 | 0.00948 | 0.00948 | -24.373018697775 | -24.373018697775 |
| cy_mm | 0.43569 | 0.43569 | 0.43569 | -0.20013483109 | 0.200134831362 |
| cz_mm | 50.65469 | 50.65469 | 50.65469 | 68.409583124496 | 68.409583124496 |
| Ixx | 0.00264171 | 0.002642 | 0.002642 | 0.007256224677 | 0.007256224677 |
| Ixy | 4.5e-06 | 5e-06 | 5e-06 | 0.0 | 0.0 |
| Ixz | 4.1e-07 | 0.0 | 0.0 | 0.001695504325 | 0.001695504325 |
| Iyy | 0.00295455 | 0.002955 | 0.002955 | 0.007430235531 | 0.007430235531 |
| Iyz | 1.032e-05 | 1e-05 | 1e-05 | 0.0 | 0.0 |
| Izz | 0.00068539 | 0.000685 | 0.000685 | 0.002083582908 | 0.002083582908 |

质量为千克，质心为毫米，惯量为 kg·m²，均按 SDK 法兰端面定义。表中 RS00 参考列为项目全开空载配置，包含相机与转接件。Ixy 和 Iyz 使用项目历史近似值零，完整模型另见 rs00_open.json（本地文件） 中的 full_model。此表仅用于查对，不能代替本机标定。

Apex Core 当前配置在 `~/.tj_config/apex-core/config.yaml` 的 `profiles.gento.Gento_skye_v1.robot_control.tool_parameters`。生成文件为 `~/.tj_config/apex-core/generated/current/robot_control.yaml`。不要直接编辑生成文件。按[厂家工具配置说明](https://docs.gentorobotics.ai/zh-CN/integration/end-effectors/)核对现场装配并使用已核验的工具参数。

## 现场配置与复检

1. Apex Core 已配置完成。现场调试人员需核实左右实际安装和经核验的工具参数。特别注意左右质心 Y 分量不同，历史配置将 Ixy、Iyz 近似为零。若实测参数有差异，保留实际参数并重新评估轨迹负载。
2. 本机 SDK 00040701 的 `FX_PLATFORM/UI.py` 中，`More Features → Tool Dynamics Identification` 底部的 `Set Tool dynamics` 只处理单臂动力学，Arm0 为左臂、Arm1 为右臂。该输入框默认全零，切换手臂不会自动加载对应数值。只有受训人员在确认实际参数及厂商调试条件后才可设置。不要提交默认值，不要使用会启动运动采集的 `Start collecting`。普通 `Tools Setting → Set tools` 会同时写入 TCP。连接上位机还会设置控制器语言参数。界面成功提示只能证明请求已提交，不能证明左右两侧已生效。
3. 现场完成同步后，断开 FXPlatform，确认其他控制软件已释放控制权、设备静止且运动范围清空，再在项目目录运行以下预检。它会临时选择并恢复空闲诊断通道。看到 BLOCKED 时保持停机。

```bash
OPENBLAS_NUM_THREADS=1 python3 -B -m umi_replay.control.control_034 --rs00-v2 --from-snapshot --inspect
```

20:22 的初始两份快照分别为 帧 90774（本地文件） 和 帧 92040（本地文件）。20:31 的起点、头部和驱动空闲检查已通过，负载检查阻止了后续完整实时预检。
