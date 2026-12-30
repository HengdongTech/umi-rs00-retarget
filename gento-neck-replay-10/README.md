# Gento-Skye + TacCap RS00 双手回放目标

本目录包含 10 条完整的离线笛卡尔轨迹，供后续全身控制与回放模块读取。这里保留旧导出的坐标约定。[第 034 集已换轴的关节解](../prepared/skye_rs00/start_1798546946813836310/fisheye_034/mirrored_v1_offline_034.npz)单独存放。

- 每个 ep_XXX.npz 同时保存 base_T_tcp_state_m 与 base_T_tcp_action_m，形状为 (帧数, 2, 4, 4)，左右顺序。矩阵从 TacCap EEF 到底盘 base_link，平移单位米。
- state20 与 action20 为 (帧数, 20)，每只手按 XYZ、旋转矩阵前两列、归一化夹爪开度排列，左手在前。CSV 包含同样的 20D 数值。
- state_time_s 是观测时间。action_target_time_s 是下一帧目标时间。action[t] 对应 state[t+1]，最后一个 action 是尚无对应观测的下一目标。回放从首帧 state 开始，随后在 action_target_time_s 跟踪 action。
- state 和 action 共用本 episode 首帧 state 的头显位置和水平航向。后续操作者整体移动全部保留在两侧 TCP 目标中。umi_head_pose9 保存原始头显观测，便于日后 WBC 使用。
- base_T_retarget_m 是升降快照 659.942 mm、躯干零角时的颈部参考变换。manifest.json 记录源数据版本、工具轴假设、采样回合和 SHA256。
- overreach_state_lr 和 overreach_action_lr 仅是固定躯干时的几何提示，所有帧仍完整保留。UMI YZX 到 RS00 XYZ 的工具轴映射，以及两者抓取参考点重合，仍是待标定假设。

## 来源与修改

轨迹来自 [m1necgA/xtac-umi-g1-flip-261214](https://huggingface.co/datasets/m1necgA/xtac-umi-g1-flip-261214/tree/26b6bfaa930b5507d88323be50240da3ced2f9b5)。上游标注 [Apache License 2.0](LICENSE-APACHE-2.0.txt)。版本和每集源摘要见 [manifest.json](manifest.json)。

项目每隔 34 集选取一集，从 000 到 306 共 10 集、2,564 帧。导出时转换为 Gento 底座坐标并记录动作目标时间、夹爪开度和固定躯干可达性提示。每集取首个观测和全部动作目标，共得到 2,574 组双手目标。原导出对两侧采用相同的 YZX 换轴。使用 [mirrored-v1 例子](../examples/hand_axes/README.md) 可以对这些矩阵做一次分侧修正。

第 034 集的两个定时关节计划还包含仿真的时间重排和不同的起点过渡。它们不包含实际执行反馈，不能代替实机测量。

## 可选视频

公开仓库未包含录像。源分片索引在 `source-meta/episodes.parquet`，可按需用 [fetch_videos.py](fetch_videos.py) 从同一上游版本获取视频。仅在本地备齐视频及生成的清单后使用 [package.py](package.py) 打包。
