# Gento-Skye + TacCap RS00 双手回放目标

本目录包含 10 条完整的离线笛卡尔轨迹，供后续全身控制与回放模块读取。当前没有关节角或 IK 解。

- 每个 ep_XXX.npz 同时保存 base_T_tcp_state_m 与 base_T_tcp_action_m，形状为 (帧数, 2, 4, 4)，左右顺序。矩阵从 TacCap EEF 到底盘 base_link，平移单位米。
- state20 与 action20 为 (帧数, 20)，每只手按 XYZ、旋转矩阵前两列、归一化夹爪开度排列，左手在前。CSV 包含同样的 20D 数值。
- state_time_s 是观测时间。action_target_time_s 是下一帧目标时间。action[t] 对应 state[t+1]，最后一个 action 是尚无对应观测的下一目标。回放从首帧 state 开始，随后在 action_target_time_s 跟踪 action。
- state 和 action 共用本 episode 首帧 state 的头显位置和水平航向。后续操作者整体移动全部保留在两侧 TCP 目标中。umi_head_pose9 保存原始头显观测，便于日后 WBC 使用。
- base_T_retarget_m 是升降快照 659.942 mm、躯干零角时的颈部参考变换。manifest.json 记录源数据版本、工具轴假设、采样回合和 SHA256。
- overreach_state_lr 和 overreach_action_lr 仅是固定躯干时的几何提示，所有帧仍完整保留。UMI YZX 到 RS00 XYZ 的工具轴映射，以及两者抓取参考点重合，仍是待标定假设。

## 同步视频

videos/ep_XXX/ 下有四路相机视频 head_left、head_right、left_wrist、right_wrist，以及四路触觉图像视频 left_tactile_left、left_tactile_right、right_tactile_left、right_tactile_right。每路均为 30 fps、无音轨，帧数与相应的轨迹 state 数组相同。视频的第 k 帧对应 state[k]，第 k 帧的 action 目标对应下一时刻。所有视频从各自 episode 的第零帧起计时，源分片与起止位置记录在 source-meta/episodes.parquet 中。video-manifest.json 记录每段视频的帧数和 SHA256。

视频可以由 fetch_videos.py 从固定的 Hugging Face 版本重新下载和裁剪。package.py 会逐一检查视频帧率、帧数、时长及轨迹时间关系，并在上级目录生成含轨迹、视频与元数据的完整 ZIP。四路触觉视频是触觉传感器的图像流，不是由当前文件计算出的力值。

在项目根目录运行 python output/gento-frames/make_replay_targets.py 可重建。这些数据是笛卡尔目标，尚未执行 IK、碰撞检查或真机回放。
