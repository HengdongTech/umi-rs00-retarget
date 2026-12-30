# Gento Skye 十集原速回放

视频（本地文件） · 章节（本地文件） · 原始目标与模型解（本地文件）

视频共 85.8 秒，计 2,574 帧。每集从首个观测开始，保留所有动作目标。头部左相机、左右腕相机录像与目标帧同步，每集最后一个动作没有对应录像。夹爪模型保持全开，开度条展示记录值。

**仅供离线回放。** 章节间直接切换，没有真机过渡。原始速度未经真机限速处理。第 136 和 306 集的固定底盘逆解存在不可达目标，仿真加入底盘平移，最大位移分别约 30.5 和 32.0 厘米。双手在各集原始参考系中的目标保持不变。没有验证底盘驱动、稳定性、现场障碍和制动。本次没有执行真机运动。

数据中 episode 和 chapter_start 标识分集，source_s 为分集时间，video_s 为全片时间。world_T_tcp_m 保留双手位姿，q_si 依次为升降米数、腰部两轴和左右臂各七轴的弧度数。base_xy_m 为虚拟底盘相对各集原始参考系的平移米数，virtual_base 标记对应集。recorded_opening_lr 为原始左右夹爪开度，has_observation 指示有无对应录像。

可从项目根目录用现有模型解重新生成视频。

```bash
OPENBLAS_NUM_THREADS=1 python3 -m umi_replay.visualization.render_full --world-dir prepared/full_replay/virtual --jobs 4 0 34 68 102 136 170 204 238 272 306
OPENBLAS_NUM_THREADS=1 python3 -m umi_replay.visualization.full_replay
```
