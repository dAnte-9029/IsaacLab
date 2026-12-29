# S05 T03 R01 预定判据
父版 cb340df83d402ae000abb4b8f5b28342eceb8d2e。继承 [T02 原版条件](../2026-12-28-fwc-s05-t02-r01/conditions.md) 的六日 94 窗、源钟、原版 G 和冻结映射，共同偏置零。零拟合参数。Wt 的空气相对速度在 NED 水平面向最近前向零右分量解旋转，最短角限 ±10° 得 Wβ，反转同量得 Wmirror，退化或无解沿用 Wt。仅切入计算，恒风贯穿平移系预热和自由推进。

主比较为混合窗半秒航向增量 MAE，Wt NM 减 Wβ NM。先架内再日内等架再等日，日簇百分位 4000 次 seed 20261226。全日和至少两架的日期（至少四日）均要求降幅 ≥20%、多数日正、删任一日均值正、95% 下界正、Wβ 严格优于镜像、无新增失败。共同成功集，不截离格，逐窗 P90。滚角、航迹、固定前速和右速、爬升、p/q/r、俯仰同期 MAE 各 ≤ Wt 的 105%。另查正负初始 β 和小变化组。纵向另判半秒俯仰 20% 和跨日筛线，且 200 ms 俯仰与 ∫q MAE 均降。仅主项及保护都通过才移植 Wβ 至两方向 G0/M/4。研究筛线不作放行标准。

## 环境及复核

仓库根使用 env_isaaclab 和 ./isaaclab.sh -p。原服务器 logs/fwc_s05_t03/ 保留 nm/fit、transfer/eval、快照、逐步数组、判定和统计中间表。已有结果仅用 `bash docs/audits/2026-12-29-fwc-s05-t03-r01/run.sh verify` 复核。独立空档环境保留原 logs/fwc_s05_t01、logs/fwc_s05_t02、六日相同 E5 开发缓存及原生依赖时，可用同目录 reproduce.sh 由仓库根重建到 logs/fwc_s05_t03。入口拒绝已有目录。原档勿重启。新模拟只替换 T01 的任务和恒风解码，复用 native.py 和 execute.py，60 槽、低优先级、单进程。NM 在原 fit 执行路径只走更新支，因三舵目标恒定等价于仅更新电机，未拟合。最后一批其余槽为原执行器保持填充，无研究输出。

[表](summary.csv)按增量误差（预测减实测）统计，角度与积分为度，p/q/r 为 rad/s，固定起始航向的 parallel、right 和向上 climb 为 m/s。P/Q/R 是 p/q/r 梯形积分。rmse 是每窗从切入到该时长的增量误差均方根，再等架等日，bias 是带符号均值。P90 按窗绝对误差。dense=1 仅留至少两架日。screen 仅指覆盖、正日、删日和区间，比例和保护看 decision.json。离格沿用 T02（滚或俯仰绝对值 >25°，爬升绝对值 >2，地速模出 [4,12]，随体前速 <3 或频率出 [2.5,5.5] 任一），失败用 T01 flags 的 0/1/4/5/6，均按前缀累计。

[逐日](daily.csv)无前缀为偏差，total 和 tail 为根质心处 FRD 分量的区间均值（N·m）。[配对](paired.csv) omit 是删去该日后的平均收益。[分组](groups.csv)以 Wt 切入 β、实测半秒航向增量及实测起始滚角符号分组，后两者仅诊断。[逐窗](winds.csv)只含日内临时编号，目标角与 limit 指这窗共同求解，实际角看 delta。bearing 为 NED 风矢量指向，从北向东为正，turn 为同架相邻选窗圆周差，jump 为风矢量差模，gap_s 为间隔，首窗空缺。tasBias、tasRMSE 以过去 0.5 s 的已发布地速、标量 TAS 零阶保持按时长比较 |v−W| 与 TAS。

[命令](commands.csv)与[逐日命令](command_days.csv)中 A/B 按 pair 顺序，0/M/4 为保持起令、只更新电机、更新四路。Wt-beta 行固定命令支从 Wt 到 Wβ，其他行同风同映射。gain 为 A MAE 减 B MAE，response 为 B 预测增量减 A 预测增量，positiveFraction 为后者严格正的等架等日比例。方向增益 ±10 不是旋转角。逐日表限混合半秒，其他组见汇总。离格和绝对误差见 [absolute.csv](absolute.csv)。
