# T05-R01 离线复现

从仓库根目录，在已激活的 env_isaaclab 中执行。仅依赖原位置 logs/fwc_r02/support 的 run.npz、plant.json、DONE、errors 及相邻 T03-R02 的 branches.csv 和 release.csv。无需启动 Isaac Sim。测试不写成果，分析重建本目录四表一图。请勿使用禁用断言的 Python 优化模式。

```bash
d=docs/audits/2026-12-28-fwc-s03-t05-r01
export TERM=xterm OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
./isaaclab.sh -p "$d/test_offline.py"
./isaaclab.sh -p "$d/analyze.py"
```

[中文报告与摘要](report_zh.md) · [字段](fields.csv) · [时序图](history.png)

四表按 mode、end、slot 关联，时间单位 s。segment 从上一界起，cumulative 从零起。第一拍整拍读 cumulative 的 1，第二和第三整拍读 segment 的 2、3。M、S 为各自 off 减加载，其余为单支。表中冲量单位 N·s，角冲量和角动量单位 N·m·s，报告部分数值放大千倍。

* [closure](closure.csv) 的 change、net、res 为状态增量、积分、前者减后者。fixed 三列对应 O′。left、right、tail、drag、force、transfer、couple、gravity 相加得 net。wing_local 和 wing_arm 只细分主翼矩，平动行置零。
* [bodies](bodies.csv) 为各体自旋和相对轨道增量。X、Up、Z 对应 roll、up、yaw。
* [state](state.csv) 除 end 和 mean 后缀外均为窗内增量，q 取抬头正。
* [screen](screen.csv) 给配对各轴的 U 来源和判别。support 合并 force 和 transfer。未分辨列仅用于配对，空白的自旋和轨道数值表示平动轴不适用。数据缺项直接报错，禁止以残差补项。
