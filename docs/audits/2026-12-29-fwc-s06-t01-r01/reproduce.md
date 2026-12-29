# 复算入口与字段

在仓库根目录用 env_isaaclab 和仓库包装器。只复算匿名数表无需私有工作档，recheck.py 用 Python 3.11 标准库，遍历所有键、风、时段与完整拍。它不验证物理真实性。

~~~bash
here=docs/audits/2026-12-29-fwc-s06-t01-r01
bash "$here/run.sh" recheck
~~~

本机已完成的工作档仅在忽略目录 logs/fwc_s06_t01。已有档上只读复核用下列命令。verify 需要原许可和依赖，检查合成力偶、内力、运动学、插值、切入、未来隔离、驱动与镜像、36 个原评分端点、两对照和拍复系数。reduce 从已存档导出本目录表和图，会改写同名派生物，不推进物理。

~~~bash
bash "$here/run.sh" verify
~~~

## 已执行次序

以下为来源记录。现有样本禁止重跑。原 C5 与 R03 的工作档位置见 archive.py，未加载跨仓私有代码。archive 的 pilot 和无参数两次分别抽取前两键 Wt 以及其余十组。初次 Kit 只验证场景可用，无样本推进。kit 的 pilot、rest 分别用 6、30 槽，三槽为 N、R、S。100 ms 存 6，500 ms 存 30，连续运行。started 标志阻止再次启动。finished 表示完成写档，科学门另看表。最后 reduce、verify 和 recheck。流程依次为
~~~text
run.sh archive pilot
run.sh archive
kit.sh pilot
kit.sh rest
run.sh reduce
run.sh verify
run.sh recheck
~~~

没有 Git 内的快照、逐步数据、真实源键或私有指纹。实际本地档以匿名日序、t/b 表示风，F 为旧自由档，D 为目标、时钟和来源索引，N/R/S 文件含原生六体及加载。只读旧档和核算时不需要起 Kit。主分支物理实现未改。

## 匿名表连接

用 day、wind、span 联接。day 取 D1 至 D6，wind 取 Wt 或 Wbeta。a、b 是相对秒。first 为首步，join 为 0–20 ms，short 为 20–100，post 为 20–200，early 为 0–100，mid 为 100–200，main 为 0–200，late 为 200–500，all 为 0–500，beat 为原拍。gate=0 表示截至 b 已触发原生假线或角冲量停点，covered=0 表示模拟日志缺尾。缺失项不置零。gate=1 不授予动力学等级。

- [audit](audit.csv) 给出支号、风、覆盖、越界起点、C/P 与关节核验。风向量为 NED m/s，degrees 是来流水平转角。rawQ 是原生六体反算误差，rawH 是与正推 H 的差，loadJ/K 是逐链接移矩与调试合量积分差。joint、Rate 是 rad、rad/s。风的发布输入和初值见报告。
- [clock](clock.csv) 是 F、实际 G R、G 理想 BDF2 参考 target、R03 实际 UV 在各自测点减 D。位置各自扣起点，NED m，速度 m/s，pqr 为 FRD rad/s，pitch、姿态距离 att 为度。nodes、after、async 按全节点、20 ms 后节点、各传感器原时钟给绝对峰值，其余按端点给有符号差。UV 行仅为 Wt 来源的共同参照，标在两风行中便于联接，不存在 UV 的 Wβ 支。[sensitivity](sensitivity.csv) 为切换发布时钟造成的评分变化与 R 跟随目标的段内位姿峰差。
- [impulse](impulse.csv) 的 front/right/up 为 N·s，roll/pitch/yaw 是绕初始前右上轴的 N·m·s。F、R 前缀各自的 state 为 ΔP 和 ΔH，I 为外载含重力，need 为 state−I，Rneed 即 J*、K*，Ractual 为 B 上实施载荷移到 C，eps 为扣实施后的残差。Fneed 与 Feps 相同。spin、orbit 只用后三列，前列为结构零。fixedF/R 为相对固定惯性点的闭合残差，原点选释放 A。Rleft/right 来自实际翼链接，RbaseOther 为根余量。tailI 是尾合量。feedback=FI−RI，net=feedback−Rneed，净值加 Feps 对回 Fstate−Rstate。proj、body、arm 为旋转投影、平均臂上的体轴载荷、臂差效应。tail 前缀为其中的尾部，不能再加一遍。
- [segments](segments.csv) 主列单位度。Q=initial+minus+feedback+eps+relative+config+attitude+RD+algebra。minus 对应 −K*。eps 是 Feps 经两支平均 L 投影，RD 是实际 R 减 D。supportCheck 为实际实施支撑取负后积分。dq 等于 Q，internal=relative+config。theta=Q+roll+yaw+defect，defect=defF−defD。F/D 后缀给各支自身量。qStart、qEnd 是绝对速率差，deltaEnd 是相对释放的增量差，均为 rad/s。cut+carry+inside 另还原 Q，禁止与上面重复相加。Prior 和 New 分别为段初累计角冲量继续经变动 L 映射、当段新增。X、U 后缀为固定前、上速度增量 m/s，dv=minus+feedback+eps+offset+RD。offset 为 A 相对 C 的速度增量差，支撑和反馈都已除质量。
- [rates](rates.csv) 为段初末各项 rad/s。[start](start.csv) 为各项段初值乘段长转度，主表该项减去它即相对段初变化积分。[beats](beats.csv) 的 mean、re、im、amp 为 rad/s，angle 为相对拍初编码器相位的复系数角，phaseD 是相对 qD 角差，单位度。谐波按 129 点，主积分按原物理网格裁剪，两者积分可能略异。
- [controls](controls.csv) 沿用主账，N 的 D 取 F 本身，S 的 D 为降采样伪观测。N 的 Q 与 theta 恒等为零，实际跟随误差要读 [checks](checks.csv) 的 NQ、Ntheta。Jx/Jy/Ju 与 Kx/Ky/Ku 为冲量前右上。checks 的 FJ、FK、Jbalance、Kbalance 为 F 和 R 单支段端点闭合最大分量，fixed 为固定点角冲量残差峰差，qext 为从释放累计的外矩残差还原 q 后相对段初最大差，qPeak 是绝对峰值，restartQ 是 N 与 F 的最大 q 差。RminusTargetQ 为实际跟随相对理想目标，单位度。
- [bounds](bounds.csv) 每键、风、段取 kind=num 和 sample 的同列最大值。Rate 为瞬时 q 项的段内误差峰值，gap 为 |负支撑|−|反馈| 的误差尺度。数值列在相应单位内保守共用映射后的单支误差下限，再分别纳入分项求积、控制与取样差。sample 为同项伪观测账绝对值，缺尾省略。未取得独立误差的物理假设不含在 U 内。[quadrature](quadrature.csv) 仅给原节点积分与替代求积的绝对差。theta 直接读端点，无求积差。未作细步动力学方向判定。
