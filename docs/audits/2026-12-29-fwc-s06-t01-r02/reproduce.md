# 复算与读表

科学父提交 2518eb9157b281c5e933b6925eb1070feb4ed089，C5 60919eb3d942c95920052feae5660161cdaecdda。仓库根目录，env_isaaclab，单线程低优先级 CPU。只用匿名表即可重做比较、检验和图，依赖相邻 R01 已提交表。

```bash
here=docs/audits/2026-12-29-fwc-s06-t01-r02
bash "$here/run.sh" test_tables
bash "$here/run.sh" summary
bash "$here/run.sh" plot
```

summary 和 plot 重写派生比较表与图。以下为已授权本机同六键档的离线核验顺序。study 重写派生表，不调用 Kit，运行后再按上面顺序复核。preflight 复用 R01 archive 的 collect，仅按已存来源槽读入，以数组比对代替保存。verify 是 R01 的原表来源核查。两者需要同键白名单、冻结参数和 R01/R03 轻量定义与校验信息。

```bash
bash "${here%2}1/run.sh" verify
bash "$here/run.sh" preflight
bash "$here/run.sh" study
```

## 唯一补算记录

冻结后核对 selected、locked、上游支持、折与指纹，按九月 06、11、12、13、14、28 对应 D1–D6。只取 E5 dev 原小变化窗，13 取原允许的另一架，完整支持含 30 命令步历史、切入、20 ms 桥、插值与评分，沿用 R01 对 A/B 和接缝相交的排除。历史折仍可能有旧定义暴露。Hall 可用性和观测点沿用原假设。无留出结论，无地面量。未来运动只进入离线目标、对照和评分。

kit.sh 已执行一次，禁止重启。native.py 用相邻审计的 interface.Batch，c1a_native.Plant，6 槽，D1t、D2t 各 N/R/S。CPU 原生 PhysX，seed 29、显式 G、552、I3D、35°、actual_joint_position，冻结各日外折 D1 与 NM 电机，左、右、方向 +6.216447°、+1.883937°、+.373173°，零共同附加偏置。30 步预热结果按原槽位从 start 恢复。每 8 次 480 Hz 加载发布一次命令。无自由、细步或 UVLM 推进。Kit 文件监视报 errno 28，场景、启动标志、逐门保存和完成标志齐全。原档与新档分离。

工作目录 logs/fwc_s06_t01。D/F 各 12 条，rest 30 条规定支直接用原 30 后缀，pilot 6 条原 30 后缀只作比较。新 6 条在 r02 下以 1、48、96、240 标记同一运行的前缀，最终读 240。study 的 Files 只替换这六个读取位置。未复制跨仓数据或原始时序。R01 reduce.process、account、mechanics、bounds 保持原式，跳过跨模型逐步路径读取和旧图。传播时钟差继承原同键轻量评分。Kit 标志不可清除。

## 字段

[原定义](../2026-12-29-fwc-s06-t01-r01/reproduce.md) 适用于 audit、impulse、segments、rates、start、checks、controls、bounds、quadrature、sensitivity、beats。以 day、wind、span 连接。first、join、short、early、mid、main、post 分别为首步、0–20、20–100、0–100、100–200、0–200、20–200 ms。beat 为原完整拍。主表 84 个固定时间段加四个有效拍。checks 与 controls 允许保留 gate=0 或 covered=0 诊断行，不作物理解释。S 有效至 sampleEnd，降采样保留已知释放锚，不含未知滤波或发布全链。原评分 36 个端点由 R01 verify 独立核源，test_tables 再核所有有效段与原表一致。

- comparison 的 old、delta、betaMinusT 分别为 R01、统一减原版、同键 Wβ 减 Wt。wing 为左右重载之和，未含机身。Q 和角度积分单位度，速率 rad/s，速度 m/s，冲量 N·s，角冲量 N·m·s。
- parts 每段八组，strips 另给前两百毫秒整段、两半段和有效拍的左右各十段。原索引右尖到根、左根到尖。X、U、K 为前、上、抬头 F−R，F/R 前缀为单支。Q、prior、new 为反馈映射总值、遗留与新增。projection、load、arm、couple 为 Q 的旋转、体轴力、力臂和偶矩贡献，K 前缀为相应冲量，X/U 后缀 proj、load 拆力投影与体轴变化。phase 为分部拍均与复谐波，单位 rad/s。
- u 和 s 前缀为该量可得数值与采样尺度，分列取大。u 包含 N 同项、原载左保持换线性积分、总载重算残差的保守公共尺度，Q 另核 Simpson 和样条。Qfloor 还纳入 R01 同单位单支跟随和闭合下限。s 为 S 同项绝对值。未单估的误差不填零。单支载荷和次级拆分不具独立测量界。sumcheck 为分部重加误差。validation 按加载步比较 B 体轴或 C 地系，F/M 为峰值，J/K 为累计峰差，absJ/K 为逐步绝对差积分。
- flow 为步前值按区间实际覆盖加权平均。phase0 和 turns 用圈，关节 L/R、rudder、left/right 用 rad，d 开头为角速率，姿态用 FRD rad。front/lateral/up 为 A 地速，air 为 B 相对空气速度 FLU。尾面 XYZ 是局部材料相对空气速度，气流方向取反，Raw/Eff 为限幅前后面内角度，Pa 为模型有效动压。
- inverse 的 pilot 是旧正号，uniform 是统一负号。opposite 仅在已存状态上换符号重建施加值。gates 的 first/valid 为首越界和前一通过节点，秒。drift 的 P/H 各选当前末端实施绝对值最大轴，axis 为 NWU 从零起算。applied、need、state、aero、balance 为实施、反算、相对 F 状态变化差、气动补偿与闭合差。error、bias、lag、raw 为单步余差峰、均值绝对峰、相邻差峰和未调目标偏差峰。joint、pose、follow 依次替换实际关节、姿态和根速度。closure 核单步余差与闭合差分。cmd 为重建与实际加载差，pred 为预测关节差。bias 单列竖直气动补偿重载。越界后的值及 S 缺尾仅诊断。
