# Cell-identity protocol language audit

## 一、整体观察

使用指定 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 路由起草并审阅 [cell_identity_protocol.md](cell_identity_protocol.md)，再按 academic-language-audit 检查语言、定义和证据边界。实际读取新source feasibility JSON及status、最终data feasibility与LOGO coverage、原比较计划和旧n13协议；数值白化定义由独立数学审查代理核对后同步。后续审读补明实际L-BFGS-B、负特征值失败条件和正时长训练域；固定GPU torch float64后端依据合成计算/梯度核验选定，不依据真实指标。未提取新F、执行神经前向或拟合新头。

数值与集成独立审查现已通过，根代理完成源码复核；序言更新为前瞻性协议约束，要求新特征提取与拟合前冻结。当前为ready for freeze，由后续联合测试和prepare建立正式绑定，不宣称真实抽取或拟合完成，也不把静态可行性写成结果。论证围绕固定事件单元内的身份读出及两个来源的可利用组合，区别于旧脉冲目标的因果归因。正文不新增领域overview、综述性论断或外部论文评价；实现来源与数据可行性链接均为本地已核材料。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“Prospective protocol; frozen before new feature extraction and fitting.” | 前瞻约束与完成状态 | 数值/集成独立review已通过，features 32、head 26、runner 14项分别完成检查；72项联合测试与prepare绑定由根代理随后执行。该句约束先冻结再新抽取/拟合，不宣称实验已执行。 | 高 | 是，冻结后的协议不应保留过期Draft措辞；执行状态仍由实验记录承担。 | 改写（已用） | 保留根代理指定的前瞻首句，其余正文不变。 |
| 输入段：“768-dimensional input to the first chord-branch GRU” | 唯一表示 | F是fc5/bn5/ReLU后、首次GRU前的768维特征，不是缺少直接标签监督的中间24通道C，也不是最终E；没有候选层筛选。 | 高 | 是，准确表示输入、允许训练范围和原模型边界。 | 保留 | 保留原文。 |
| 输入段：“torch seed 0; seed 20261208 only orders recordings” | 复现设置 | 原adapter保持torch.manual_seed(0)，20261208只用于记录处理顺序；不能泛称所有随机源使用同一新seed。hook需实际完成exact-output核验，当前不提前宣称成功。 | 高 | 是，随机种子与原输出保留有直接关系。 | 保留 | 保留原文。 |
| 比较段：“six heads … Combined-cell is the sole candidate” | 固定比较与候选 | 2种读出×3输入族：F、12维projected chroma、二者concat。chroma不是旧24-template scores；另五头只作消融，不按结果更换主候选。 | 高 | 是，防止误读成四输入族或新增层/权重搜索。 | 保留 | 保留原文。 |
| 读出段：“F-point … native frame index”及“Chroma … native event time” | 时间和支持 | 神经point取原索引，chroma point取原事件秒数所在midpoint cell，两者不因采样时钟接近而声称声学支持相同。mean完整积分原event cell且不再L2归一化；训练要求原event cells为正时长，nonpositive即fail，不删后继续；重复frame index仍保留。通用kernel的零宽point fallback仅供合成边界测试，不属于本研究训练域。未来越crop亦fail，不clip。 | 高 | 是，读出操作正是固定对照，不应以近似措辞掩盖差别。 | 保留 | 保留原文。 |
| 目标段：“same mixed class-coverage seconds … Prefix support … full-output scoring” | 任务与误差 | 六头均用同一full-cell mixed targets，无过滤混合事件；prefix不进入训练cell但原N输出仍完整评分。不能把point与mean差异解释为目标密度变化。 | 高 | 是，保持监督、输入汇总及最终输出三个层次。 | 保留 | 保留原文。 |
| LOGO段：“Each transform/head excludes its held-out group” | 拟合隔离与暴露 | 每折的label和input-only白化都排除该组；同一组可训练其他折，因此不是全局不读任何留出标签。新145组LOGO不改旧n13折，870拟合不含6个all-real模型。 | 高 | 是，避免过强盲测声明及比较训练集混淆。 | 保留 | 保留原文和exposed-development范围。 |
| 数值段：“Record rank/tolerance … extrapolation convention” | 秩截断与冗余 | tolerance用float64 eps×原维d×max(1,lambda_max)，d不含bias。训练组中心协方差稳定组合；lambda_min<−tol必须失败，不能默默丢弃负特征值掩盖异常。零空间丢弃对留出是约定；近阈值秩判定可能破坏冗余不变性，训练期共线不能推出测试不变。 | 高 | 是，重复输入的罚项问题与未观测方向外推必须分开。 | 保留 | 保留原文，不宣传全局无条件不变性。 |
| 目标式：“sum … /D_g + ||Theta||²_F/2” | 权重与代价 | 数据项是group-normalized CE之和，D_g为该组参考支持秒；罚项分布由全部training event-cell时长组内归一、组间平均，包括零参考组。所有系数含bias受罚；零D组数据项为0，报告均值时undefined组不当0。 | 高 | 是，两套分母分别定义监督和平均logit能量，不能互换或称同一全参考时长。 | 保留 | 保留原文。 |
| 求解段：“acceptance uses a NumPy float64 objective/gradient recheck” | 固定后端与数值验收 | 根代理已据固定合成全尺寸objective/gradient检查选GPU torch float64：GPU0.01804秒、CPU0.08204秒、loss差0、gradient最大差5.55e−16；这些不是实际训练时长或真实任务指标。实际求解器为无bounds的L-BFGS-B，最终以NumPy float64重算gradient∞≤1e−6为准，仍要求optimizer success/finite，不能换backend重试。 | 高 | 是，区分求解实现与固定目标，并保留数值失败而非看效果调规则。 | 保留 | 保留当前固定后端和CPU最终验收；不宣称真实fit或协议冻结已经完成。 |
| 评价段：“Probability gains alone do not suffice.” | 研究目标 | combined-cell在每dataset须比两cell单源CE各低超过1e−9，combined-point解释汇总作用；完整目标按每cohort stable切换下降、correct_seconds≥baseline−1e−9及所有旧labelled/timing ID保留评估。中央匹配/稳定trim沿用0.1秒。CE改善不抵消原变化损失。 | 高 | 是，避免重复将概率改善当成序列改善。 | 保留 | 保留原文。 |
| 成本段：“3,480 segment forwards … approximately 15.54 GiB” | 完整成本边界 | 当前F缓存不存在，恢复需原forward schedule；payload仅segment+raw float32，headers、旧输出、训练副本与审计另计。solver运行时间未知，未宣称免费或端到端更快。按冻结前补充，当前probe复用旧chroma，所记成本不含原始projection提取；未来确认须另测完整两分支audio-to-interval成本，15.54GiB研究捕获workflow不代表部署推断。 | 高 | 是，静态规模估算和实测成本应分开。 | 保留 | 保留原文及solver未知。 |

## 三、综合建议

最终正文676词（根代理指定前瞻首句及冻结前必要成本范围补充；其余正文未改）。设计及数值审查完成，ready for freeze；协议SHA为350a2cc382b1be2dd396034ebc5fd3d08f7dc7728650d17d91c471660e0c4409。此后停止编辑，供联合测试及prepare绑定。保持训练输入估计和监督标签的折内隔离、六头相同输出单元及唯一候选；不因数值失败改变设置、不从消融中选择赢家。LOGO保证的是当前划分下的训练类覆盖可行性，少数类仅两个来源组仍限制多样性；它不撤销材料暴露、原网络的语料接触或既有参考语义限制。

固定功能罚项针对重复线性输入造成的系数罚项优势，但新头仍是有限线性读出；即使组合改善，也不证明独立物理线索或原pulse训练的因果责任。负面结果也不排除其他学习方法。全文不修改旧冻结内容、索引或已保存结果。发现的写作特征不能证明文本由 AI 生成。
