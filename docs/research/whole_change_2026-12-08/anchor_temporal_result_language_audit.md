# Anchor-temporal result language audit

## 一、整体观察

审阅 [结果笔记](anchor_temporal_result_note.md) 全部正文及其数据链接，实际读取固定 protocol、完成标记、独立 audit/run.json、九组 distribution_summaries 和1122份逐文件 annotation 记录。针对535/501计数、完整窗支持126个、37旧动作的23/6/8分类、三次时长增益仍丢失timing身份、原始端点中位数和4027个案，另作只读逐条汇总核对。未重新提取音频或FFT，未审阅整个项目论文。展示全部37个旧动作的图已由主流程生成并目视核验；本审查核对图注与数据含义，颜色只表示正确时长变化，黑圈标记原匹配损失。

沿用指定 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由和核心写作规则；术语与证据分配见 [writing plan](anchor_temporal_result_writing_plan.md)。论证为“有事件层面的时间信息 → 支持几何和样本集中限制 → 低变化不能决定替换标签”，没有把描述性诊断写成已验证的新方法。正文未见集中套话、机械重复或夸大创新。

以下位置按正文自然段自编号，图注单列；引用均来自实际稿件。本文仅讨论自身固定诊断，没有新增领域overview或综述性主张，未声称完成三篇综述核验。独立审计的实际深度与其限制保留在末段。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 第2段：“Among 535 reference-matched event edges inside unchanged neural runs, 501 corresponded to changes the original chord sequence had not matched by timing.” | 定义与证据边界 | 535来自原始事件网格的一对一参考匹配且edge type为internal；其中501个原timing身份未匹配。保留两种定义，避免把所有几何位于run内的参考变化都称为漏检。 | 高 | 是，数字差异体现必要的匹配定义，不是冗余。 | 保留 | 保留原文。 |
| 第2段：“they leave the added decision value of raw spectra unestablished” | 结论强度 | raw/projected分布描述接近不等于统计等价，更不构成方法准确率试验；此句只陈述未建立新增决策收益。 | 高 | 是，限定与当前诊断证据相符。 | 保留 | 保留原文。 |
| 第3段：“their contributing windows crossed event-cell boundaries” | 支持范围 | 全41930个own-grid full视角边都涉及跨事件cell的名义窗支持；去除跨窗后只有10830个边有限，535类中126个有限。限定防止把全窗结果误读成独立cell内证据。 | 高 | 是，属于改变结果解释的测量条件。 | 保留 | 保留原文。 |
| 第3段初稿：“The remaining Klangio matches were concentrated…” | 范围清晰度 | 后续只列三个Klangio组，笼统的remaining可能被理解为穷尽全部组。改为逐个明确列出的组，完整九组仍由链接提供。 | 中 | 是，原句是正常概括，但范围可以更准确。 | 改写（已用） | The two surviving internal matches in the latest Klangio group both came from `4018`. The older twelve-performance confirmation had 15, all from `4028`; eight of nine in the onset-confirmation group came from `4025`. |
| 第4段：“Three duration gains still lost original timing matches in `4013`.” | 结论一致性 | 23个时长增益动作中的3个仍各失去一个旧timing身份；不能把gain类别命名为safe edits或overall improvements。 | 高 | 是，必要的结果限定；图中也须保留该区别。 | 保留 | 保留原文。 |
| 第5段：“Low measured change did not establish that C was the appropriate replacement.” | 机制归因强度 | 4027正确F中段的两个原始距离rank很低，删除却有害；全窗混合仍存在，不能把低测量变化升级为真实声学连续保证，也不能推出所有连续性方法不可能。 | 高 | 是，精确限定为该诊断的观测和该替换决定。 | 保留 | 保留原文。 |
| 图注：“Each point represents one old action; points are dependent.” | 统计单位与证据边界 | 37动作来自相同来源组的声道、速度、构造变体等，不能当作37个独立重复；23个绿色时长增益中3个仍带匹配损失。 | 高 | 是，图的正确读取条件；颜色不代表整体方法成功。 | 保留 | 保留原文。 |
| 最后成本段：“it did not independently re-extract the raw FFT” | 审计深度 | 独立审计明确raw_extraction_repeated=false，检查的是保存向量一致性、支持几何、投影pooling和注释关联。 | 高 | 是，避免把完整结果审计写成独立重复声学提取。 | 保留 | 保留原文。 |

## 三、综合建议

已修正第三段枚举范围，且在首段说明rank为0–1尺度。保留535与501的区别、完整窗支持减少、来源集中、时长增益仍损失timing身份以及4027反例，这些均改变主要结论。端点中位数只出现一次；完整九组分布与逐文件轨迹由链接保留，不在正文堆表。

图注已补颜色、黑圈和点的含义，明确动作之间非独立；不重复正文中位数。正文的“未建立raw新增决策收益”不是raw与projection等价或任何方法都不可能成功的声明。本次没有待补的外部文献主张，也没有依据当前诊断设定阈值或候选规则。

计时均为该诊断的阶段成本，投影缓存被复用；未将它们与完整方法推理成本比较。最终稿550词（空白分词，含标题和图注），全部本地链接存在，无待补占位。发现的写作特征不能证明文本由 AI 生成。
