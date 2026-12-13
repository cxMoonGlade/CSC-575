# Structured-sequence protocol language audit

## 一、整体观察

按 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 轴组织 [前瞻协议](structured_sequence_protocol.md)，并以 academic-language-audit 检查。沿用已加载的核心、方法/实验、语言及课程项目体量规则。实际核对既有reference-path可行性笔记、n13分折/支持量/前缀和完整输出判据；新模型、目标与求解器规格来自根代理固定设计。根代理与独立审稿人已确认训练集中心化定义，协议为前瞻版本，实际源码/测试绑定和执行状态另记；没有执行或读取新结果。

论证把局部pair目标不相容与新的reference-time sampling目标连接起来，明确这是目标构造而非标签修复。条件损失比较和最终完整输出保护分别陈述，没有把概率损失下降写成识别成功。本文仅定义一项固定本地试验，没有新增外部overview论述。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 目标段：“sampling construction, not independence of true chords” | 概率语义 | 在互不重叠的cell支持时间内独立抽样会保持时间顺序；product q不是对真实音乐和弦独立性的假设，也不保证采到全部短和弦。 | 高 | 是，防止把构造分布当真实序列生成模型。 | 保留 | 保留原文。 |
| 目标段：“conditioned away, not marginalized” | 缺失支持 | 完全未知cell使训练块断开，部分未知时间被条件化排除；这与潜标签边缘化不同，正支持相邻cell也可能跨参考gap。 | 高 | 是，训练目标范围的必要限定。 | 保留 | 保留原文。 |
| 能量段：“All 24² transitions remain legal” | 允许操作 | 连续change能量不是旧hard gate，P不能禁止某些有序身份；E原始分数也不是观测似然。 | 高 | 是，明确与旧局部约束失败的区别。 | 保留 | 保留原文。 |
| 中心化段：“prediction uses the frozen training mean” | 对照与信息隔离 | 固定.5中心可能让训练边上的非零常数P通过beta/gamma分摊降低ridge；冻结前改为有限训练块内边按1/D_g归一加权均值，消除此常数方向混杂。缺失x=0；无有限训练边mu=.5、gamma=0并记录。没有使用留出输入、结果或新缩放。 | 高 | 是，事前固定模型坐标修正，不是看效果调参。 | 保留 | 保留原文。 |
| 损失段：“D_g counts positive-support cells” | 分母 | 新目标按有支持cell数量归一，不沿用n13支持秒分母；所有block/record纳入group，组loss求和而非平均后再加罚。 | 高 | 是，决定损失和固定正则的尺度。 | 保留 | 保留原文。 |
| 输出段：“Prediction does not reset at reference-dependent block boundaries” | 真值隔离 | reference块仅用于训练/评价loss，full-record预测不能借GT知道何处断开，中心mu只用训练组。 | 高 | 是，防止训练处理变成真值辅助解码。 | 保留 | 保留原文。 |
| 评价段：“after every single valid-group omission” | 固定检验 | 只对已保存OOF组loss删一汇总，不重拟合或事后选组；至少两组，undefined保持null。 | 高 | 是，限制单组支撑而非显著性保证。 | 保留 | 保留原文。 |
| 末段：“not a continuous-time path likelihood or a duration/change guarantee” | 结论尺度 | primary为条件支持块expected NLL/cell；完整稳定切换/正确时长/所有旧ID保留是另外的原目标判据，失败时不查看输出效果找赢家。 | 高 | 是，与预定执行顺序一致。 | 保留 | 保留原文。 |

## 三、综合建议

保持短协议、一个共同chain family及一个gamma=0对照。中心化修正发生在任何真实拟合之前，所有其他科学定义不变。协议已完成该项措辞同步并停止编辑，交根代理后续源码/合成测试绑定；未声称这些执行阶段已经通过。索引、旧冻结文件和progress.json均未修改。

发现的写作特征不能证明文本由 AI 生成。
