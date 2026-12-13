# Edge-reliability protocol language audit

## 一、整体观察

审阅 [前瞻协议](edge_reliability_protocol.md) 全文及 [写作计划](edge_reliability_writing_plan.md)。使用 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 轴和 academic-language-audit。实际重读原比较计划、onset_mechanisms及其root诊断、n11/n12协议和结果、n21/n22结果；仅查看既有n12汇总中受限的结构与人口计数，没有读取新联合结果或执行评分。设计依据根代理固定规格，数据字段与实现代理同步，独立审稿人核对了继承top-set与两种归一化语义。

核心论证从既有同边身份/时间机会转向同边可靠性关联。正文明确主检验、唯一对照、分层平均和失败条件；次级身份分析不能代替主检验。不引入文献overview主张，因此没有新增综述引用需求。本次语言审查不构成未来数值执行或完整审计通过。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“already found correct identities at some reference-matched neural event edges” | 研究增量 | n12已存在同边机会；本次问题是与神经自身单一margin对照的关联，不能把重复可用性库存写成新方法。 | 高 | 是，必要的研究链条定位。 | 保留 | 保留原文。 |
| 观察段：“max−1e−12 top-set tolerance”及主段“top set contains only one pair, a change” | 数值定义 | 继承singleton top set不同于exact argmax；AUC的score ties才是exact。正文将两者分开。 | 高 | 是，决定哪些边进入固定观察角色。 | 保留 | 保留原文。 |
| 观察段：“renormalized cell-chroma means”／“original event inputs” | 表示一致性 | n11 P rank来自12维池化后再归一化chroma距离，n12 N/S身份来自原24维端点分数；共用cells不等于同一归一化。 | 高 | 是，避免将rank与身份分数混为一物。 | 保留 | 保留原文。 |
| 主检验段：“Every other targeted N pair is negative” | 负例完整性 | 负例含匹配真变化处身份错误及稳定区的假变化；null target仍保留但不强行赋正确/错误。 | 高 | 是，同边比较所需的评价定义。 | 保留 | 保留原文。 |
| AUC段：“Average defined record AUCs equally within each source group” | 分母与依赖 | 先record再source group再dataset；两分数使用同一mask，undefined保留null，不能移植n22分母或声称独立显著性。 | 高 | 是，权重顺序影响统计量。 | 保留 | 保留原文。 |
| 次级段：“It cannot rescue A”与“All-grid matching differs from original-path matching” | 主次与身份范围 | B仅描述，不能失败后晋升；局部target正确不等于保留原完整输出的匹配IDs。未匹配参考也不能推出附近无event。 | 高 | 是，防止两种评价任务互换。 | 保留 | 保留原文。 |
| 末段：“does not establish information beyond full E or a safe editing policy” | 推论界限 | 唯一N margin对照不能控制完整E；没有新path或编辑后果评价，关联不能直接支持安全删改。 | 高 | 是，与允许操作范围一致。 | 保留 | 保留原文。 |

## 三、综合建议

维持一项固定主检验与一项描述性次级分析，不按新结果更改分数、方向、筛选或窗口。旧参考身份和所有缺失/未定义行保留在完整记录；运行和存储成本单列，旧缓存提取不算免费。协议为前瞻草稿，输入绑定和实现核验仍在进行，尚无新结果可作结论。

发现的写作特征不能证明文本由 AI 生成。
