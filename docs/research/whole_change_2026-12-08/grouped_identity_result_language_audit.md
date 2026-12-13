# Shared-scale result language audit

## 一、整体观察

审阅 [grouped_identity_result_note.md](grouped_identity_result_note.md) 全文及六行结果表，沿用 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由。实际读取冻结协议、evaluation/summaries.json 中两种真实来源和构造总体的三模型及原神经输出汇总、primary CE contrasts、prediction/evaluation 完成标记，以及18份拟合报告的验收状态和数值残差。随后读取独立审计 run.json 和外部计时：审计通过，核验13614个输入文件、18个原拟合、3366个模型输出、1122个原输出及716行汇总，未重新优化或提取声学特征。语言审查本身未另行复算完整逐文件匹配。

主线区分概率预测与完整序列目标。表格并列全部三个固定模型，保留原有 labelled 和 timing 身份损失，正文解释净匹配上升为何不等于原有变化被保留。构造检查保留 P-only 更好的硬输出，没有把融合描述为普遍优于单来源。没有新增领域 overview、外部论文评价或一般学习有效性断言。

附加解释完成后，读取 interpretation 的六行汇总及其独立审计。该复核逐 cell 重建类别、精确并列、mixed targets、损失与可加性，覆盖418个真实文件、38567个cells、1683个hash；未重新拟合。Klangio 22995个标签未变cell贡献CE差−0.014277，464个改选投影最高分的cell贡献+0.008376并净损88.784736秒，18个第三标签cell贡献−0.000104并净增1.628770秒。主文只保留这一机制分解的一句解释，未把第三标签当作此次损失的主因。

位置按自然段与表格定位；术语、证据分配及篇幅见 [writing plan](grouped_identity_result_writing_plan.md)。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“reduced group-held-out cross-entropy relative to both calibrated single sources” | 比较范围 | 两来源 primary contrasts 均小于负的数值容差；比较对象是同折、同训练目标和固定惩罚的单源模型，不是未校准分数或新确认集。 | 高 | 是，明确有限开发比较，未宣称总体泛化优势。 | 保留 | 保留原文。 |
| 第2段：“Training used reference coverage; prediction used only scores and fitted scales.” | 监督与推断边界 | 系数训练允许标签；每个折外预测模型排除自身来源组，预测函数只用 E/P 和系数。不能写整个拟合流程从未读过折外组标签。 | 高 | 是，避免将监督学习误写为无监督或偷看自身参考。 | 保留 | 保留原文。 |
| 表格：“Lost labelled / timing identities” | 目标保留 | 双源分别丢 Klangio 34/31、IDMT 20/26 个原有匹配；净匹配数不能替代这两个损失量。 | 高 | 是，直接对应保留真实变化的研究目标。 | 保留 | 保留原文。 |
| 第4段：“76 new matches do not restore those lost identities.” | 净增长解释 | IDMT labelled 原467，丢20、新76、总523；这是真实存在的局部增益与损失并存，不能只报总数增加。 | 高 | 是，解释不同指标，不是否定所有收益。 | 保留 | 保留原文。 |
| 第4段：“CE improved over E-only in 34 of 81 performances and worsened in 47.” | 组间异质性 | 从两模型的81组 CE 按组配对重算，改善34、变差47、数值并列0；总体均值下降不等于多数演奏受益。 | 高 | 是，保留总体改善同时说明分布，没有按结果筛组。 | 保留 | 保留原文。 |
| 构造段：“P-only had higher accuracy … fewer stable switches … more labelled matches” | 对照完整性 | 构造 E+P 相对神经输出改善，但 P-only 的99.5503%、0次、703个均优于 E+P 的99.3951%、2次、686个。 | 高 | 是，排除融合普遍优越的过度解释。 | 保留 | 保留原文。 |
| 范围段：“All material was already exposed” | 数据边界 | 418真实文件按来源组折外拟合，704构造不训练；这不撤销前期设计暴露或原网络训练来源。 | 高 | 是，限定开发证据，不额外声称新的盲测。 | 保留 | 保留原文。 |
| 范围段：“CE gains mainly to cells with unchanged labels” | 概率收益与身份选择 | 逐cell分解显示，Klangio均值CE下降主要来自标签未变处；改选投影argmax的cell总体损失正确时长。不能据平均CE改善宣称已学到身份互补选择。 | 高 | 是，用已核验分解替代泛化的“有用概率信息”表述，不否定IDMT实际身份增益。 | 改写（已用） | 保留现句及完整分解链接。 |
| 成本段：“the independent audit took 8.10 seconds and passed checks” | 状态与成本 | 实际 run.json 为 passed，GNU time exit0、8.10秒；缓存 prepare/fit_predict/evaluate 为2.38/9.22/7.19秒。审计核验原拟合目标、梯度与KKT，未重新拟合；也未裁定4013标注争议。 | 高 | 是，完成核验后更新状态，未把结果核验成功等同于研究目标达成。 | 保留 | 保留原文。 |
| 成本段：“with two earlier audit-script failures retained” | 完整成本与审查状态 | 解释运行2.22秒、正式独立复核15.46秒；此前两次临时只读脚本误用key，tool wall分别0.37406111/0.37141892秒，独立process/CPU成本不可重建。未改producer，也未称附加审计首次通过。 | 高 | 是，短句和审计链接保存失败记录，不在主文重复操作流水。 | 保留 | 保留原文。 |

## 三、综合建议

保留两种数据集与三个模型的紧凑表格，用有限文字连接概率增益、硬输出损失和原研究目标。完整 group/record 数据通过本地链接保存，不将相关声道、速度和构造视为独立重复。26个零支持文件与4013标注疑点保持原样。

当前主张只约束这一个固定全局尺度模型族。未提出依据本次结果调惩罚、阈值、特征或重跑优化；尚无方法达到减少假切换并保留原有真实变化的共同目标。独立审计完成后已更新成本与验收状态。

正文575词（空白分词，含表），四个新文档的8个本地链接均有效；三个索引另核72个本地链接，全部存在。没有修改冻结协议、程序、预测或评估结果。发现的写作特征不能证明文本由 AI 生成。
