# Research index language audit

## 一、整体观察

沿用 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由及 academic-language-audit，仅审查根 README、results README 和 whole_change README 中本次加入共享尺度结果的句子或表行。依据为已定稿 [结果笔记](grouped_identity_result_note.md)、两来源总体汇总和已通过的独立审计。没有新增领域 overview 或外部文献评价。

三处索引保留210文件确认失败及其原数值，将新结果接在时间和身份诊断之后。简述固定尺度组合的交叉熵改善与原有变化匹配损失，不重复完整表格，也不宣称学习方法普遍无效。

后续状态一致性核对只更新根 README 的 Final goals 段旧句和一行 Dec. 4–8 milestone。实际读取 strumming_comparison 的已完成比较与成本说明，区分“模型比较已完成”和“可靠融合目标尚未达成”。Related Work、参考文献及既有综述段均未改动；未把尚未执行的 disagreement-choice study 写成结果。

分歧选择R2完成后，追加核对其 [结果笔记](disagreement_choice_result_note.md) 和完整结果审计，再将三个索引接续到此次结果。上段“尚未执行”描述前一次状态修正当时的范围；本轮R2已有完整输出及通过的审计。保留全部先前负面结论，里程碑仅将共享尺度诊断概括为已完成的固定学习诊断，不称候选达到研究目标。

continued-source诊断完成后，核对其 [结果笔记](continued_source_result_note.md)、完整条件汇总与独立审计，增加三个索引入口。明确新增768混合来自已暴露源，不合并进此前1122个实例的计数；“P无错误”仅限定诊断读出，完整输出仍含错误。已有确认和学习失败结果均保留。

overlap-context诊断完成并通过全审计及第三类独立重组核验后，核对其 [结果笔记](overlap_context_result_note.md)。根README原whole-excursion长段压成两短段：保留210文件确认的两来源结论、原数值、删除短暂正确中段的机制，以及尚未完成的研究问题；细诊断链转留whole_change索引。results总索引缩短为入口与材料范围，不将418自然文件重复算成新材料。原第七音研究、Related Work与参考文献均未改动。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 根 README：“improved cross-entropy in both datasets but lost original change matches” | 评价目标 | 两来源 group CE 均优于两单源；Klangio和IDMT分别丢原labelled/timing身份34/31与20/26。概率改善不能抵消身份损失。 | 高 | 是，直接连接本次结果与持续研究目标。 | 保留 | 保留原文。 |
| whole_change README：“its audit passed” | 核验状态 | 独立审计核验原拟合、折隔离、预测、完整身份trace和汇总；通过指保存结果可信，不是候选方法达标。前句仍明确身份损失。 | 高 | 是，链接提供核验范围，不扩大科学结论。 | 保留 | 保留原文。 |
| results README：“studies retain all 1,122 exposed instances” | 数据暴露与用途 | 418真实录音用于来源组折外比较，704构造从未进入训练，只作机制检查；exposed保留开发范围，详细分工由链接说明。 | 高 | 是，避免将整个数量当新确认样本或全部训练量。 | 保留 | 保留原文。 |
| 根 README 原句：“Comparison with a frozen recent model remains open.” | 状态一致性 | Klangio冻结模型比较已经完成，原句与README顶部和保存研究冲突。修正为比较完成、后续融合尚未同时满足假切换、真实变化与准确率目标。 | 高 | 否，这不是保留历史结论所需的措辞，而是过期完成状态。 | 改写（已用） | The comparison on Klangio using a frozen joint-model checkpoint is complete. Subsequent studies have yet to establish a combination that reduces false switches while preserving true changes and accuracy. |
| 根 README milestone：“Dec. 4–8 … fixed shared-scale learning diagnostic.” | 完成工作范围 | 新行只概括已完成的比较、互补分析、whole-excursion确认和共享尺度诊断；没有包含尚未执行的新候选选择学习。 | 中 | 是，用短行补齐日期与工作状态，不重复长实验过程。 | 保留 | 保留原文。 |
| R2更新，根 README：“a fixed learner for source disagreements also lost original matches and increased stable-region switches” | 真实变化与方法边界 | 唯一主候选both在Klangio丢49/30个原labelled/timing身份，IDMT丢50/29；stable分别增加83和372。只陈述已完成固定族结果，未扩大为学习无效。 | 高 | 是，补入结果而不覆盖n13及210文件确认的失败。 | 保留 | 保留原文。 |
| R2更新，whole_change：“its audit checked all eight outputs” | 核验与结果区分 | R2全审计通过并覆盖8976输出/指标/身份trace；原R1数值失败和两次独立成本仍由结果笔记保留。审计通过不代表两来源序列目标通过。 | 高 | 是，链接提供完整核验范围，正文仍保留方法失败。 | 保留 | 保留原文。 |
| continued-source更新，根 README：“no projection-error cases at its diagnostic readouts” | 证据范围 | 743个matched-new事件与768个共同窗P读出均为新标签，但完整P路径仍错；缺少P错误反例，不能宣称已得到可靠selector。 | 高 | 是，索引保留读出范围，而非将整个projection输出说成全对。 | 保留 | 保留原文。 |
| continued-source更新，results README：“768 additional mixtures from exposed sources” | 材料与泛化 | 新音频是固定渲染，88源已暴露且依赖；不是此前1122实例的一部分，也不是独立新确认。 | 高 | 是，同时交代新增实例和继承的暴露范围。 | 保留 | 保留原文。 |
| overlap更新，根 README：“two changes lost both labelled and timing matches” | 压缩后的完整结论 | 保留IDMT1182→1177、Klangio55→51、两种原匹配均失去两次变化、94.8900%→94.7915%和三次第三和弦分配均错，未以篇幅压缩淡化确认失败。 | 高 | 是，关键失败数字和机制仍直接可见。 | 保留 | 保留原文。 |
| overlap更新，根 README：“outside the two original argmax candidates” | 候选与分数信息边界 | 参考支持可出现在原两argmax之外，但并未证明超出原完整24维分数的独立信息；结果笔记明确此限制。 | 高 | 是，正证据限定为候选身份，不写已找到可靠度。 | 保留 | 保留原文及结果链接。 |
| overlap更新，whole_change：“different benefit/harm patterns across datasets and margin strata” | 关联与方法 | Klangio core支持P多为负例且集中；IDMT总体较有利，但固定低E高P格不比keep_E富集，低E低P仍有差异。没有据此新增预测路径或选择规则。 | 高 | 是，压缩保留异质性，不称没有信息或方法成功。 | 保留 | 保留原文。 |
| overlap更新，results README：“reuses all 418 natural recordings” | 暴露材料 | 自然录音来自既有研究，38567事件原样复现；不是新确认，也不与先前1122实例及768新增混合累加为独立样本数。 | 高 | 是，索引只标材料复用与研究阶段。 | 保留 | 保留原文。 |

## 三、综合建议

索引只提供完成状态与结果入口；方法、折设置、单/双源对照、旧身份损失、构造依赖和缓存成本均留在结果笔记与完整记录。初次三索引更新核对72个本地链接；本次状态修正增加2个研究链接，当前74个本地链接均有效。没有改动冻结代码、协议或实验产物。保持研究目标尚未达成的表述。

R2索引更新另增加4个链接，三索引现有78个本地链接均核对有效。只追加已完成分歧选择结果与审计入口，不提出下一候选或参数变化；各原冻结协议和source均未改动。

continued-source索引更新再增加4个链接，三索引目前82个本地链接均有效。另在里程碑加入已完成的固定混合诊断，没有写新方法成功、模型泛化或下一项实验计划。协议、程序和测试未修改。

overlap-context更新将主README的whole-excursion长段压成两短段，并缩短results总索引的长表项；详细既有结果仍可从whole_change索引逐项访问。合并重复入口后，三索引现有79个本地链接均有效；此前72/74/78/82是各历史版本的检查数量。本次结果正文599词及其配套文档检查通过，overlap冻结协议SHA未变。没有修改原第七音研究、实验代码、冻结文件或预测结果。

发现的写作特征不能证明文本由 AI 生成。
