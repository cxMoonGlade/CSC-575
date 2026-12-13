# Disagreement-choice protocol language audit

## 一、整体观察

审阅 [disagreement_choice_protocol.md](disagreement_choice_protocol.md) 全文、模型与损失公式，沿用 nature-writing 的 manuscript / algorithmic / method + experiments / en / generic 路由。实际参照前一已冻结共享尺度协议、已完成结果笔记，以及实现代理同步的候选、margin、支持分母、初始化、求解器和对照定义。独立数学及文字复核完成，已补明结构假设、等代价决策、候选覆盖限制、原n13分数关系和各自有效组分母。定稿发生在真实拟合前，未把拟议方法写成已验证结果；代码和测试由主流程另行验收。

论证从已观察的完整序列失败出发，学习两个分歧候选的相对正确性。稿件没有把 n13 折外标签未变处的 CE 分解误写成训练梯度由 agreement 主导，也未声称获得新声学信息或时序结构。方法、允许监督、推断输入、失败条件、全输出目标和缓存成本均有明确范围。没有新增领域 overview 或外部论文评价。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“does not establish which cells dominated training gradients” | 证据边界 | n13 的分解是折外 CE 变化与硬标签变化，不是训练梯度归因。 | 高 | 是，避免将后续设计动机包装为已证明的训练病因。 | 保留 | 保留原文。 |
| 候选段：“The signs impose monotonic trust in each margin.” | 结构假设 | 非负w和固定符号规定对margin的单调依赖；没有实验或校准保证说明margin本身就是可靠confidence。 | 高 | 是，将初稿的confidence措辞改成明确假设。 | 改写（已用） | 保留现稿。 |
| 监督段：“A single-margin learner … is not a single-source recognizer” | 对照命名 | a 和 b 均来自两种原分数；只去掉一个 margin 不会去掉另一来源提供的候选身份。 | 高 | 是，防止将消融结果误作单/双来源输入的完整比较。 | 保留 | 保留原文。 |
| 损失定义：“all event cells” | 分母与加权 | Dg 沿用整个组的原 event 支持秒，包含 agreement 和其他参考类别；不能替换为分歧或两候选支持秒。 | 高 | 是，直接决定学习规则，可复现所需。 | 保留 | 保留原文。 |
| 概率解释：“q conditions on the reference belonging to the pair” | 模型输出含义 | 两候选都错误时没有候选监督，但仍完整评价且不能恢复候选外真类；q 不能当作选中标签的无条件正确概率。0.5界限对应两候选错误时长等代价，实际用s比较、tie E。 | 高 | 是，明确条件化与决策代价，没有从本次结果选阈值。 | 保留 | 保留原文。 |
| 拟合段：“When A=B=0, candidate supervision is absent”及单边零支持句 | 失败条件 | 双边正支持及有限特征保证有限极小值，但未保证参数唯一；双边零是无监督、不识别，单边零是截距发散而infimum不被有限参数达到。两种失败不能混称没有有限最优。 | 高 | 是，按独立数学审查区分失败原因，固定规则均不拟合。 | 改写（已用） | 保留现稿分情况表述。 |
| 对照段：“taking min(a,b) on exact ties” | 比较混杂与数值规则 | root最终规格要求先用原计算顺序形成full logits再限制候选，exact tie保留原class index；新learner则偏向E。没有用代数差值的浮点计算替代原logits，也记录并列影响。 | 高 | 是，使对照复现候选限制而不额外改变原并列约定。 | 改写（已用） | 保留原logits与两种tie规则。 |
| 对照段：“n13 already compares betaP dP−betaE dE” | 已有信息与新学习规则 | 新s没有增加声学或时序可观察量；它更换候选监督、限制候选并加入截距。代数关系不替代原logits的浮点计算规则。 | 高 | 是，准确陈述设计变化，没有声称新信号或已验证创新。 | 保留 | 保留原文。 |
| 评价段：“NLL/Dg … NLL/sum(tja+tjb)”及“Average each loss over its defined groups” | 次级损失含义 | 训练风险分母包括全组event支持；conditional CE只以两候选支持为分母。Dg为零时两者均undefined，Dg正而候选支持零时风险0、conditional undefined；各mean只排除自身undefined组。四learner和restricted control有binary概率，其余三对照为null，不能给确定选择虚构有限CE。 | 高 | 是，两个统计量目标和定义域不同，必须分别保留。 | 保留 | 保留原文。 |
| 评价段：“net match increases cannot cancel losses” | 目标一致性 | 研究目标要求保留每个原 labelled 与 timing 身份，次级 binary CE 或匹配净增长不能替代。 | 高 | 是，接续既有冻结判据，不根据新结果改变成功标准。 | 保留 | 保留原文。 |

## 三、综合建议

保持四个固定 learner、24次拟合和唯一主候选，不从消融结果中另选胜者。正文集中在两候选决策、监督权重、完整输出和可归因的对照；完整来源绑定与执行记录由主流程保存。协议内容已完成执行前复核，首句只表示规格在拟合前固定，执行状态由实验产物记录，不随以后状态变化重写协议。本次未执行研究、改动既有冻结材料或宣称研究目标完成。

协议787词（空白分词），两个文档内3个本地链接已核对且均有效。发现的写作特征不能证明文本由 AI 生成。
