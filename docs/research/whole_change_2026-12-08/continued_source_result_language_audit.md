# Continued-source result language audit

## 一、整体观察

审阅 [continued_source_result_note.md](continued_source_result_note.md) 全文及三行post-2秒准确率表，沿用 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由。实际读取evaluation/summaries.json的九个总体方法/条件结果及native/oracle正确性汇总、完整审计run.json和costs.json，以及interpretation/analysis.json的共同native转移、oracle转移、tuning/分数相等性和全部early native错误记录。还读取重组run.json并核对独立审查代理提供的外部与inline计时。

主张限定在固定构造影响神经决策、P在两个指定读出层面保持目标身份。稿件没有把743/768处正确扩成完整P路径全对，也没有把oracle的较大变化写成原生预测收益。未训练新方法、调整条件或提出A2例外规则；没有新增领域overview或外部论文评价。论证和术语见 [writing plan](continued_source_result_writing_plan.md)。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“at all 743 matched new-source events and all 768 common-window probes” | 正确性范围 | 25个新事件漏检保留；P完整post-2准确率仍低于100%，不能泛称所有P输出正确。两个读出层面均没有E-only或both-wrong案例。 | 高 | 是，分母和任务范围决定该结果能否支持来源选择。 | 保留 | 保留原文。 |
| 表前：“not whole-clip accuracy or correctness at a selected event” | 指标定义 | 三方法×三条件表为完整新源区间的正确时长比例，独立于matched-new点读出；full表保留在链接中。 | 高 | 是，避免点身份正确与持续时间准确率混用。 | 保留 | 保留原文。 |
| 配对段：“246 pairs … three … 245 pairs … two … one” | 检测机会与分母 | retain/at共同匹配246对仅3改正；at/early共同匹配245对2改正1新错。未将各条件全部256对直接当相同检测机会，漏检不被oracle补齐。 | 高 | 是，保留真正可配对的native变化及未匹配记录。 | 保留 | 保留原文。 |
| 配对段：“13/1 and 27/1 … not native accuracy gains” | Oracle与预测 | 固定2秒E pulse读出变化大于native事件处变化；它没有成为新预测网格，也不是部署时识别收益。 | 高 | 是，避免用人工指定时刻夸大方法改善。 | 保留 | 保留原文。 |
| tuning段：“This association does not isolate tuning” | 因果归因 | at/early原44.1k后段相同，70对tuning与P分数都变，186对都完全相同；该共现没有独立关闭tuning或重采样，不足以唯一归因。 | 高 | 是，保留实测关系及整条处理链边界。 | 保留 | 保留原文。 |
| 反例段：“One followed F minor, while the other repeated A♯ minor.” | 机制识别 | 两例均以ibanez_A2_minor_01为新源、都输出F:min；其旧源分别F:min和A#:min。仅一个输出等于旧源标签不能证明余音或memory是必要原因，也不能据此排除所有上下文作用。 | 高 | 是，使用完整两例检查解释，而非挑成功个案。 | 保留 | 保留原文。 |
| 完整指标段：“459 whole-clip stable switches … zero after 2 seconds” | 人工静音的评价语义 | early gap仍按最近触发源标注；PV输出N及恢复产生全片切换，而新源区间无stable切换。不能将459当新源错误。 | 高 | 是，公开完整与局部指标不同的原因，不隐藏完整评分。 | 保留 | 保留原文。 |
| 成本段：“recorded experiment costs, not complete historical research costs” | 成本覆盖 | core80.42含0.02失败启动，审计7.68；正式重组0.07、早先inline仅内部wall0.049884另记。内部phase不能再加进process总量，也不虚称覆盖此前全部研究/冻结成本。 | 高 | 是，来源复用不等于缓存P推断，新混合完整做特征和神经推断。 | 保留 | 保留原文。 |

## 三、综合建议

保留“固定干预有影响”和“还没有可靠来源选择证据”之间的区分。三条件不是纯余音分离实验，完整和弦相加也不是单吉他换指的物理模型；没有P错误或双方皆错的对照，不以重复曝光条件替代新确认。

完整配对、错误案例、条件与方法指标留在JSON中，主文只保留最短实证链和一个小表。正文535词（空白分词，含表），三个结果文档的8个本地链接和三个索引的82个本地链接均有效。continued_source协议SHA核对未变；文稿与索引修改不触及任何冻结协议、程序或测试。发现的写作特征不能证明文本由 AI 生成。
