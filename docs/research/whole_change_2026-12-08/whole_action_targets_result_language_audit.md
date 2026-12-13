# Whole-action target result language audit

## 一、整体观察

沿 nature-writing 的 manuscript / algorithmic / experiments / en / generic 轴组织 [结果正文](whole_action_targets_result_note.md)，按 academic-language-audit 独立检查表述。实际读取冻结 R2 summaries.json、审计 recomputed_summaries.json 和 run.json；确认全部155汇总行及145留出覆盖行逐值一致，只输出 dataset 标量与必要覆盖统计。完整独立审计首次通过：3580 input hashes、1955动作全部重算、正确时长差及 mixed target 差均为0。审计共享中央 reference matcher，但没有调用 producer 的 edit/target/trace/summary kernels；本语言审查没有再评分。

正文只呈现参考辅助目标的差异与覆盖，不把数据表当成预测时可用互补。独立末审已将保护对象明确为原 matched reference identities，避免读成原E漏掉的参考变化也须被保留。完整动作保护与时长收益不同是既有逻辑要求，本库存给出其在这些材料上的实际数量，不宣称算法创新。零支持、混合支持和4013原标注保持不变，没有新模型或联合动作。最终局部核对补明4013参考有效性未决、失败判据的数值容差，以及旧37项中包含一个构造案例；没有改动实验定义或结果。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“select different actions” | 实证目标差异 | K 55个duration-gain有28个丢ID，IDMT250个有29个丢ID；完整保护不是时长标签的同义改写。不能据此声称已经学到选择。 | 高 | 是，量化原研究标准的重要区别。 | 保留 | 保留原文和预测能力未测限定。 |
| 范围段：“Each action independently changes … B … to … A” | 操作对象 | 所有1955动作均从原E单独执行B→A；922复用、1033补齐，独立审计全部重构。不同于此前允许重标第三类的full-state动作。 | 高 | 是，防止混用旧37动作结论。 | 保留 | 保留原文。 |
| 定义及表：“Strong actions (groups)” | 标准与依赖 | K34强目标来自8组、826失败来自48组；IDMT337来自38组、544失败来自49组，214中性。两类group集合可重叠，不作独立重复或相加总组数。 | 高 | 是，计数和组覆盖同时报告。 | 保留 | 保留括号中的来源组数。 |
| duration段：“Even requiring nonloss … fewer stable switches” | 原匹配保护 | K24、IDMT46仍丢原labelled或timing IDs，净匹配不可补偿；0.1秒中央匹配定义沿用原标准。 | 高 | 是，针对旧错误目标的实际后果。 | 保留 | 保留原文。 |
| gate段：“only 4 of 34 … 19 of 337” | 机会覆盖与成功区分 | 旧资格共13K/23IDMT，其中强4/19；门外强30/318。门外存在正例不等于门外均可用，也36 natural opportunities 与37 full-state case集合大量重叠；差别在后一库存还包含一个构造及不同动作。正文已澄清范围而非暗示case互斥。 | 高 | 是，直接回答目标是否超出旧gate。 | 保留 | 保留完整计数范围及结果链接。 |
| 覆盖段：“target availability, not statistical adequacy or predictability” | 外推边界 | 145次留组均在剩余同dataset组保留正/负两类，但未拟合分类器、未测分组泛化，所有材料已暴露。 | 高 | 是，不用最低覆盖条件代替可学习性证据。 | 保留 | 保留原文。 |
| 末段：“14.87 seconds” | 成本范围 | R1 stages2.56、R2 stages5.89、audit4.78共13.23；三次source-bound tests合1.6350246761秒，已记录总和14.8650246761秒。旧提取/旧评分/未计时开发不包含，嵌套计时不重加，不称 elapsed 或部署成本。 | 高 | 是，主文简短而成本边界明确。 | 保留 | 保留最终外部成本补充链接。 |
| 两索引：“predictability remains untested” | 状态同步与体量 | docs/research/README.md 新增短目标库存入口，results/README.md 压缩原 cell/cross-readout 接续并加目标结果链接。保留原确认失败及前两读出试验失败，未把本目标库存列为方法成功。 | 中 | 是，简短结果入口不复制长研究过程。 | 保留 | 保留两个本地入口。 |

## 三、综合建议

正文336词，保持一张短表与原目标差异的最短证据链。将R1 schema修复留在链接附录，不挤入科学主段；不要提出新的阈值或挑选动作案例。两处索引只添加目标库存完成与尚未证明可预测的短链接。所有冻结协议、源码和动作记录不改。

发现的写作特征不能证明文本由 AI 生成。
