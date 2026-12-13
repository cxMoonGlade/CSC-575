# Action-evidence result language audit

## 一、整体观察

沿 nature-writing 的 manuscript / algorithmic / experiments / en / generic 轴审阅 [结果正文](action_evidence_result_note.md)，再按 academic-language-audit 检查。实际读取 R2 summaries.json 的八个 dataset 标量行及六个预定 comparisons，没有打印完整 group rows、读取 R1 部分预测或新增拟合。完整独立审计首次通过后读取 action_evidence_audit_r2/run.json 及最终 cost supplement：444模型、1955动作、7820分数、4252 hashes全部核验；两项条件均独立复现为false。最大独立gradient∞9.9806580667e−7，梯度差2.14e−15；没有再优化或新推理。正文据此定稿并更新两个既有索引入口。

论证区分三件事：n20目标可用、本次条件判别结果、最终序列目标。本固定联合分支未优于全部控制，也未通过正组收益检查；不能从该结果推出所有动作证据无信息，更不能将条件二分类损失当作安全删除验证。没有新overview或外部引用。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“failed the predeclared evidence criteria” | 固定对照 | K联合CE0.136640高于g/e/p；IDMT0.449477低于g/e但高于p0.442499。两dataset对全部3control同时改善的判据不成立。 | 高 | 是，精确报告预定主候选而不挑消融。 | 保留 | 保留原文。 |
| 方法段：“same E-defined ABA actions and geometry” | 分支意义 | P+g也依赖原E动作与共同几何，不是独立projection系统；特征仅原run相对分数及geometry。 | 高 | 是，避免把比较扩大成独立识别器评测。 | 保留 | 保留原文。 |
| 损失段：“conditional on a decisive action” | 条件目标与分母 | 全1955保留，214neutral零监督；CE用48K/53IDMT有decisive的组，空/全neutral组null。该概率不等于未筛动作的无条件安全概率。 | 高 | 是，直接影响读者理解性能指标。 | 保留 | 保留原文。 |
| 正组段：“did not consistently leave positive mean … advantages” | 集中性检查 | K对g/e、IDMT对p的删一strong-group检查未过；K对p、IDMT对g/e通过也不抵消总体失败。该检查不是显著性或充足样本量证明。 | 高 | 是，保留预定附加条件的有限范围。 | 保留 | 保留原文。 |
| 限制段：“this fixed … representation and … family” | 负结果边界 | 未测试其他动作表示或非线性模型，不能推出所有动作证据不可用，也不在结果后建议换head/阈值。无输出路径或联合策略。 | 高 | 是，避免过度归纳。 | 保留 | 保留原文。 |
| 末段：“Numerical recovery … restarted every R2 fit” | 数值与科学分离 | 原R1失败保留，旧282模型/score没有作为效果证据；R2完整444从零拟合。完整审计6.09秒；R1/R2 producer含失败加两次审计共23.39 process-wall秒，四次正式test wrappers另3.9125035219秒。旧提取/评分及未计时开发排除，不能当端到端部署成本。成本账本整理首次KeyError另存，未重跑模型或完整审计。 | 高 | 是，短链接交代执行过程，不压过主要结果。 | 改写（已用） | 保留最终审计与成本链接。 |

| 两索引：“did not establish conditional E/P complementarity” | 当前研究状态 | 在 n20 既有目标库存条目后接本次固定条件判别结果，替换此前“predictability untested”的待测状态；未声称已验证安全选择或原研究目标完成。 | 中 | 是，保持短索引并更新已有问题的实际状态。 | 保留 | 保留两个接续链接。 |

## 三、综合建议

正文329词，保持简短结果及单表，完整group/class损失留在数据链接。独立审计及成本核验后已定稿并更新两处本地索引；不修改任何冻结source/protocol，不提出后续head或阈值。

发现的写作特征不能证明文本由 AI 生成。
