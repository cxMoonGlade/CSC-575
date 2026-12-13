# Action-order result language audit

## 一、整体观察

沿 nature-writing 的 manuscript / algorithmic / experiments / en / generic 轴组织 [结果正文](action_order_result_note.md)，再按 academic-language-audit 审查。实际读取 annotations/summaries.json 的 primary 两行、每次omission通过计数和145 group库存的加总字段；没有重新评分、反向定义T或查看新的统计变体。完整独立审计已首次通过；随后读取run.json和最终cost supplement，核2268 hashes、1955动作和145组、原生/反转endpoints与统计量全部一致。独立AUC使用exact-midrank U实现，没有调用producer的pair-count算法。

主线是固定native-versus-reversal排名检验未通过。它沿用旧signed contrasts，新增固定配对顺序比较；不是新信号或新方法成功叙事。全样本仍保留，AUC的有限分母和人工顺序干预边界明确。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“native AUC was lower … in both datasets” | 对比对象 | K native .416459，差−.042046；IDMT .599444，差−.019905。IDMT超过.5不抵消未超过反转，不能只选有利比较。 | 高 | 是，直接报告预定双条件失败。 | 保留 | 保留原文。 |
| 分母段：“only within groups containing both targets” | 样本范围 | 全1955观察，AUC用8K/155与34IDMT/683 decisive actions。单类组/neutral保留null或描述，不把混合组结果推及全部动作。 | 高 | 是，明示评价支持范围。 | 保留 | 保留原文。 |
| omission段：“two of 34 IDMT omissions passed” | 全称判据与单次结果 | 原摘要all_omissions_pass=false不等于每一项都false；已数核K0/8、IDMT2/34。预定要求每次通过仍失败。 | 高 | 是，避免将逻辑全称失败写成所有单项失败。 | 保留 | 保留确切计数。 |
| 不变段：“These cases remained included.” | 固定对照与排除 | P T不变15/175；完整tuple不变5/108，与全部run singleton计数一致。不按反转有无效果删样本，pair difference0保留。 | 高 | 是，说明真实无变化机会。 | 保留 | 保留原文。 |
| 解释段：“does not exclude other timing evidence” | 负结果范围 | 仅关闭一个固定端点T/反转比较，不反转T以救结果，不推物理时序原因、超E/G条件信息或删除安全。 | 高 | 是，限制与实际操作相符。 | 保留 | 保留原文。 |
| 审计/成本段：“confirmed endpoints … rankings” | 证据与计时 | 首次完整审计核1955/145/418、2268 hashes及means/features、targets、AUC/omissions，GNU2.77秒；producer3.84秒。正式测试两wrapper合1.081246553秒另列，完整外部成本已绑定；无审计重跑，旧提取/训练/评分排除，不把缓存分析当部署成本。 | 高 | 是，简洁交代独立复核和成本范围。 | 改写（已用） | 保留最终成本链接。 |

| 两索引：“endpoint order … did not outperform the fixed reversal” | 结果接续 | 在既有动作目标/条件证据入口后加短诊断链接，不复制表格或增加新方向。范围仍为固定endpoint统计，不声称所有时序信息无用。 | 中 | 是，短索引与正文一致。 | 保留 | 保留两个简短接续。 |

## 三、综合建议

正文268词，保持短表及完整失败结论，不提出反向T、别的shift或新统计量。最终账本到位后已替换成本待定句并更新两个现有索引入口；冻结协议、源码和结果记录不改。

发现的写作特征不能证明文本由 AI 生成。
