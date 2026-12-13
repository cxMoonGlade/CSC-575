# Disagreement-choice result language audit

## 一、整体观察

审阅 [disagreement_choice_result_note.md](disagreement_choice_result_note.md) 全文及两行主比较表，沿用 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由。实际读取R2两种真实来源及构造总体的八方法汇总、24个拟合报告的验收状态、六个both的系数与KKT残差，以及完成标记。独立证据代理已核对1122个文件、43052个event的both/E-margin路径完全一致。完整结果审计随后通过，已读取run.json：核验32262个文件、24fits、600次root、320次完整梯度历史、8976行输出与完整指标/身份trace、1432行汇总，未重优化。

主文围绕事前声明的both候选，区分原身份损失与净匹配增益，保留全部八个对照的完整链接。wP=0限于当前目标、惩罚和单调模型；E-margin仍使用P提供的候选身份，不能描述为projection无用。构造中的原P优势没有省略。没有新增领域overview、外部论文评价或结果驱动的参数建议。

术语与篇幅分配见 [writing plan](disagreement_choice_result_writing_plan.md)。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 第2段：“Numerical acceptance establishes … prescribed conditions” | 数值与科学结果 | R2全部24个fit通过原验收，但both在两个真实来源均未达序列目标；R1则停止在数值验收，没有效果结果。 | 高 | 是，明确两种不同的通过/失败，避免用收敛代替方法有效性。 | 保留 | 保留原文。 |
| 主表：“Lost labelled / timing identities” | 真实变化保留 | Klangio丢49/30，IDMT丢50/29个原有匹配；这两种损失没有被新匹配数抵消。 | 高 | 是，直接对应事前目标，不能仅报净recall。 | 保留 | 保留原文。 |
| 第4段：“its net increase of 11 does not preserve those lost changes” | 净收益解释 | IDMT labelled原467，新61、丢50，总478。全表保留准确率改善，但不因此判定原变化被保留。 | 高 | 是，支持局部收益与目标失败并存的结论。 | 保留 | 保留原文。 |
| 系数段：“E-margin still needs projection to nominate the competing label” | 模型输入与消融解释 | 两候选为raw E/P的top类；E-margin的神经分差也用到P候选b。wP精确0不能推出P身份信息没有作用。 | 高 | 是，阻止把single-margin误写成single-source。 | 保留 | 保留原文。 |
| 系数段：“under this fixed loss, penalty and monotonic model” | 系数的解释范围 | 总尺度惩罚进入wP梯度；独立证据核对扣除该惩罚后六个data-only斜率均负，故零权重不是“信号无信息”的证明。两learner的CE仅约1e−10量级差，不作收益，也不据此提出改罚重跑。 | 高 | 是，限定本次实际固定族，不推出一般学习无用。 | 保留 | 保留原文。 |
| 对照段：“No ablation replaces the declared primary learner.” | 选择规则 | 四learner和四control全部保存；未改用本轮更好看的single-margin作为成功候选。 | 高 | 是，接续事前固定主候选，不据结果重新选目标。 | 保留 | 保留原文。 |
| 构造段：“Projection alone remained better on all three measures” | 对照完整性 | 原P为99.5503%、0次stable、703个labelled；both为99.4815%、1、695。构造依赖和不入训练均说明。 | 高 | 是，避免融合优于原E就被描述为优于所有单源。 | 保留 | 保留原文。 |
| 成本段：“Its independent audit passed in 14.06 seconds without refitting.” | 状态与成本 | R2三个阶段和完整独立审计均完成；R1保留1.58/2.00/1.40秒数值失败链，不能并入R2效果结论。没有重复优化来验证拟合。 | 高 | 是，审计完成后更新实际状态，不把审计通过改称方法成功。 | 保留 | 保留原文。 |

## 三、综合建议

主表只呈现已声明候选相对原输出的目标指标，完整八输出链接承载控制与消融。保持实际改善、旧身份损失、零支持和构造依赖同时可见；不把投影margin的边界系数写成信号不存在，也不从结果提出新阈值或模型切换。

完整结果审计通过后已定稿审计段落。正文514词（空白分词，含表），三个结果文档的8个本地链接均有效。结果笔记与配套审查未修改冻结代码、协议或实验数据；索引更新单独记录语言审查，78个本地链接均有效。R1与R2协议最终SHA保持不变。发现的写作特征不能证明文本由 AI 生成。
