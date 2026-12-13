# Action-evidence protocol language audit

## 一、整体观察

沿 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 轴起草 [前瞻协议](action_evidence_protocol.md)，按 academic-language-audit 审阅。依据已读取并独立核验的 n20 目标库存、既有 R3 数值协议，以及根代理、实现方和独立审查者的固定设计；未执行真实拟合或读取新结果。科学范围、特征顺序、正几何要求、one-hot标签、后端历史及实现字段已经核对；合成流程测试已通过，协议正文已定稿，接着绑定源码后执行。

问题限于 whole-action 条件判别：预测 strong 相对于 preservation-failure，neutral 不贡献监督但完整保存分数。所有分支使用同一 E 定义的动作和几何，因此 P+g 不是独立 P 系统。两项固定判据分别控制整体损失与正组收益集中，均不能证明安全并发删除、样本充分或新材料泛化。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 观察段：“a competition gap, not a third candidate” | 分数语义 | 原 run 中 E argmax 恒定，正权均值保留该winner；outside22−maxAB不会生成新的身份候选。P分支也只能使用同一 E 动作库存。 | 高 | 是，避免把固定差分解释为新信号。 | 保留 | 保留原文。 |
| 学习段：“strong conditional on a decisive action” | 条件目标 | 列顺序(failure,strong)，decisive targets为one-hot，neutral(0,0)；failure不是零监督权重。预测时不得借GT删neutral，1955动作每分支全留分数。条件概率不能直接当无条件安全概率。 | 高 | 是，精确限定监督问题。 | 保留 | 保留原文。 |
| LOGO段：“111 groups … 444 fits” | 拟合数与留出 | 145组身份保留，34无动作折不需模型；每个模型排除本组，其他144组含另一dataset，但只有有输入组进入均值/协方差。 | 高 | 是，避免把空折补成假拟合或声称完全未读任何留出组标签。 | 保留 | 保留原文。 |
| 白化/损失：“Groups are summed … without class balancing” | 分母与正则 | 白化对所有action按组/组内等权（含neutral）；CE只按有decisive组，各组内decisive case等权，再对组求和。两列含两bias均罚，不能改成scalarlogit同系数罚。 | 高 | 是，保证与固定实现相同的目标。 | 保留 | 保留原公式。 |
| 数值段：“Require optimizer success … ≤1e−6” | 数值验收 | 原R3 head实现及fixed tolerances/zero init、success和完整gradient gate保留；本次固定使用该head的NumPy后端，原R3真实大拟合曾用Torch，不混称原后端历史。失败不改阈值/后端救结果。 | 高 | 是，沿已有数值规则，不选新优化方案。 | 保留 | 保留原文。 |
| 判据段：“After omitting any one such group” | 集中性与统计 | 先算每strong组的positive-case平均CE优势，再对剩余strong组等权平均；所有3controls/两dataset都须>1e−9。只排除单一正组独撑，8个K正组并不因此充分，不是显著性检验。 | 高 | 是，明确额外判据的有限作用。 | 保留 | 保留原文。 |
| 限制/成本段：“No method is promoted” | 试验边界 | 当前不产生阈值、动作选择或新路径，只检验缓存证据的条件可预测性。提取和旧评分成本继承而非零成本，新增全部训练/评价仍需实测。 | 高 | 是，避免把分类损失改善直接转成序列目标成功。 | 保留 | 保留原文。 |

## 三、综合建议

协议围绕固定特征、两种训练分母、四分支和两个预定判据展开，不增加新数据、层搜索或参数搜索。语义核对已经完成；保持同一条件问题，不由未来结果更换控制或挑选来源组。

发现的写作特征不能证明文本由 AI 生成。
