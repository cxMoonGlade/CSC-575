# Fixed-score pooling review：语言审查

## 一、整体观察

审阅 [研究审查记录](grouped_identity_pooling_review.md) 全文及所链接的固定路径、逐事件解释汇总和独立审计。按 nature-writing 的 manuscript / algorithmic / 局部论证 / zh-to-en / generic 路由处理；这是内部研究判断记录，未修改课程报告。术语沿用 event cell、fixed logits、first-index argmax、reference-assisted pooling、CE。论证顺序为已存路径、共 argmax 不变性、CE 凸性、下一证据问题。未扩展到外部领域综述，因此本次范围没有需补充三篇综述支持的概括性论述。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及影响 | 优先级 | 是否可能属于正常学术表达及原因 | 建议 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 第2段： “in exact arithmetic” | 保留解析条件 | 不把实数证明直接改写成任意浮点实现保证。 | 高 | 是，限定不变性证明的适用条件。 | 保留 | 保留原文。 |
| 第3段： “would follow mechanically” | 证据边界 | 恒定参考标签下，CE 改善由凸性给出，不能用于证明预测时边界可用。 | 高 | 是，直接解释不开展额外实验的理由。 | 保留 | 保留原文。 |
| 第4段： “unchanged combined labels do not imply that the two sources agreed” | 概念区分 | 已审计分类是 dual 标签是否变化，不是 E/P 是否一致，不能据此归因训练梯度。 | 高 | 是，避免将后验输出分类当作训练机制。 | 保留 | 保留原文。 |
| 第5段： “whether prediction-time source scores can identify beneficial reassignments” | 假说强度 | 下一问题尚未拟合或验证，保留疑问形式。 | 高 | 是，区分待检验任务与已完成结果。 | 保留 | 保留原文。 |

## 三、综合建议

保留数值与不变性证明，后续结果不得把这一个案推广成所有时序方法都无效。分歧选择模型若继续设计，需要另行固定监督目标、控制和失败条件；本记录没有替其声明有效。审计中的两次归档键错误及可用成本已单列，不能写成所有审核首次通过。未见集中套话或无据夸大；这些写作特征不能证明文本由 AI 生成。
