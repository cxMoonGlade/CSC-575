# Resource-note writing check

## 一、整体观察

审阅 `resource_audit.md` 全文及其输入记录。按 nature-writing 的 research／English／generic 范围撰写资源笔记；沿用项目术语，区分作者陈述、当前代码观察、继承审计和本次推断。该文只讨论具体资源与论文，没有新增需要综述支持的领域概述。

术语统一：exposed performance 指已用于本项目分析的演奏；filename group 指文件名前缀；pickup 对应文件中的 `line`；scored span 指事件派生参考的有效时间。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| Murgul source scope: “Remaining method and evaluation fields below inherit…” | 阅读范围 | §§4–6没有在本次重读，必须区别已有审计。 | 中 | 是，读深度决定证据归属。 | 保留 | 保留原文。 |
| Reference checks: “unknown in the materials read” | 未知条件 | 已读文件没有逐录音 capo、物理调音或乐器型号；不能推断全部发布材料都未提供。 | 中 | 是，范围限定准确。 | 保留 | 保留原文。 |
| Full-frame scores: “They are not supervised sustained-chord probabilities.” | 分数含义 | 目标只在 onset 附近四帧为一，输出为独立 sigmoid。不能将低的间隔帧值解释成持续和弦不确定性。 | 高 | 是，直接关系到下一步证据设计。 | 保留 | 保留原文。 |
| External-resource limits: “supported by reported provenance, not by a complete training-log audit” | 独立性边界 | 只读到报告的训练来源，没有逐文件训练日志。 | 中 | 是，防止把外部语料误写成已证明绝无训练接触。 | 保留 | 保留原文。 |

## 三、综合建议

保留论文直接阅读、继承审计和代码观察的区分。4013／4028的实际和弦、capo、调音与乐器条件仍需独立材料核对；本次不修正标签或添加排除规则。未发现需要实质改写的问题。发现的写作特征不能证明文本由 AI 生成。
