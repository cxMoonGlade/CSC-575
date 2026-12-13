# Source-stage review language audit

## 一、整体观察

审阅范围为 [overlap_context_stage_review.md](overlap_context_stage_review.md) 全文五段及标题，并对照 [机器记录](overlap_context_stage_review.json) 中的源位置、哈希、事实与推断分类。短评约 400 个空白分隔词，不超过 450 词要求。本审查不扩展到论文全文，也不复核未读取的历史训练日志或执行新的模型实验。

本次写作使用指定的 [nature-writing](</home/cx/AI_QEC/AI_QEC/.agents/skills/nature-writing/SKILL.md>) 与 [academic-language-audit](</home/cx/.codex/skills/academic-language-audit/SKILL.md>)。写作轴为 manuscript / research / discussion / zh-to-en / generic。五段依次承担：明确当前问题与决策、建立计算图及监督事实、界定干预可归因范围、解释未解决的时间与身份区别、保存有限用途与成本边界。

术语保持一致：C 为未单独监督类别标签的 chord-branch 中间表示，S 为直接接受 strum pulse 监督的三通道张量，E 为最终和弦 sigmoid 输出，native event frame 为固定的原检测帧。没有把 C 的无直接标签损失写成无梯度或无和弦信息，也没有将停止实验表述为等待用户批准。

## 二、逐条定位

位置按标题后的段落自编号 P1–P5；引文均为当前短评原句。

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| P1: “We therefore leave the intervention unexecuted on scientific grounds.” | 决策原因与权限边界 | 前句已说明该干预只能回答更窄的计算路径问题；没有将用户的持续研究授权改写为审批阻断。 | 高（保留判断） | 是；简洁记录设计决策及其理由。 | 保留 | 保留原文。 |
| P2: “C has no separate label loss.” | 事实与训练含义 | 源代码只对 S 与最终 E 计算损失；同段同时写明 C 是 learned intermediate representation，避免读成未训练分支。 | 高（保留判断） | 是；直接监督与间接梯度必须区分。 | 保留 | 保留原文。 |
| P2: “This is a property of the read computation graph, not a measurement of the checkpoint's internal organization.” | 推断归属与证据边界 | 通道置换及补偿输入权重是结构论证；没有用它断言实际 C 通道缺乏语义或信息。 | 高（保留判断） | 是；限定紧邻它约束的推断，没有泛化为模型不可用。 | 保留 | 保留原文。 |
| P3: “Reading E at the original event frame would isolate the conditional effect of that tensor substitution.” | 因果措辞 | 条件效应仅针对固定 recipient C 及其它输入下的模型张量替换；后句立即说明幅度、宽度、动作通道与位置可能同时变化。没有声称物理因果或纯时间效应。 | 高（保留判断） | 是；图干预的可识别对象被明确限定。 | 保留 | 保留原文。 |
| P4: “Internal chord-pulse shifts remain possible” | 未验证机制 | 固定事件帧排除了重新选帧路径，但源图不分离内部 pulse 与 identity；“possible”未把假说写成实测结果。 | 中（保留判断） | 是；不确定性与未做的实验一致。 | 保留 | 保留原文。 |
| P5: “exporting float32 C adds 96,096 bytes per segment” | 成本范围 | 数值来自 1001×24×4，限定为该张量的导出体积；同段另列 replay 与额外 head 求值，并明确无运行时间测量。 | 中（保留判断） | 是；具体成本而非未经测量的低成本宣传。 | 保留 | 保留原文。 |

## 三、综合建议

未发现需要改写的实质语言或逻辑问题。后续引用应继续保留两个关键限定：C 的类别通道语义未由当前可见损失直接确定；strum 张量替换同时改变多个属性，不能证明 pulse 定位与身份已分离。历史训练日志及该干预的实际结果仍未知，不能在后续摘要中补成已知事实。

当前短评只讨论明确定位的 pinned 实现与对应计算图，没有领域概览或综述性结论，因而不以无关综述凑足引文数量。现有引用直接指向实际读取的 model 与 loss 代码，详细阅读深度和训练目标位置保存在机器记录中。

发现的写作特征不能证明文本由 AI 生成；本审查不提供作者身份判断或生成概率。

独立复核记录：另一位代理只读核对了短评、机器记录、model.py/lit.py 的对应函数及本地链接，未发现实质修正项。其建议将 P3 的 “would change” 改为 “can change”，避免暗示每一次替换必定同时改变全部属性；已采纳，机器记录同步，未改变研究决策或计算图事实。
