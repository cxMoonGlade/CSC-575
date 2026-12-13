# README 局部语言审查

## 一、整体观察

2026-12-06。按指定 [nature-writing](/home/cx/AI_QEC/AI_QEC/.agents/skills/nature-writing/SKILL.md) 与 [academic-language-audit](/home/cx/.codex/skills/academic-language-audit/SKILL.md) 审查；沿用 algorithmic、experiments/discussion、en、generic 的局部检查规则。范围为 `README.md` 第 7–17 行、`results/README.md` 第 14 行、`results/whole_change/README.md` 全部 15 行，以及 `third_state_result_note.md` 第 30 行及第 28 行的相邻结论。不审其它历史正文，不改代码或冻结协议。

核心表述已保留第三标签的局部收益、样本依赖、旧失败及前瞻验证未完成状态。协调者已按建议限定第一次获取快照、明确评价标准，并标明旧方法条目的归属；复核后无待改实质问题。以下行号及哈希对应修订后复核版本：

| 文件 | SHA256 |
| --- | --- |
| `README.md` | `28ea64e55bd5d57c95f1f36b4dfafc26e732a831fd8e2eb53a5d890db6c08c01` |
| `results/README.md` | `ed21fe2aa61cbbeb9dc8e6740a545081dca2a33ab0c4f3956240881f25eca10d` |
| `results/whole_change/README.md` | `7fb576e9ba9e0475a18c5b08dfbf561e412e751a725b8fc5fc1fedb6b128a00e` |
| `third_state_result_note.md` | `ee266553468d217b23ca73d18b44f8c63e5cfd3d07e345ab26050faf0a4bd288` |

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| `results/whole_change/README.md:3`：“The first acquisition attempt verified 83 of 210 files”; “that attempt's costs” | 时间范围复核 | 已把 83/210、127 缺失及成本限定为第一次获取后的快照，没有声称覆盖正在进行的第二次尝试。 | 中（已修订） | 是；进度索引可报告有明确时间范围的快照。 | 保留 | 保留原文。 |
| 同文件第 6 行：“Method, material and evaluation criteria are fixed before inference.” | 概念复核 | 已用 `evaluation criteria` 明确固定的是评价标准，没有把尚未得到的结果写成已固定。 | 中（已修订） | 是；准确描述预先规定评价规则。 | 保留 | 保留原文。 |
| 同文件第 9–10 行：“Earlier anchored-deletion protocol”; “Earlier transition-preservation derivation” | 方法归属复核 | 已标明旧删除规则及其原时间与标签转移约束的历史归属，区别于当前允许第三标签改写的方法。 | 中（已修订） | 是；索引需要保留历史分析，同时明确其适用对象。 | 保留 | 保留原文。 |
| `README.md:11`：“one constructed source and one IDMT piece at two tempi”; “Three historical Klangio timing losses persist”; `results/README.md:14`：“a separate 210-file prospective comparison is frozen but incomplete” | 证据边界检查 | 局部收益、相关样本、未解决损失和未完成验证都已明确；相邻旧段未被写成新方法的确认结果。 | 低 | 是；这些限定直接影响结论，属于必要信息。 | 保留 | 保留原文。 |
| `third_state_result_note.md:30`：“This development comparison used no fresh material.” | 内容一致性检查 | 当前文本已完成指定替换：范围限于本次开发比较，与随后冻结新材料相容。 | 低 | 是；句子简短且时间范围明确。 | 保留 | 保留原文。 |

## 三、综合建议

三项最小修改均已落实，无需扩写。后续只随新的已完成审计更新进度，不把在途尝试的实时状态写入旧快照。旧负面结果继续保留，不能用前瞻验证的计划或获取进度替代验证结果。

本轮没有新增 overview/background 主张，也未开展外部文献检索；没有需要为这些局部项目结果补入综述的论述。审查不覆盖其它历史章节。发现的写作特征不能证明文本由 AI 生成。
