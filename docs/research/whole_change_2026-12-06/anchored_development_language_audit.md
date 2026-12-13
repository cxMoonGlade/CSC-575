# Development note 语言审查

## 一、整体观察

2026-12-06。全文审阅 `anchored_development_note.md`，约 660 英文词，包含方法说明、四方法 IDMT 表和三组开发结果。采用指定 nature-writing 与 academic-language-audit；按 manuscript / algorithmic / method、experiments、discussion / en / generic 处理，并加载结果压缩与讨论论证指导。研究解释沿用 creative-thinking-for-research 的粒度重构：从单条转换限制到整个 excursion 的兼容删除；未新增方法条件。

实际读取：IDMT 的 summary、paired_contrasts、checks、全部 525 条 aba_effects、costs、run；exposed 的 summary、per_recording、run；IDMT 原 loader 参考 manifest，以及唯一受影响控制片段的 reference.csv。另从全部 per-record 指标独立追踪 timing-only 参考身份，结果保存在 `results/whole_change/anchored_development/boundary_preservation.json`。本审查没有重新推理、改参考或复核全部底层输入哈希；独立数值审计另行完成。

主线是“兼容删除性质成立，但真实边界保持仍失败”。相较初稿，新增 timing-only 列及七条丢失身份后，撤去仅强调 labelled preservation 的总结。旧 relative 的平均收益更强、4025 的时长损失、控制片段的两条边界损失均留在正文。没有领域综述式背景，也未新增论文评价，故没有机械添加 overview 引文。

## 二、逐条定位

以正文自然段开头定位；表格独立定位。

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 四方法表及“The relative decoder achieved the larger average improvement” | 比较范围与结论强度 | relative 增加 14.335 秒、新方法增加 6.322 秒；同时列出 labelled/timing-only 两种匹配，避免把某个保留性质写成全面优势。 | 高 | 是，比较对象和指标明确。 | 保留 | 保留原文。 |
| “Anchored deletion retained all 242 original labelled matches… but lost one timing-only match in each tempo of classical_7.” | 关键证据边界 | 同一结果可满足原 labelled gate，却损失真实边界的时间检测；两个 reference time 为 26.431337868 和 14.001088435 秒。 | 高 | 是，反例直接限制研究目标，必须进入主结果。 | 保留 | 保留原文。 |
| “All 32 labelled true excursions remained, but so did 72 of the 84 false excursions.” | 术语与未解决错误 | true_excursion 是两端都有正确标签匹配的已有类别，不能涵盖全部真实边界；增加 labelled 防止扩大其含义，保留未删除的假 excursion 分母。 | 中 | 是，限定语承担定义作用。 | 保留 | 保留原文。 |
| “4025_phone lost 0.572 seconds”；“The labelled preservation gate passed despite erasing detections of both constructed boundaries.” | 负结果完整性 | Klangio 池级净增不能抹去单录音损失；控制材料中已知构造目标使 timing-only 损失具有直接解释价值。 | 高 | 是，这些结果改变结论，不宜移到附表。 | 保留 | 保留原文。 |
| “The two command-internal walls totalled 61.065 seconds…” | 成本口径 | 34.938756 秒与 26.126692 秒为互不重叠的阶段内部 wall；神经、投影及 decoder 组件是嵌套成本，未再次相加。已说明 startup、顶层 import、最终 run 写入排除项。 | 中 | 是，采用明确范围而非声称独立方法端到端加速。 | 保留 | 保留原文。 |
| “It therefore failed the broader preservation goal; fresh confirmation is paused.” | 结论校准 | 三组分别丢失 3、2、2 个 timing-only 参考身份；冻结 labelled gate 的通过并未被改写，新的失败解释针对用户更广的真实变化保持目标。 | 高 | 是，失败来自已存结果，不是补调阈值后的判断。 | 保留 | 保留原文。 |

## 三、综合建议

无需再扩写。关键指标、负结果和录音集中程度放正文；525 条候选、scoreable overlap、逐参考身份、piece/tempo 和成本细项保留在链接结果文件。术语固定为 labelled matches、timing-only matches、stable-interior switches、correct duration；不交替使用“recall preserved”和“all true changes preserved”。结构删边保证与声学正确性分开陈述，未把频谱或投影分数解释成独立真值。

所有改动限于新说明及独立解释表，没有修改冻结协议、模型、预测或评分。此文不报告任何 fresh 结果，也不以 gate 通过承诺新确认实验。发现的写作特征不能证明文本由 AI 生成。
