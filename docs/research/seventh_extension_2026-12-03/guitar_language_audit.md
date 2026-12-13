# Recorded-guitar extension: language check

## 一、整体观察

审阅范围为 `guitar_notes.md` 全文、`chordrec/seventh_guitar.py` 的说明文字和四项新增测试。实际核对了两组 summary、开发集完整 grid、baseline checks、冻结与完成记录；未新增文献检索。采用 nature-writing 的 manuscript / research / experiments / en / generic 路径，并执行 academic-language-audit。

本次说明围绕固定候选的实测结果组织：raw 小幅提高，独立校准后两组数据均降低。IDMT 的 quality error 降低与 other-root error 增加同时保留。文中没有需要综述支持的领域 overview 论断，因此未添加综述引用。所有结论限于本次已有数据，不据此推断未评估的 seventh-aware 方法或新录音效果。

术语固定为 Triad（原 24 个 triad templates）、Pooled 48（加入 dominant seventh 和 minor seventh 后、先按输出标签取最大值）、Chord accuracy（包括参考 N）、Root accuracy（不含参考 N）、Same-root quality error（根音正确而大小调错误）。未将 quality error rate 与给定根音正确时的 quality accuracy 混用。

## 二、逐条定位

定位采用最终文件行号。未发现需要改变实验结论的问题。

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| `guitar_notes.md:11`：“Same-root quality error duration covers a correct root with wrong major/minor quality; its rate divides this duration by supported chord duration.” | 指标边界 | 明确区分秒数与错误率，并给出分母；与两个结果表及代码一致。 | 低 | 是；复现指标所需的定义。 | 保留 | 保留原文 |
| `guitar_notes.md:39`：“the candidate reduced same-root quality errors by 9.26 seconds while adding 20.10 seconds of other-root errors.” | 证据边界 | 同时报告改善与退化，避免将局部错误类别降低误写成总体准确率提高。数字来自同一 calibrated 比较。 | 低 | 是；这是改变结论的直接证据。 | 保留 | 保留原文 |
| `guitar_notes.md:43`：“Full audio-to-label runtime was not measured in this extension.” | 成本范围 | 表中数字只覆盖已加载 chroma 后的评分与解码，不能用作完整推断成本。该句紧邻计时范围。 | 低 | 是；必要的测量定义，不是泛泛自我否定。 | 保留 | 保留原文 |
| `guitar_notes.md:52`：“The triad baseline exactly reproduced…” | 事实核查 | 1,309 grid cells 的时长差为零；357 + 192 个预测 CSV 与旧结果逐文件 SHA-256 相同；七项时长分量差为零。 | 低 | 是；有逐项记录支持的复现描述。 | 保留 | 保留原文 |

## 三、综合建议

正文已将输出任务、指标分母、开发集选择、IDMT 既有数据范围和缓存计时范围连接到相应结果。没有用总体改善掩盖负向结果，也没有把这一个固定候选的表现推广为表示族的必要限制。后续引用本实验时应保留 calibrated 比较与 exploratory 数据范围；完整推断耗时仍为未测量项。

本审查未发现需补充的领域综述论断。发现或未发现上述写作特征均不能证明文本由 AI 生成。
