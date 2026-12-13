# Timing text audit

## 一、整体观察

审阅范围：新增 `strum_timing.py` 的说明、注释和输出文字，`test_strum_timing.py`，以及 `timing_notes.md`。按 `nature-writing` 的 methods / experiments / en / generic 路径审读，并执行 `academic-language-audit`。本文只说明实测运行成本，没有领域综述论述。

术语沿用既有实现：Projection、librosa onsets、joint model、Viterbi。Runtime 指从读取音频到最终区间的墙钟时间；runtime / audio duration 指离线吞吐率，未用作实时延迟。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及影响 | 优先级 | 是否可能属于正常学术表达及原因 | 建议 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| `timing_notes.md` 首段 “All 80 outputs exactly reproduced the saved predictions” | 证据边界 | 80 次输出的标签和端点均完全一致，最大端点差为 0；因此可保留 exactly | 低 | 是，直接陈述核验结果 | 保留 | 保留原文 |
| 表后 “2.07 times as long as the librosa-onset version” | 成本比较 | 14.341 / 6.937，比较包含同一硬件上的完整两分支推理；后文说明 CPU/GPU 条件 | 低 | 是，指具体实现的实测成本 | 保留 | 保留原文 |
| Measurement conditions 末段 “Runtime divided by audio duration measures offline processing throughput.” | 概念精度 | 明确区分吞吐率与需要未来上下文的解码延迟，避免由低比值推导在线能力 | 中 | 是，是解释指标所需的限定 | 保留 | 保留原文 |

## 三、综合建议

保留计时条件与结果的直接对应，不将单轮微小差别解释为算法优势。冻结方法、依赖版本和预测未作修改。未发现需要补造数据或外部文献才能完成的表述。发现的写作特征不能证明文本由 AI 生成。
