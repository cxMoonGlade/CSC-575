# Structured-sequence result language audit

## 一、整体观察

采用 nature-writing 的 manuscript / algorithmic / experiments / en / generic 轴和主文压缩规则，审阅 [结果笔记](structured_sequence_result_note.md)，再按 academic-language-audit 检查。实际读取conditional summary两组标量和omission极值、target inventory计数及prediction completion；根代理提供完整输出后读取full_output/summary的六个dataset/method标量行。随后读取完整输出独立审计run和最终成本账本：418文件、1,254行及441汇总核对通过，连续指标最大差0，原始匹配分配精确一致。本写作任务未执行模型或评分，也不把语言审查称为独立数值重算。

正文保留一次正面结果及其明确适用目标，不因前面实验失败而回避本次优势，也不从loss直接跳到完整输出成功。固定比较、曝光范围和空分母清楚；没有新增综述、物理机制或新确认主张。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“the joint candidate failed against original E” | 比较范围 | joint相对相同E chain改善loss及完整输出；相对原E却降低正确时长并丢旧IDs。两种对照回答不同问题，不能混写成功或全面无用。 | 高 | 是，同时保留正面增量和最终失败。 | 保留 | 保留原文，并保留完整输出审计状态。 |
| 表头：“Valid groups” | 分母 | Klangio81/IDMT58为有正支持cell loss的组，完整145组中6组null；不是丢弃零支持材料。 | 高 | 是，读者判断均值范围所需。 | 保留 | 保留原文。 |
| 材料段：“Ten models and 836 paths preceded held-out evaluation” | 隔离与时序 | prediction_complete保存10fit/836path且heldout_outcomes_read=false；OOF每个模型只用其他fold目标，全材料本身仍已曝光。 | 高 | 是，不把开发OOF包装为新确认。 | 保留 | 保留原文。 |
| 完整输出表前：“original matched reference identities, not net match changes” | 保留判据 | K joint失37label/58timing，I失257/517，不能用新匹配或改善的净数抵销。 | 高 | 是，沿原完整保护目标。 | 保留 | 保留原文。 |
| 解释段：“relative to the same E sequence model” | 对照归属 | joint准确率/稳定切换/旧匹配保留均优于同chain无P控制，但这不是优于原始E。表内始终保留三者。 | 高 | 是，避免把从较差控制恢复写成任务成功。 | 保留 | 保留原文。 |
| 解释段：“conditional probe-loss advantage did not establish change preservation” | 目标转换 | q按cell已知参考秒抽样，conditional NLL/cell并非连续时间路径准确率；实测完整输出损失直接限定本次优势。 | 高 | 是，正面结果与任务目标之间的必要桥接。 | 保留 | 保留原文。 |
| 末段：“33.55 process-wall seconds plus 6.14 seconds of tests” | 状态与成本 | conditional producer17.25s、full-output2.60s、conditional audit8.76s、full-output audit4.94s合33.55；三个formal wrapper合6.143439075s单列。nested JIT/fit/hash不重复相加，排除旧提取/评分。 | 中 | 是，实测成本范围与账本一致。 | 保留 | 保留原文。 |

## 三、综合建议

完整输出六行表已加入，主文正确保留joint对同chain控制的增量和对原E的失败。最终仅依据独立审计/成本记录更新末段，不用控制替候选补救或再试beta/lambda/decoder。总篇幅保持250–350词；数值过程和更多细目留链接。docs/research/README.md和results/README.md仅新增简短结果链接，明确“P帮助相同sequence模型，但候选不保留原E正确时长与变化”，不覆盖已有负结果。冻结源码、协议、测试及progress.json未改动。

发现的写作特征不能证明文本由 AI 生成。
