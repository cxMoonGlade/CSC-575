# Reproduction runner writing review

## 一、整体观察

审读范围为新 `reproduce.py` 的说明、命令参数与输出状态文字，以及 `reproduction_notes.md`。使用 nature-writing（manuscript / methods / method / en / generic）与 academic-language-audit。文档以操作顺序和检查口径组织，不把同数据复跑写成新的确认实验。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| Notes：“they establish computational reproduction, not another independent confirmation sample” | 证据范围 | 音频、标签和设计与已评分研究相同，重复执行不增加独立样本。 | 高 | 是；复现与确认须分清。 | 保留 | 保留原文。 |
| Notes：“Runtime fields … are not comparison criteria” | 计时含义 | 新运行重新算特征，wall time受环境影响；本入口不作性能计时。 | 中 | 是；避免把缓存或计时差异当预测不一致。 | 保留 | 明确另有单独runtime benchmark。 |
| Runner：“Existing output, report or command-log paths are refused” | 可复现性与结果保留 | 三类路径都在创建前检查，原freeze与source snapshot只读。 | 中 | 是；对应代码实际防覆盖行为。 | 保留 | 保留简明行为说明，不扩写安全口号。 |

## 三、综合建议

数值一致只描述计算复现，不支持更广的录音、演奏者或模型泛化结论。文字没有新增领域综述性断言，依赖与模型来源沿用已经核查的固定版本说明。完成后核对JSON：6阶段均退出0；重算40份特征；1256个数值文件最大差0，其中1120个方法预测CSV、40个参考CSV。源码和快照共24项前后不变，目录防覆盖检查退出2。成功数量在运行完成后才加入说明，没有预填结果。

这些写作特征不能证明文本由AI生成。
