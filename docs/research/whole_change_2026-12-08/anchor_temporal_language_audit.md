# Draft language audit

## 一、整体观察

完整阅读并核对 `anchor_temporal_protocol.md` 草案。使用指定 nature-writing 的 manuscript / methods / method+experiments / zh-to-en / generic 路由，以及 academic-language-audit。术语固定为 original run、event cell、raw vector、cached chroma、internal support；这些分别指预测标签段、事件间时间单元、未作音高映射的幅度谱、原提取器的归一化 chroma 和分析窗几何支撑。

本稿说明尚未执行的诊断，数值仅来自已有清单、保存数组的形状/路径统计和确定的频率网格计算。没有领域 overview 或新增论文评价；链接支持的是本项目已有代码和输入定义。没有把新事件级归一化冒称为旧方法，也没有把同步、声学身份或运行时间写成已验证结果。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| Fixed observables：“Event-level normalization and comparison below are new diagnostic definitions.” | 证据边界 | 旧频带/FFT与新增统计量分别归属，避免把新处理冒称完全复用。 | 高 | 是，直接关系复现和研究增量。 | 保留 | 保留原文。 |
| Paired channels：“acoustic delay/drift calibration is unknown” | 证据边界 | 独立清单审计确认81对时长相同、保存参考逐字节相同；没有找到声学延迟或漂移校准证据。 | 高 | 是，这个前提决定文件时钟比较的解释。 | 保留 | 保留原文，不将参考一致当作声学同步证明。 |
| Outcomes：“continuity cannot select the correct chord identity” | 推理边界 | 相同连续性可对应错误中段或错误锚段；此条件结论没有将距离当身份真值。 | 高 | 是，直接约束下一步方法设计。 | 保留 | 保留原文。 |
| Costs：“Runtime is unmeasured.” | 成本完整性 | 先前projection计时不等于新原始谱诊断计时，故没有承诺新运行速度。 | 中 | 是，区别预算估计与测量。 | 保留 | 保留原文。 |
| Fixed report：“Quartiles describe distributions and do not define cutoffs.” | 统计用途 | 中位数与四分位数用于报告既定分组的距离/秩分布；不转成新的预测门槛。 | 高 | 是，防止把描述性摘要误读为选择规则。 | 保留 | 保留原文。 |
| Paired report：“Mark it undefined with fewer than two finite pairs or zero variance.” | 缺失与分母 | Spearman在样本不足或零方差时无定义，明确保留配对覆盖和原因。 | 中 | 是，属于必要计算定义。 | 保留 | 保留原文。 |
| Fixed report：“These summaries use own grids only” | 统计单位 | 其他通道测量源网格只用于配对诊断，不在主要分布摘要中重复计入Klangio。 | 高 | 是，避免重复采样改变总体权重。 | 保留 | 保留原文。 |
| Definition table：“Acoustic missingness never changes matching or category.” | 分母与分类 | 所有 `times[1:]` 先做原始timing匹配，再按匹配、稳定内部、非稳定有支持、无支持的顺序互斥分类。 | 高 | 是，防止内部窗缺失改变参考匹配集合。 | 保留 | 保留原文。 |
| Input validation：“it defines no new signal or decision cutoff” | 数值核验边界 | 继承R2的 `rtol=0, atol=1e-12` 只核对旧投影数组的重建误差；同时保留最大差和精确相等标志。 | 高 | 是，必须区分来源重建容差与新信号规则。 | 保留 | 保留原文。 |

## 三、综合建议

冻结前已完成实现独立审查及22个合成测试，并同步来源边界：旧 Klangio 帧缓存没有历史清单绑定，当前数组在本诊断首次冻结；重现旧事件分数不等于核验历史每一帧。构造数据的缓存清单缺少 run 级清单摘要，也如实保留。协议首行改为执行前的固定说明；运行状态由结果目录记录，避免冻结文档日后仍被误读为当前草案状态。

实现审查还明确了“run 内部”的几何位置与变化是否已匹配的区别：毫秒级定位误差也会把已匹配参考变化放在某个预测段内部。协议和输出因此同时保留原标签/timing 身份及其匹配事件属于段边界还是内部，不把几何包含直接解释成漏检。合成定位误差例验证了这一区分；没有新增预测规则。

冻结前补充实际输入清单和程序的机械验证；通道同步精度已明确标为未知，比较固定在文件时钟。不得随诊断结果改变窗口、频带或材料。已补充固定分布摘要和配对Spearman定义，没有增加分类器、AUC或显著性门槛。保留原失败结果与新诊断的时间顺序。内部定义表适合复现计划，后续正文应压缩为问题与证据，不照搬全部字段。发现的写作特征不能证明文本由 AI 生成。
