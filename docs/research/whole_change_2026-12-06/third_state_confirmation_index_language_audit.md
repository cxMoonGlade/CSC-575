# Confirmation index and figure language audit

## 一、整体观察

本次只审阅 root README 的 whole-excursion 段、results README 的对应表行、whole_change README 的新状态段和两条新链接，以及确认图的标题、坐标、图例和脚本说明。沿用 nature-writing 的算法研究、结果、英文、generic 路由；没有重写旧实验或审查全文参考文献。数值对照已完成评分、5578 文件的独立审计和 420 次完整计时。新增内容只报告本项目结果，没有需要新增综述支持的领域概述。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| root README：“while preserving every original change match” | 证据边界 | 该分句明确限定 IDMT；两类参考身份均无丢失，Klangio 损失随后给出。 | 高 | 是，逐身份保留区别于净计数不变。 | 保留 | 保留原文。 |
| root README：“All three third-chord assignments remained wrong.” | 内容一致性 | 三段参考分别为 E、G、E♭ major，B 与 C 均不符；没有把指标中性写成正确。 | 高 | 是，直接报告全部确认动作。 | 保留 | 保留原文。 |
| whole_change README：“two labelled and timing-only matches were lost” | 含义清晰 | 同两个参考变化同时失去两类匹配，并非四个不同变化；结果表和逐身份文件保留精确定义。 | 中 | 是，但孤立阅读可误解计数。 | 改写 | two reference changes lost both their labelled and timing-only matches |
| whole_change README：“68.47 seconds … 121.60 seconds” | 成本范围 | 两个数是 210 次各自重算声学输入的音频到区间耗时；另行保存启动、预热、评分及完整进程成本。 | 高 | 是，紧邻 separate calls that recomputed all acoustic inputs。 | 保留 | 保留原文。 |
| 图标题：“Deleting a briefly correct chord can reduce the switch count” | 论证连续性 | 三个面板覆盖全部 Klangio 编辑，参考和预测对照解释准确率下降与切换下降并存。 | 高 | 是，can 的范围由展示的有限例子支持。 | 保留 | 保留原文。 |

## 三、综合建议

将两类匹配损失改成明确的同两个参考变化。旧状态由“冻结但未完成”替换为实际确认结果，不重复附加研究流水账。保留失败、额外成本和全部第三类错误；完整记录通过链接呈现。图经视觉检查后补齐出现的 G major 图例，未改变任何数据或预测。上述措辞修订不需要重新运行模型。发现的写作特征不能证明文本由 AI 生成。
