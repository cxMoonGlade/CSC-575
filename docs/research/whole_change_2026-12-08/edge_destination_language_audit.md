# Edge-destination protocol language audit

## 一、整体观察

按 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 轴组织 [前瞻描述](edge_destination_protocol.md)，并使用 academic-language-audit。依据已完成n24结果及根代理、实现代理和独立审稿人确认的schema；未读取新去向汇总、执行分析或修改旧冻结材料。本文是既有输出的去向清单，不预告新的假说或方法结果。

三类统计对象分别陈述：原生边slot、已匹配参考ID、逐cell正确时长。正文避免把物理边是否存在、参考ID是否存活、识别时长变化混为一谈；prefix和未匹配参考范围均有明确边界。没有新增领域overview论断或综述引用需求。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 边分类段：“Record the N-prefix edge separately” | 分母与前缀 | 38,149只含相邻native events；firsttime>0的N→firstlabel另计，可影响timing/stable，不应断言prefix永不计分。firsttime0不造边。 | 高 | 是，避免漏掉旧匹配或虚增native边。 | 保留 | 保留原文。 |
| ID段：“independently: retained at the same time, retained at another time, or lost” | 两轴独立 | 原slot消失仍可能别处保留同ID；同time/pair不变也可能因已有matching竞争改变归属。不能由一个轴推另一个。 | 高 | 是，问题本身要求的区分。 | 保留 | 保留原文。 |
| ID段：“not an inventory of all reference identities” | 范围准确性 | 追踪original matched及new-only，unmatched-both仅保留参考总数分母；不得宣称每个未匹配参考都有逐ID记录。 | 高 | 是，避免扩大完整性。 | 保留 | 保留原文。 |
| 时长段：“Do not charge cell losses separately to both adjacent edges” | 加和性 | 每cell的t_new−t_old计一次，全文件和核回已保存delta；边slot变化不直接承担左右时长因果。 | 高 | 是，防止重复计数或伪因果分摊。 | 保留 | 保留原文。 |
| 末段：“Positive-cell blocks and full support are distinct descriptive geometry” | 支持与解释边界 | 部分支持cell可属于positive block但并非全支持；几何附着不意味着训练reset造成MAP变化。 | 高 | 是，保留诊断描述用途。 | 保留 | 保留原文。 |
| 末段：“No fitting, decoding … occurs” | 允许操作与成本 | 只使用两套冻结路径、保存指标trace及targets；计时记录新加载/hash/join/output，旧提取/评分仍为继承成本。 | 中 | 是，避免包装为新方法实验。 | 保留 | 保留原文。 |

## 三、综合建议

保持原生边、匹配ID、cell时长三个inventory的对象和分母固定，所有controls/nulls可追溯。前瞻描述完成后停止编辑，实际执行状态留study outputs；不更改已审计序列结果、进度记录或索引。发现的写作特征不能证明文本由 AI 生成。
