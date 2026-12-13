# Edge-reliability result language audit

## 一、整体观察

按 nature-writing 的 manuscript / algorithmic / experiments / en / generic 轴及主文压缩规则组织 [结果笔记](edge_reliability_result_note.md)，再用 academic-language-audit 检查。实际读取完整汇总文件的结构、两dataset的主标量、record行的固定计数合计、六个B类别和四个A正例分解；未打印或复写完整行。与冻结协议和既有n12语义核对。现已读取独立审计run和最终成本账本：418文件、145组、38,149边及全部新汇总重构一致，首轮通过；本语言审查本身没有重跑数值审计。

主文以P与唯一N对照的失败为中心，用一张表给出AUC及真正参与AUC的分母，随后交代完整候选库存。次级正例和反例同时保留，不用共位机会或高rank替代主检验。没有新综述性论述或外部文献主张。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首结果句：“above chance but below the neural change-versus-stay margin” | 比较尺度 | 两组P AUC均>.5且低于同边N AUC；只说明固定标量比较失败，不扩大成投影无信息。 | 高 | 是，同时保留正关联与强对照。 | 保留 | 保留原文。 |
| 定义段：“Correctness meant equality to the local ordered reference target” | 任务范围 | 局部pair target不是整个输出准确率或旧匹配ID保留；匹配真变化处错误和弦也为负例。 | 高 | 是，AUC解释所必需。 | 保留 | 保留原文。 |
| 表后：“These 832/1,636 edges are the defined-AUC subsets” | 分母一致性 | AUC只在含两类record定义，832/1636不能与全targeted2927/2889混用；未知目标保留，P rank缺失为0。 | 高 | 是，避免把子集AUC当全候选统计。 | 保留 | 保留原文。 |
| 表后：“requirement to pass every single-group omission also failed” | 量词准确性 | universal要求失败不等于每个omission失败，IDMT单个仍有3个通过。主文没有混写。 | 高 | 是，短文保留准确量词。 | 保留 | 保留原文。 |
| 分解段：“without uniquely correct S identities” | top-set语义 | N-only表示S不具有唯一正确top，不必是唯一错误S；正文避免把tie当确定错误。 | 高 | 是，与继承top-set判定一致。 | 保留 | 保留原文。 |
| 次级段：“this descriptive analysis cannot rescue A” | 主次边界 | B正确7/89之外完整保留wrong和unknown；事后不把次级可用性升级成方法成功。 | 高 | 是，沿前瞻协议。 | 保留 | 保留原文。 |
| 末段：“23.21 process-wall seconds plus 1.06 seconds of tests” | 状态与成本 | producer12.53s加独立审计10.68s，两个formal wrapper合1.064345328s单列；没有重复加入nested timers，旧提取/评分排除。 | 高 | 是，完成后以有来源的实测替换pending状态。 | 保留 | 保留原文。 |

## 三、综合建议

保留一张AUC表及完整分母，数据细目留原汇总。最终定稿只替换审计状态和成本句，没有根据结果变更主张、比较方向或筛选。审计通过后在docs/research/README.md与results/README.md的既有条目添加短链接，表述固定投影rank未超过N margin；不动冻结材料。所有成对数字按Klangio/IDMT一致顺序；主文以明确课程项目范围代替长审计日志。

发现的写作特征不能证明文本由 AI 生成。
