# Ordered-pair protocol language audit

## 一、整体观察

审查对象为 [identity_pair_protocol.md](identity_pair_protocol.md) 全文、公式、四分数表及本地链接。沿用 nature-writing 的 manuscript / algorithmic / en / generic 路由，本次新增 method 章节指引并继续使用 experiments 规则；academic-language-audit 用于本独立记录。协议正文889词，处于约定的小型诊断协议体量。

实际读取既有时间诊断及协议、原证据manifest路径，并核对 [模板枚举](../../../results/whole_change/template_difference_geometry/result.json) 中的状态、精确秩、差分重复数、top-set直方图和C→F例子。未重跑枚举，也未运行新的录音诊断。共同衰减界限在主流程独立代数复核后，以明确条件写入；没有将其描述成实测结果。

论证按“允许转移不能确认身份 → 固定全pair比较 → 观察后注释 → 结论边界”组织。研究重述对应既有 creative-thinking 的F2，去除锚点必然正确的隐含假设对应F4；均不构成领域新颖性主张。本协议没有新增领域overview论述或外部论文评价，因此未以无关综述凑数。


追加审阅 [template_difference_derivation.md](template_difference_derivation.md) 全文、全部等式及条件：核对R与前反向S差值、Q的平方展开、秩导致的恢复关系、分量不等式、共同衰减三种范围及等号条件。此次为文字和推导连续性复核，没有重跑枚举或实测。

以下位置用章节名及原文片段定位。核心风险是把理想可辨识性、数值唯一性、真实识别效果和全序列成功混为一谈；协议已逐项区分。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| Algebra：“With ideal … R has a unique maximum for 264 pairs … Q … 456 pairs” | 证据范围 | 数字来自现有24模板的有限枚举，条件是观测差恰等于真实模板差；后文明确未证明真实录音效果。 | 高 | 是，必要的机制依据，不应改写成识别准确率提升。 | 保留 | 保留原文。 |
| Algebra：“The fixed scale of one makes the squared template distance a change penalty that depends on the candidate pair.” | 隐含尺度 | Q未拟合参数，但仍固定采用单位模板尺度及pair相关变化代价；仅写no threshold容易使读者误以为没有模型尺度。 | 高 | 是，解释公式如何影响变化/保持偏好。 | 保留 | 保留原文。 |
| Algebra：“a correctly directed ideal change with … makes Q prefer stays; unequal attenuation is outside this calculation” | 条件边界 | 共同衰减解析只适用Δm=α(Tb−Ta)。低于一半时stay偏好是固定Q的模型后果，不是新增算法阈值；不外推到不等衰减。 | 高 | 是，限制紧邻其所约束的理想模型结论。 | 保留 | 保留原文。 |
| Material 初稿：“from the two completed third-state studies” | 路径归属 | 部分原始evidence物理位置在更早的complementary_evidence目录；读者应按已审计manifest绑定读取，而非假定目录归属。 | 高 | 是，原表述可指来源，但复现路径应更准确。 | 改写（已用） | Read the original evidence files listed in the temporal diagnostic manifest, whose bindings were inherited from the two completed third-state studies. |
| Observation：“by more than epsilon”；完整top set及1-based best/worst rank公式 | 数值定义 | 精确说明大于eps才是strict，边界相等落入tie；避免自然语言“by epsilon”留下≥与>歧义。完整集合区分目标被包含与身份唯一。 | 高 | 是，复现所需定义，不属于为结果调节决策阈值。 | 保留 | 保留原文。 |
| Observation：“within-class score differences in R and Q must not exceed epsilon” | 浮点与身份唯一 | 505个模板差等价类包含zero；R/Q在同类的理论分数相同。该检查防止末位浮点差制造唯一身份；不对可区分绝对身份的N/S施加错误等价要求。 | 高 | 是，数值完整性条件，与top-set容差一致。 | 保留 | 保留原文。 |
| Reporting：“These fractions expose pooling contamination; they do not filter observations.” | 分析目的 | 左右cell目标覆盖及可评分比例用于解释混合，并非按真值筛选更有利的边。所有四类别及null目标保留。 | 高 | 是，准确说明诊断信息的使用方式。 | 保留 | 保留原文。 |
| Reporting：“Reused evidence makes these diagnostic costs, not end-to-end recognition runtimes.” | 成本范围 | 原始E/P直接复用；阶段GNUtime不能被写成新完整识别方法的运行速度。 | 高 | 是，决定成本结论含义的必要限定。 | 保留 | 保留原文。 |
| 推导，rank与均匀分量段原句：“cannot change the ordering of candidate template differences” | 范围清晰度 | 该结论针对既定R/Q排名；泛称ordering可能被理解为任何候选比较准则。修改只限定所指，不改公式。 | 中 | 是，原句在上下文中可懂；明确分数名称更直接。 | 改写（已用） | cannot change candidate rankings under $R$ or $Q$ |
| 推导，共同衰减段：“Equality requires $u=v$.” | 推理连续性 | 当α>1/2时两项系数为正、两括号非负；等号要求范数平方与内积相等，故差向量相同。仅同一差向量的有序pair仍可并列，随后一句已明确。 | 高 | 是，完整保留理想条件和alias限制，没有推出录音识别保证。 | 保留 | 保留原文。 |

## 三、综合建议

已修订实际证据路径、固定尺度含义、严格比较符号，并在定义epsilon之后说明等价类检查。协议保留四个固定分数、576候选含24stay、完整top集合、原始P/E、观察先于注释、分层比较、cell覆盖和完整成本。没有增加尺度搜索、阈值选择、预测解码或真值筛选。

数值结果仅限已完成的理想模板代数；录音pair排名、稳定重弹的change偏好及跨来源支持仍待冻结后的唯一一次诊断。即使pair排名改善，何时切换、短暂正确中段及全序列替代仍须另有证据。没有声称旧relative gate已被修复或提出新的声学信息。

推导文档仅将一处模糊的candidate ordering改为R/Q排名，其余公式、数字与边界保持原样；协议代数段只增加该文档链接，未重复枚举或扩充主论证。

全部本地链接已核对，目标存在。后续代码若改变上述定义，应先修改并重新冻结协议，而非用结果反推参数。发现的写作特征不能证明文本由 AI 生成。
