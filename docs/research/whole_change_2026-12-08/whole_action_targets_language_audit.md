# Whole-action target protocol language audit

## 一、整体观察

按 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 轴组织 [前瞻协议](whole_action_targets_protocol.md)，再用 academic-language-audit 审查。实际读取已冻结 n17 协议、旧 exposed/idmt 审计文件的顶层与 ABA 行字段结构，并结合两位实现/审查代理核定的计数和动作定义。没有调用评分、读取新 joined outcomes、训练模型或修改旧冻结材料。根代理另提供的只读核验事实为418 normalized references exact、208旧baseline metrics exact、922动作几何 exact；正文据此规定复用守卫，不宣称缺失1033后果已算出。

问题是 duration-only proxy 与完整 action protection 是否不同，以及正负目标是否跨来源组存在。它不是方法效果试验，也不是证明可用互补的实验。三类固定目标分别命名 isolated_strong_criterion、preservation_failure 和 remaining_neutral；正文先给完整定义，避免把独立动作后果误读为预测时安全选择。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“a duration-only proxy differs from complete action protection” | 研究问题 | 正确秒数增加可能同时丢真实变化；本清点核对目标差异与跨组支持，不把有目标当作有预测证据。 | 高 | 是，直接承接原完整研究目标。 | 保留 | 保留原文。 |
| 范围段：“all 1,955 natural A–B–A triples” | 总体与依赖 | 全部自然 860 K/1095 IDMT，418 文件/145 来源组；不混入旧构造，不按 gate、支持或已知结果删样本。 | 高 | 是，完整总体是可行性问题的一部分。 | 保留 | 保留原文。 |
| 动作段：“Each action is applied alone.” | 操作定义 | 原 E 中只把该 middle 的 B 改为 A，时间与 N prefix 保留；独立后果不能推联合删除效果。 | 高 | 是，避免把局部目标写成新全序列方法。 | 保留 | 保留原文。 |
| 标签段：“isolated_strong_criterion for this conjunction” | 安全与监督含义 | Δcorrect≥−1e−9、两类原 ID 全保留及 stableΔ<0 三项同时成立；preservation_failure 为时长下降或任一旧 ID 丢失，remaining_neutral 为余项。它们依赖参考标注，不可直接在预测时使用。 | 高 | 是，定义代码名而不声称已学到安全规则。 | 保留 | 保留完整条件和 isolated 限定。 |
| 复用段：“Calculate only the 1,033 missing outcomes” | 已有证据与新成本 | 922 行已有完整同定义独立后果，分别397/525；producer 不重复旧计算，audit 仍重构全部1955，不把旧证据包装为新实验。 | 高 | 是，说明必要工作和核验范围。 | 保留 | 保留原文。 |
| n14 段：“does not encode whole-run B→A identity preservation” | 监督目标与允许动作 | n14 候选为原 B 与 P argmax，按 P argmax=A/B/other 报 mixed-cell support 与 target mass，agreement/零候选支持（含 both-wrong）不贡献 binary 监督；整段 B→A 的候选与全输出后果通常不同，不能把本表当作旧事件 selector 已有正确训练目标。 | 高 | 是，解释固定描述库存的用途。 | 保留 | 保留原文。 |
| 分组段：“For each held-out source group” | 可训练性覆盖与泛化 | 全145组逐一留出，统计剩余同dataset含 strong/preservation-failure 的来源组数并留 absent-class flag；无ABA组和零支持组不剔除，至少两组也不代表统计充分。 | 高 | 是，区分目标可用性和泛化保证。 | 保留 | 保留覆盖清点限定。 |
| 冲突段：“498 adjacent-centre pairs only as a conflict inventory” | 独立与相互作用 | 邻近动作共享运行和边界；本清点不组合，不把各自 strong 相加成 joint guarantee。 | 高 | 是，针对真实依赖而非泛泛免责。 | 保留 | 保留原文。 |
| 末段：“cannot show that existing observables predict these targets” | 目标可行性与方法证据 | 表中参考辅助标签可支持后续明确监督问题，但尚无预测时 selector，也没有训练或方法提升验证。缓存成本仍测量，旧提取/评分成本另计。 | 高 | 是，完整交代允许的推断范围。 | 保留 | 保留原文。 |

## 三、综合建议

保持短前瞻清点协议，不扩展为新模型方案或误差挑选流程。已核旧 v2 selected 与 n17 eligible 对应同一锚/谷资格谓词，复用行将逐例验证相等，原动作几何/身份 trace exact，连续秒数用 rtol=0、atol=1e−9；full-state operation 单列，不能把第三类重标后果当成 B→A 删除后果。每组留出后剩余同 dataset 的正负目标来源组数及 absent-class flag 只是覆盖清点，不证明统计充分。根代理已批准科学范围，实现方已确认 schema settled；现改为前瞻固定状态，等待 source-bound tests 和 preparation freeze，不表示新后果已计算。成本措辞仅承诺 stage wall/storage 和已记录的 nested loading/hash/scoring，不补造未记录细分。所有旧结果、依赖组和成本边界保持可追溯。文稿本身不执行新 counterfactual scoring，不更新索引或现有报告。

协议 445 词，最终 SHA256：`95f2fbaa568b913dec489ef403410b8f7701f5a29dbf00f677e01c89850580e5`。状态及成本措辞更新后停止编辑；未改变动作、假设或判据。

发现的写作特征不能证明文本由 AI 生成。
