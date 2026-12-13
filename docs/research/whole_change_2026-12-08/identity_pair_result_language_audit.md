# Ordered-pair result language audit

## 一、整体观察

审阅 [identity_pair_result_note.md](identity_pair_result_note.md) 全文、一张汇总表及本地链接，沿用 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由。实际读取完整人口组汇总、相关来源组汇总、完成标记和独立审计run.json；另遍历1122份逐文件记录核对157个S内部唯一匹配中的151个旧timing未匹配，以及37旧动作的9个matched-change端点、Q无target入top和7个stay偏好。没有运行新预测、改动分数或重做声学提取。

表格将集合覆盖与唯一正确身份分开，同时保留所有参考匹配、原神经run内部匹配及稳定边的变化偏好。稿件没有把理想模板枚举写成录音识别收益，也没有把诊断pair统计写成输出recall。N/S整体比较、Q局部非零收益的来源集中，以及对旧失败动作未提供正确pair的结果均保留。未见集中套话、机械重复或创新夸大。

位置按正文自然段自编号，表格单列；引文来自实际稿件。没有新增领域overview论述或外部文献评价，未声称已补齐新的综述核验。术语和主文分配见 [writing plan](identity_pair_result_writing_plan.md)。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 第2段：“Reference changes were matched one-to-one to all original event edges, including repeated-label events.” | 统计定义 | 该网格包含所有原event边；pair目标计数不等于原NN完整序列的labelled-match数。535个internal中有34个原timing已在其他边匹配，因此未将535统称漏检。 | 高 | 是，直接约束表格解释，不能删为一句泛泛的matched changes。 | 保留 | 保留原文。 |
| 表头：“Covered / uniquely correct” | 并列与身份选择 | Q在4675个matched边覆盖712个目标，却只284个唯一正确；stable的30102个stay偏好均有24重身份并列。单独报告coverage会改变结论。 | 高 | 是，平行列出两个不同量，不是机械重复。 | 保留 | 保留原文。 |
| 第3段：“These preferences describe the fixed scores, rather than switches made by a recognizer.” | 输出任务边界 | R对非恒定D必有正向pair，故所有stable边均strict change；没有据它生成新的完整输出。 | 高 | 是，避免把32915解释为新增错误切换数。 | 保留 | 保留原文。 |
| 第4段：“All 18 uniquely correct Q pairs came from five IDMT pieces; 11 came from pop_7 across two related recording sets.” | 来源集中与依赖 | 来源组汇总为folk_1、pop_7、classical_1、pop_5、ska_4；pop_7在两种录音条件出现共11次，不能算11个独立音乐实例。 | 高 | 是，非零局部收益保留，同时限定外推。 | 保留 | 保留原文。 |
| 第4段：“At nine reference-matched change endpoints … Q covered none of the target pairs and preferred stays at seven.” | 与原失败问题的联系 | 对全部37旧动作端点核对得到9个matched change、Q top coverage0及stay7；不是挑选单个失败例子。 | 高 | 是，说明该诊断尚未为已有边界丢失提供可用的pair解释。 | 保留 | 保留原文。 |
| 第5段：“Of S's 157 internal matches, 151 lacked an original timing match” | 潜在收益与实际收益 | 151是目标身份与原timing标志的交叉计数，没有应用选择器或重新解码，不能称recall增加151。随后明确未转成可靠选择规则。 | 高 | 是，保留可用信息的线索，并避免将oracle分组当推断规则。 | 保留 | 保留原文。 |
| 成本段：“Original neural and projection evidence was reused” | 成本范围 | prepare/observe/annotate为0.81/6.82/17.07秒，审计33.43秒；原FFT和模型未重新推理。 | 高 | 是，避免将缓存诊断成本包装为完整识别方法运行时间。 | 保留 | 保留原文。 |

## 三、综合建议

主文使用一张表承载全部四score的核心计数，正文解释stay并列、来源集中和旧动作失败，不重复理想枚举。完整九组、来源组、cell覆盖、rank与37动作记录保存在链接中。保留S与N的整体差异，避免只凭已知参考变化的内部子集宣称S更好。

本稿未新增调scale、改cosine、加阈值或输出解码的建议。结论限于现有绝对投影证据包含一些候选身份，当前比较仍未建立预测时可靠选择依据。独立审计已通过；该状态仅确认保存分数、并列、目标关联和汇总，不等同于方法验证成功。

本轮只保存结果笔记、写作计划及本审查，未修改冻结程序或实验材料。正文531词（空白分词，含表），三个文件中的6个本地链接均有效。发现的写作特征不能证明文本由 AI 生成。
