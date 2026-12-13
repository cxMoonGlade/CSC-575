# Anchor-context protocol language audit

## 一、整体观察

依据指定 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 路由，审阅 [overlap_anchor_protocol.md](overlap_anchor_protocol.md)，再按 academic-language-audit 检查语言和证据边界。实际材料为已完成的 [候选审查](overlap_anchor_review.md)、原冻结context协议、根代理最终定义及实现代理同步的exact tie/分组规则。没有读取新的joined outcomes、n13目标语义或n11旧动作后果，也没有执行新实验。

正文依次说明范围与阶段隔离、原run/event观测、参考附着及两评价轴、解释限制与成本。模型和报告规则在看联合结果前确定；文稿没有声称代码已冻结、实验已完成或审计已通过。这里的审查仅针对写作与定义一致性，不替代后续独立实现审查或数值核验。没有新增领域overview或外部论文评价。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 材料段：“all 418 … 38,567 … one specified legacy construction” | 主分母与旧案例 | 418自然文件构成primary；另一个4.5秒、7事件构造仅补齐37旧动作，不能与自然主表混合，也不能因无alternate而造窗。 | 高 | 是，明确观察总范围与主统计范围不同。 | 保留 | 保留原文。 |
| 阶段段：“opaque byte hashes … not n13 target/reference values or n11 old-action outcomes” | 参考隔离 | prepare可绑定原始字节而不读语义；所有观察完成后才附目标与旧后果。数据原本已暴露，这种顺序并不构成新盲测。 | 高 | 是，区分可用预测量、文件完整性和事后评价。 | 保留 | 保留原文。 |
| run段：“shared across triples is one unique run” | 重复统计 | 全部ABA可共享anchor，同一run也可兼任anchor和middle。主表在角色内部去重，ABA occurrence另存，不能视为独立重复。 | 高 | 是，防止长链或多通道造成虚增证据。 | 保留 | 保留原文。 |
| 分数段：“original full 24-class vectors … no epsilon changes score ordering” | 信息冗余与并列 | z可能原本就是次高候选；ordinal使用first-index，区间rank保留完整exact ties。E/P同argmax使旧a/b margin为零，不能当高置信或已控制所有24维信息。 | 高 | 是，避免把新增argmax等同新增独立信息。 | 保留 | 保留原文。 |
| alternate段：“a remains tied … in the alternate vector” | 分类语义 | flip_original_tied指原标签a在alternate向量仍并列最高，不是z在原E向量的排名。tied flip未严格排斥a，不能与below_top合并。 | 高 | 是，名称易误读，须保留向量归属。 | 保留 | 保留原文。 |
| alternate段：“Group projection agreement by b=a” | 两种同意定义 | 主表使用argmax(P)==a；P_a_is_top另存。在并列时a可属于最高集合却不是first-index赢家，两标志不可替代。 | 高 | 是，正文与实现代理确认的主分组一致。 | 保留 | 保留原文。 |
| 参考段：“Use the central normalized chord reference”及“Reference support comprises stable and other supported time” | 支持量与边界 | 按独立审读和根代理附件语义，先由中央normalize/chord-reference合并相邻同类参考区间并排除N/unsupported标签，再对每个结果两端各收缩0.1秒；不是逐输入片段或逐event裁剪。被裁掉的已支持时间仍有参考，不能当unsupported。mixed A/non-A秒与stable版本分别报告。 | 高 | 是，避免边界误差被错误归因或消失。 | 改写（已用） | 保留当前归一化后裁剪的明确顺序。 |
| 主表段：“role tables may overlap … no new bins or predictive thresholds” | 分组与分析自由度 | anchors和middles角色可重叠；64自然主行之外，145组×all/core×role共580个sourcegroup行，各含8个关系类别。原margin/rank仅报告分位数，不额外搜索bins或聚合规则。 | 高 | 是，保留有依据的对照而不转成参数搜索。 | 保留 | 保留原文。 |
| 动作段：“every lost original labelled and timing-match identity” | 原变化保留 | 保存37个full_state_relabel案例及其他branch trace；不能以净匹配增加或正确时长增加抵消原ID损失，也不能把分支当额外独立case。 | 高 | 是，与原研究目标及既有负结果一致。 | 保留 | 保留原文。 |
| 动作段：“preservation … isolated_strong_criterion” | 描述标志与方法 | duration≥−1e−9且两类旧ID均无损为preservation，stable_delta<0另存，AND只是旧孤立动作的描述；不编辑路径、不选择新规则。正确anchor和有益动作也不互为充分条件。 | 高 | 是，明确两条独立评价轴及数值容差。 | 保留 | 保留原文。 |
| 成本段：“cached analysis is still measured work” | 成本边界 | 原神经replay已经完成；新阶段仍需加载、hash、join、validation、annotation、export/storage与audit。没有把缓存使用写成免费，也未给未测时间。 | 中 | 是，符合实际复用范围。 | 保留 | 保留原文。 |

## 三、综合建议

保留“anchor支持是否可靠”和“旧完整动作是否保持正确时长及原变化”两轴。前者不能保证后者，后者也不能反向证明anchor正确。主表和37案例对照服务于检验旧方法前提，没有新selector、veto、学习器或输出路径；负面结果只约束当前固定诊断。

协议正文929词（空白分词），独立设计审读认为与根代理当前API定义一致，建议的中央normalize后trim顺序已补入；根代理后续确认的N/unsupported排除、时长分解与64/580行数亦已对齐。三个写作文档的5个本地链接有效，协议SHA为1241e5974c416fc435fab08c2bb1937eabcf0126ba77a8d5efa71003e4cb0430；此版本停止修改供冻结，但不提前声明执行或数值审计通过。既有n16协议、结果笔记、源码和实验记录均未修改，原n16协议SHA核对未变。发现的写作特征不能证明文本由 AI 生成。
