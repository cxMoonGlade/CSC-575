# Anchor-context result language audit

## 一、整体观察

按 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由审阅 [结果笔记](overlap_anchor_result_note.md)，再应用 academic-language-audit。实际读取固定 summaries.json 的64个主行、四个自然inventory、四类旧动作inventory、37个动作的既有flags和left/middle/right all/core totals，以及原margin/rank分位数。针对正文两例另核完整cell、A/non-A/unsupported秒和alternate覆盖。表中百分比仅由保存的stable A/non-A秒作除法，没有新增路径、阈值或模型。

独立数值审计随后在第三次尝试通过，核对419记录、38574事件、7909 runs、1956 ABA、64主行、580组行、11730角色行及74个旧branch的指标/逐IDtrace。本语言审查不重建每个原ID匹配，也不替代数值审计。另读取正式interpretation的core同意anchor来源浓度、组内完整/稳定支持差及成本补充；3397个输入/输出路径的hash与完整数值重构由独立审计完成。主文不将局部错误富集等同于安全动作，不将原19个isolated strong案例写成新选择规则的成绩。没有新增领域overview或外部论文评价。

索引收尾仅更新docs/research/README.md与results/README.md的既有入口，增加已完成n17结果，未改progress/Arbor或其他研究索引。另按根代理复读意见，将正文排名和margin段明确限定为“core flipped anchors with E/P agreement”，避免读成全部锚点。数字和分析定义均未改变。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“associated with more incorrect anchor duration” | 关联与可用性 | 原E/P argmax相同的anchor事件中，strict flip的stable non-A比例高于same，但不能由此认定每次翻转都揭示错误，或已经得到部署规则。 | 高 | 是，关联和后续动作安全性分开陈述。 | 保留 | 保留原文及首段末句限制。 |
| 范围段：“418 … A separate seven-event construction” | 统计分母 | 自然38567事件/7906runs/1955ABA构成主表；一个额外构造补齐37动作但不入自然分母。角色内部unique与重复ABA occurrences分开，26无支持文件保留。 | 高 | 是，避免复用与重叠导致数量误读。 | 保留 | 保留原文。 |
| 表前：“Percentages divide non-A reference seconds … not by event counts.” | 指标分母 | 主表数值为stable_nonA/(stable_A+stable_nonA)，不是不正确事件比例；事件数列也不把unsupported秒加入错误分母。 | 高 | 是，时长比例与事件数并列时必须明确。 | 保留 | 保留原文。 |
| 表后：“Time removed … is still supported time” | 支持和稳定区间 | reference区间合并后trim两端，裁掉的是非stable的已支持时间，不是缺失标签。完整A/non-A/unsupported仍在64行表中。 | 高 | 是，不把边界附近时长静默排除或错误重分类。 | 保留 | 保留原文。 |
| 中间对照段：“This does not isolate an anchor-specific mechanism.” | 对照解释 | middle的strict flip同样对应更多stable non-A；角色还可能重叠，不能视为独立对照。观察支持一般不确定性关联，而非仅anchor位置特有机制。 | 高 | 是，保留已冻结位置对照而不扩大因果结论。 | 保留 | 保留原文。 |
| 分数段：“median rank in original E was already second” | 冗余解释 | strict-flip core anchors的z原E中位rank为2，原winner margin明显更小。分位数只揭示原分数可含相关信息，既未排除所有新增信息，也未证明条件独立增益。 | 高 | 是，避免把另一argmax候选当独立新信号。 | 保留 | 保留原文及full-vector限定。 |
| 动作段：“three duration gains still lost original timing identities” | 原变化身份 | 37旧动作23增/6减/8零，三个增益动作仍丢旧timing IDs。十九强准则来自原duration、原两类ID和stable delta，不以净匹配数代替保留。 | 高 | 是，直接对应研究目标而非只报告正时长收益。 | 保留 | 保留原文。 |
| 两例段：“two strict flips … despite full reference support”及“no flips … yet … lost” | 两评价轴的区分 | IDMT fast_rock_7 run10左右anchor全A且全有alternate，left 2/6flip，旧动作+0.508513秒、stable−2、无ID损失。4025_phone run12左右anchor全非A却0flip，中段全A，删除损0.572350秒。案例为已保存记录，不是新阈值试验。 | 高 | 是，两方向反例限制简单关联的使用；不能据两例推总体性能或因果。 | 保留 | 保留原文。 |
| 来源段：“71 of 75 … 17 IDMT groups … stable-duration median was zero” | 集中与汇总效应 | K core同意anchor的75翻转来自7组，其中71在先前五组。IDMT只有17组可定义对应contrast，完整支持9正6负2零、中位+1.54pp；稳定支持8正6负3零、中位0。不能用汇总富集宣称跨来源一致或已排除混杂。 | 高 | 是，保留完整580组及无定义记录，不按有利子集归纳。 | 保留 | 保留原文及完整重组链接。 |
| 末段：“passed on its third attempt … 60.09 seconds” | 成本和完成状态 | 实验18.42秒；审计R1漏5派生标签字段0.76秒、R2成本字段名错误20.74秒、R3通过19.81秒，共41.31秒。实验源码未因这些审计错误修改。重组0.34秒和成本记录0.02秒另加；预执行wrapper0.758909秒及未计时编辑/诊断预览不在该总量。533.76MiB仅观察/注释工件，不含旧输入、快照和日志。 | 高 | 是，准确区分独立审计失败、原实验状态和测量成本边界。 | 改写（已用） | 保留当前通过状态、尝试次数、成本链接及范围限定。 |
| 排名段修订：“For core flipped anchors with E/P agreement” | 子集范围 | 原E rank中位2、原P中位9/5及winner margin比较均来自E/P同argmax的core anchors，不能扩到原候选不同的锚点。 | 高 | 是，需要明确这一条件，避免承接段落产生范围歧义。 | 改写（已用） | 保留当前with E/P agreement限定。 |
| docs/research索引：“418 exposed natural recordings and one legacy construction … all 37 saved actions” | 材料复用与动作库存 | 自然主表不含构造；构造只补齐旧37案例。reuses与exposed明确没有新的独立确认或新路径成绩。 | 高 | 是，简洁索引仍保留关键范围。 | 保留 | 保留原文。 |
| results索引：“without validating a new selection rule” | 完成状态与方法主张 | 诊断与独立审计完成，但没有评估新veto/selector/path；不以锚点错误富集代替完整动作保留目标。既有210文件确认失败仍保留在原表项。 | 高 | 是，区分完成一项诊断与达成研究目标。 | 保留 | 保留原文。 |

## 三、综合建议

已根据完整来源组解释和独立审计通过记录定稿，正文控制在650词内。保留all/core、anchor/middle、原full24分数冗余以及完整37动作两轴；不根据局部高错误比例新增veto或按个案挑有益动作。固定数据已经暴露，结果不是新确认。

正文603词（空白分词，含表），三个结果写作文档原有8个本地链接均有效；本轮另核两个索引与结果正文/语言审查合计24个本地链接，全部有效。正文只处理保存的固定汇总；后续按授权更新上述两个索引，不改冻结协议、实现、测试、progress/Arbor或实验产物。n17协议SHA仍为1241e5974c416fc435fab08c2bb1937eabcf0126ba77a8d5efa71003e4cb0430；n16协议SHA亦核对未变。发现的写作特征不能证明文本由 AI 生成。
