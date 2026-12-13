# Overlap-context protocol language audit

## 一、整体观察

审阅 [overlap_context_protocol.md](overlap_context_protocol.md) 全文及其数学/分层定义，沿用 nature-writing 的 manuscript / algorithmic / method + experiments / en / generic 路由，术语与论证安排见 [writing plan](overlap_context_writing_plan.md)。依据为已核context review与source audit、主流程最终设计，以及replay实现代理的精确基线核验对象。本轮没有运行重放、参考评价或新模型；协议与审查保存为新文件。

主张限定为同一事件的上下文差异能否提供可用证据。完整复现、无真值观测和参考附加分阶段写明，未把已暴露数据称为盲测。原native detector只用于核对旧输出，不产生另一分析网格。没有新增领域overview、外部论文评价、预测阈值或融合方法。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 绑定段：“record when their bindings were established” | 历史证据 | 部分raw/frame/event/CSV此前未纳入历史freeze；本轮可新绑定，但不能倒称其历史已被锁定。 | 高 | 是，区分旧保存产物与当时实际绑定范围。 | 保留 | 保留原文。 |
| 绑定段：“Bind every original target/reference byte hash before preparation” | 阶段隔离 | 全部原target/reference在新freeze按byte hash绑定；哈希读取不等于允许语义解析，只有全观测和切点保存后才附参考值。 | 高 | 是，既保持来源可核验，又不误写成整个会话从未见过这些已暴露标签。 | 保留 | 保留原文。 |
| 重放段：“exactly in dtype, shape and values”及CSV bytes | 复现对象 | NPZ每个key的数值/形状/dtype精确比较，event/prediction CSV逐字节比较，区间另对已有joint-model；不要求计时等可变metadata重现。 | 高 | 是，明确可检查的exact范围，未虚称所有文件含计时字节完全相同。 | 保留 | 保留原文。 |
| 观测段：“Analysis uses the old native times, frame indices and cells” | 输出固定 | 检测器只验证旧事件；a/b、局部P cell与global f均来自原结果，不按另一context重检测或移动时刻。 | 高 | 是，避免把时间变化混入上下文证据。 | 保留 | 保留原文。 |
| coverage段：“in this order … otherwise core” | 覆盖与选择 | no_alternate/local_edge/real_frontend_padding/context_padding/core与代码名字一致，互斥展示并保留独立flags。核心层不依赖参考，其他层不删去。 | 高 | 是，区分局部0.288秒支持完整与整个10秒context无padding。 | 保留 | 保留原文。 |
| margin段：“all original a≠b events … equality assigned low” | 有限竞争解释 | dataset内两边际中位数在读targets前固定，all/core共用四格，不重新寻bin；只是粗分层，不能声称已排除连续margin混杂。 | 高 | 是，限制分析自由度，也保留其解释能力的边界。 | 保留 | 保留原文。 |
| 参考段：“unsupported … both-wrong … supported zero differences” | 零值语义 | S=0与两个候选支持均0但其他类有支持不同；±1e−9只是参考时长差的数值零范围，不能把所有g=0当无害并列。 | 高 | 是，完整保留不支持候选选择的自然负例。 | 保留 | 保留原文。 |
| 汇总段：“using full continuous g without cancellation” | 目标与证据 | 正/负覆盖差分列累加完整连续g，1e−9只分类、不把小值抹成零收益；未应用替换，不保证相邻边界或旧匹配ID保持。 | 高 | 是，避免分类容差改变时长总量或局部差被包装为序列收益。 | 保留 | 保留原文。 |
| 边界段：“JOIN_EPS=1e-8” | 时间回连 | 只用于旧时间戳exact优先、否则唯一近邻回连；不是沿用或新增信号阈值，不改变原native时间或全局帧。 | 高 | 是，独立于效果分类1e−9，并明确唯一匹配要求。 | 保留 | 保留原文。 |
| 边界段：“Stable switches do not prove current labels wrong”及固定edge优先级 | 错误归因与分析范围 | 4027短暂正确中间标签说明stable不等于当前身份错。次级edge表仅disagreement，按initial/no_switch/labelled_match/timing_only/stable_interior/other展示，保留独立flags，且不与4格margin再全交叉。 | 高 | 是，桥接原问题而不扩大分析网格或偷换错误定义。 | 保留 | 保留原文。 |
| 成本段：“Current recovery requires a full rerun” | 成本范围 | 缺失segment输出不能从deframed缓存恢复；未来原forward数不变仍增加保存/读取/分析，当前需实测完整恢复流程。 | 高 | 是，没有将已发生计算等同于免费可用证据。 | 保留 | 保留原文。 |
| 解释段：“Overlapping gains and losses prevent treating that relation alone as a guaranteed correction.” | 推断强度 | 初稿把有益有害共享关系直接写成不支持任何selector，过于绝对。现稿只排除该关系单独提供确定性保证；是否含关联或值得后续机制检验仍按完整组别和有限控制判断。 | 高 | 否，原绝对推断超出了有限诊断能排除的范围。 | 改写（已用） | 保留现稿，并明确不能直接promote selector。 |

## 三、综合建议

协议保持为证据诊断：所有原生事件、参考支持、几何缺失和自然wrong-P/both-wrong案例完整保留。四格margin仅作有限竞争解释，不训练selector、不按参考择优、不把third类描述变成oracle纠错。

来源、模型与比较均已有暴露；后续任何方法与泛化结论仍需新的明确设计和确认。正文933词（空白分词），三个新文档的4个本地链接均有效。最终覆盖标签、时间回连、连续时长汇总和推断强度已同步主流程要求；protocol随后停止修改。本轮没有修改旧冻结材料或项目索引。发现的写作特征不能证明文本由 AI 生成。
