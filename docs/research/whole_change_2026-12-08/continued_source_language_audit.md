# Continued-source protocol language audit

## 一、整体观察

审阅 [continued_source_protocol.md](continued_source_protocol.md) 全文，沿用 nature-writing 的 manuscript / algorithmic / method + experiments / en / generic 路由，论证和术语见 [writing plan](continued_source_writing_plan.md)。实际读取旧controlled结果、n13和n14结果，接收并核对主流程最终构造参数、独立设计审查及renderer的采样率/支持定义。未运行构造、模型或评价；这里只保存新文稿。

主线是已知旧源继续存在的证据机制，非新方法成功叙事。正文区分源意图参考、原生预测与oracle诊断；三条件提供整体干预比较，不提供纯余音或单一网络结构的因果分解。没有新增领域overview或外部论文评价。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“affects existing chord evidence and outputs” | 研究任务 | 旧constant构造没有提供目标假切换，n13/n14也未满足完整目标；新干预只检验已知成分如何影响证据，未训练选择器。 | 高 | 是，接续已有证据缺口，不把新构造预写成方法改进。 | 保留 | 保留原文。 |
| 构造段：“annotated first-note times, not verified acoustic starts” | 时间术语 | 88个首注音前prefix均非静音，最大peak0.19238；只对齐XML最早note，不能把2秒叫真正声学起点。 | 高 | 是，命名直接约束起音匹配和oracle解释。 | 保留 | 保留原文。 |
| 构造段：“not verified free decay” | 物理解释 | XML末offset均到源末尾；完整和弦记录保留攻击和先前内容，末尾并未被独立核为自由衰减。 | 高 | 是，避免将continued-source条件偷换为自然余音模型。 | 保留 | 保留原文。 |
| 参考段：“the early-removal gap still carries the latest triggered source's label” | 真值语义 | 源意图参考是实验目标；early条件1.5–2秒的去除间隔仍按旧标签评价，不能把它说成当时存在唯一物理和弦。 | 高 | 是，公开评价目标与物理音频不同的部分，而非改变指标掩盖静音。 | 保留 | 保留原文。 |
| 参考段：“post-2-second stable-interior switches with the inherited 0.1-second trim” | 评价范围 | 全片和新源区间的准确率、稳定区间切换分开。early人为静音被识别为N可增加全片切换，但不能自动记作新源区间错误；新增统计沿用原0.1秒trim。 | 高 | 是，明确同一参考定义下的两个评价范围，未改预测、参考或参数。 | 保留 | 保留原文。 |
| 预测段：“raw-projection outputs on native neural events; projection-Viterbi retains its fixed frame grid” | 方法定义 | 初稿把两种projection都写成native neural grid不准确；实际只有raw P用神经事件，PV8沿用固定frame grid与penalty8。 | 高 | 否，原句会错误消除方法之间的网格差异。 | 改写（已用） | 保留现稿对两个grid的区分。 |
| oracle段：“entire … window … lies inside that interval” | 支持污染 | 使用共同区间且完整窗落入其中，防止中心已在2秒后但窗口跨过去边界；三条件支持相同，zero-frame为null。 | 高 | 是，为同波形后的比较提供明确分母和窗条件。 | 保留 | 保留原文。 |
| oracle段：“Empty projection support is null, distinct from a missed native event.”及exact tie句 | 缺失与确定性 | 没有完整P窗口不应记为“neither correct”，也不等于原生事件漏检；exact E/P tie统一使用原class顺序first index。 | 高 | 是，避免缺失改变正确性分组或引入未声明tie处理。 | 保留 | 保留原文。 |
| 解释段：“Geometric window support does not prove independence after resampling.” | 可识别范围 | at和early只在44.1k原波形2秒后完全相同；重采样和整片预处理仍可传播差异，不能唯一归因调音估计。三条件差分也不分离纯余音或单一网络结构。 | 高 | 是，将波形恒等、窗几何和完整处理分开，不推导一般不可能性。 | 改写（已用） | 保留现稿限定及后续差分解释。 |
| 汇总段：“Root-shift pairings connect the previous 22 groups into these two families” | 依赖与统计 | 复用88源，跨instrument/quality及root+5配对把旧22组连接为A2/E1两族；768条件不能当独立重复做CI或显著性。 | 高 | 是，采用描述配对，未夸大样本独立性。 | 保留 | 保留原文。 |
| 停止段：“Do not change timing or mixing ratios to induce errors.” | 事前停止 | 无相关错误/差异，或仅检测机会/截断驱动时记录不支持机制；不延长旧源、增幅或改时距直到造出错误。 | 高 | 是，防止这项证据诊断退化为结果导向参数尝试。 | 保留 | 保留原文。 |

## 三、综合建议

协议限定输入、允许的旧源移除操作、三种完整输出、参考语义、oracle支持、停止条件、依赖结构和总成本。保留全部miss/null，不把oracle窗口或已知源信息送入预测，也不把它们计为可部署识别成绩。

当前没有新实验结果、显著性、泛化保证或可用选择规则。协议838词（空白分词），三个新文档的6个本地链接均有效。最终独立文字核对完成；末次只补明post-2秒稳定切换的评价范围，protocol已停止修改。新协议、计划及本审查独立保存，不修改任何既有冻结内容或索引。发现的写作特征不能证明文本由 AI 生成。
