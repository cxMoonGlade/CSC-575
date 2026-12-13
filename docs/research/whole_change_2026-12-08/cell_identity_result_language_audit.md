# Cell-identity result language audit

## 一、整体观察

按指定 nature-writing 的 manuscript / algorithmic / experiments / en / generic 轴审阅 [结果正文](cell_identity_result_note.md)，并按 academic-language-audit 独立检查措辞。实际读取完整评价文件中预定对比及两 dataset 的标量字段，没有展开大型 group_rows；另读取完整独立审计 run.json、成本账本和已有数值状态说明。语言审查不替代数值审计，也没有重拟合、重新评分或查看 R1/R2 部分预测内容。

主线是预定 combined-cell 候选在两 cohort 的完整目标均失败，CE 组合优势只在 Klangio 达到原判据。独立审读后将首段的两个比较拆开：CE 相对各 point 对照下降，主候选的准确率和原变化损失则相对原 E，避免误读为 F/FC 相对 point 的准确率下降。两张短表分别报告六头 CE 和原模型至主候选的完整输出，避免用概率损失改善替代正确时长、假切换或原变化身份保留。正文不引入领域 overview、外部文献或新的候选。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“failed the complete output criteria on both datasets” | 结论范围 | 两组正确时长下降、stable switches 增加且丢原 labelled/timing IDs；不能由局部 CE 收益宣称目标完成。 | 高 | 是，直接报告预定候选和预定标准。 | 保留 | 保留原文。 |
| 方法段：“one frozen representation F” | 表示与训练范围 | F 是首次 chord-branch GRU 输入的 768 维表示，另用原 12 维 chroma；不能扩大到所有神经表示或把 chroma 与旧 24 类投影分数混称。 | 高 | 是，精确命名本次固定输入。 | 保留 | 保留原文。 |
| 样本段：“Each of 145 source groups was held out once” | 泄漏与曝光边界 | 新头及训练变换排除对应留出组，但所有材料已暴露，旧骨干训练/语料曝光未被 LOGO 消除。26 文件和六组零支持保留，定义 CE 组数分别为 81、58。 | 高 | 是，分开新头隔离和既有曝光。 | 保留 | 保留原文及末段曝光限制。 |
| 表后：“Each point/cell comparison refits its whitening and head” | 因果归因 | 对角比较同时改变输入及拟合映射；只能报告 cell-based heads 的 CE 更低，不能把差异单独归于平均操作或物理持续成分。 | 高 | 是，说明影响解释的具体混杂。 | 改写（已用） | “Each point/cell comparison refits its whitening and head, so it does not isolate averaging.” |
| CE 段：“on IDMT it exceeded chroma-cell CE by 0.009839” | 指标与选择 | 主候选 IDMT CE 1.482471 高于 chroma-cell 1.472632；Klangio 0.637663 低于两个 cell 单源。不按结果替换主候选，也不把此 CE 判据失败扩为所有指标无互补。 | 高 | 是，保留分数据集的实际结果。 | 保留 | 保留原文。 |
| 完整输出段：“Lost identities are original reference matches” | 原身份而非净匹配 | K 丢 labelled/timing 644/254，IDMT 204/73；净匹配数不能证明原变化保留。accuracy 以参考支持秒为分母，完整输出包括初始 N 前缀。 | 高 | 是，解释表列的实际对象。 | 保留 | 保留原文。 |
| 限制段：“one fixed local representation, linear-head family, penalty and readout design” | 有限证据 | 失败约束本固定试验；不证明所有表示缺乏互补，也不能识别旧 pulse 监督的因果作用。少数类仅两组，不能由 LOGO 声称新语料确认。 | 高 | 是，限制与设计直接相关，未把不确定性扩成普遍不可能。 | 保留 | 保留原文。 |
| 末段：“The independent audit … passed” | 审计和效果区分 | 完整审计首次通过，核 870 模型、2,508 预测、3,344 指标及原身份 trace；其通过表示记录一致，不表示方法目标通过。 | 高 | 是，独立审计事实与首段科学结果各自清楚。 | 保留 | 保留原文。 |
| 末段：“1,515.97 process/test-wall seconds” | 成本口径 | 独立账本将 producer 1144.53、前置审计 35.74、完整审计 296.63、两次合成 7.87、预测试 26.56669 和 benchmark 4.63 秒相加；bookkeeping 0.62 秒另列。24.40 GiB 指三代 study 文件去重复后大小，不含四个审计目录。嵌套计时不重加，旧 chroma 原提取不包含，不能称部署成本或总研究时间。 | 高 | 是，精简主文仍保留成本边界。 | 保留 | 保留原文及账本链接。 |
| 历史状态说明新增：“Historical status … before R3 execution” | 跨文件一致性 | 旧说明在 R3 真实拟合前写成，其未评价状态当时准确；保留历史失败事实并链接后来完整结果，避免读者误以为现在仍未执行。 | 中 | 是，日期与阶段标记优于重写旧失败过程。 | 改写（已用） | 保留历史时间限定和 completed result 链接。 |

| 两个索引：“combined-cell candidate … fails … both datasets” | 状态同步 | docs/research/README.md 新增一个结果入口；results/README.md 在原 whole_change 行接一句，保留此前确认失败及诊断结果。不把 n18 加入新鲜确认样本数，也不称原研究目标完成。 | 中 | 是，短索引只给当前结论及正文链接。 | 保留 | 保留两个简短入口。 |

## 三、综合建议

正文 565 词，数值恢复通过链接交代，不压过科学结果。两组完整输出均失败和有限 CE 优势同时保留；不把较低 CE 写成减少假切换，不以原事件网格不变推断变化身份不变。所有来源、完整行和失败记录保持原样；未修改冻结协议、代码或测试。

发现的写作特征不能证明文本由 AI 生成。
