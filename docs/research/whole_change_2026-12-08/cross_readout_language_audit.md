# Cross-readout protocol language audit

## 一、整体观察

按 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 轴检查 [前瞻协议](cross_readout_protocol.md)，再按 academic-language-audit 审阅。来源为已读 n18 固定协议、完成结果、完整审计及独立审稿人给出的交叉输入设计。未执行 n19、读取新 joined outcomes 或改动 n18 冻结材料。根代理已接受科学设计和范围，19 项语义测试已通过，最后源码检查仍在进行。只更新开头为前瞻状态，等待 source/test checks 及 preparation-stage freeze；没有真实 n19 预测或机制结果。

论证只针对固定映射间的概率收益迁移。n18 的 point/cell 对角比较重新拟合了变换和头，因此本草稿把输入变动与映射变动分开；不把线性读出结果写成物理持续性证明、原 pulse 监督因果解释或可安全编辑序列的证据。没有新增领域 overview 或外部文献。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“each used its own fitted whitening and classifier” | 比较解释 | 原对角差异同时涉及输入与映射，不能直接归因平均操作；固定头再换输入检验的是同一映射下的概率转移。 | 高 | 是，提出下一问题所需的最短事实链。 | 保留 | 保留原文。 |
| 观察段：“the first letter denotes the fitted mapping” | 术语歧义 | pp/pc/cp/cc 容易混淆头和输入；必须写明 pc 用 point 头接 cell 输入，每个头始终保留自己的 whitener。 | 高 | 是，可复现定义而非冗余缩写。 | 保留 | 保留命名及两个交叉例子。 |
| 观察段：“Reconstruct pp and cc … exactly” | 旧预测一致性 | 必须先验证固定映射重建原 diagonal；否则交叉差异可能来自实现而非输入。全部四输出保存后才读目标语义，预备 bytehash 不等于提前评价。 | 高 | 是，针对本诊断可解释性的必要控制。 | 保留 | 保留原文。 |
| 评价段：“all four differences” | 判据与选择 | 两个头乘两个 dataset 共四项，固定每项 cell minus point CE <−1e−9；不能只报告有利格，不能按结果换候选。 | 高 | 是，写清同时成立的有限判据。 | 保留 | 保留原文。 |
| 评价段：“every lost, newly matched and reassigned … reference ID” | 完整后果 | CE 是概率指标；四种输出 pp/pc/cp/cc 均分别保留相对原 E 的 lost/new/reassigned labelled/timing reference IDs；每头 point→cell 的同类 trace 另列。净匹配不能证明真实变化未丢。 | 高 | 是，继承原研究目标而不把诊断晋升为方法。 | 保留 | 保留原文。 |
| 解释段：“outside a mapping's training distribution” | 干预边界 | 交叉输入可能落入训练未见区域或原 null space。结果是固定映射的有限转移表现，既不证明物理机制，也不排除其他表示。 | 高 | 是，直接关系到正负结果的可解释范围。 | 保留 | 保留原文。 |
| 成本段：“Separate these new costs” | 成本范围 | 当前仅缓存级变换和评价，但原提取、chroma 和训练不可视为免费；新阶段及失败仍需实测。 | 高 | 是，不用未知成本预先宣称效率。 | 保留 | 保留原文。 |

| 末句：“This diagnostic performs no new …” | 当前操作范围 | 限定本次诊断不新增训练、数据或选择输出，不禁止后来基于证据另行设计方法。 | 中 | 是，避免把当前协议边界写成未来研究禁令。 | 改写（已用） | “This diagnostic performs no new data collection, learning, threshold search or output selection.” |

## 三、综合建议

根代理已认可设计；补清四输出相对原 E 与各头 point→cell 的两套完整身份追踪，以及仅限当前诊断的操作边界。开头现标记为准备进入 source/test checks 及 preparation-stage freeze，未声称已经冻结或开始真实预测；其余协议正文保持不变。先写固定组合和数据屏障，再写四项概率判据、全部硬输出后果及分布外限制，避免以新结果前景替代尚未执行的证据。此稿没有方法成功叙事、调参建议或追加数据。

状态句更新后协议 SHA256：`0078d0140ca3f65506cb502920d5998b1f26d69ac0ac0bd34b15dfa0e50b0398`。协议停止编辑，供根代理绑定最终源码。

发现的写作特征不能证明文本由 AI 生成。
