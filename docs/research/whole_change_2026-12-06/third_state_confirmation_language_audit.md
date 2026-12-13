# Confirmation result language audit

## 一、整体观察

审阅范围为 [结果笔记](third_state_confirmation_result_note.md) 的全部正文、两张表及本地数据链接；另读固定协议、已有 development 结果、完整本轮 summary/per_record/isolated_actions 和两份 4011 原始预测 CSV。未审阅整个项目报告或参考文献库。补稿后读取完整 timing/summary.json、timing/run.json 和独立审计 run.json，核对210份录音、420次重新计算调用及全部输出一致。主流程已检查展示全部三次 Klangio 修改的图；本审查核对其链接、图注和正文关系。

沿用 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由和既有术语。主线为“两个数据组的不同结果 → 删除短暂正确预测的反例 → 同时间控制检验第三类身份收益”，而非按运行先后罗列。没有集中套话、夸大创新或机械重复；关键问题是准确表达有限材料上的保留标准，以及常和弦控制仍有起始转换。

以下位置按正文自然段自编号，表格与图注单列；引文来自本次实际稿件。审查涉及九类检查，但仅列出有明确作用的修改和保留判断。正文只报告本研究数据和固定方法，没有新增需要综述支持的领域 overview 论述，因此未引入或声称核对三篇综述。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 第2段：“retention of every original labelled and timing-only reference match within each file” | 证据边界与指标定义 | 本轮判据要求逐文件保留原参考变化身份；仅写净匹配数不变会掩盖旧变化被新变化替代。该句与两类 identity trace 一致。 | 高 | 是，必要的判据定义；不能压成泛泛的 recall preserved。 | 保留 | 保留原文。 |
| 第3段：“Its two interior switches disappeared because the brief correct prediction became the surrounding wrong C prediction.” | 逻辑连续性 | `4027_line` 20.19657–20.57436 s 中段全为参考 F，固定删除将该段变成 C，stable switches 减2；该因果关系是已保存预测的直接比较。 | 高 | 是，解释计数下降为何仍有害，限定于这个片段。 | 保留 | 保留原文。 |
| 第5段：“the identity gains observed in development did not recur here” | 结论强度 | 新材料上3次第三类均与参考不同，full/veto 的核心指标相同；该句不否认此前已观察到的局部收益，也未推断所有未来材料均无收益。 | 高 | 是，符合固定确认结果的证据范围。 | 保留 | 保留原文。 |
| 第6段初稿：“Both channels … retained their correct durations and had zero stable switches.” | 内容完整性 | 这句本身正确，但单独出现可能被读成没有任何预测转换；两个 CSV 各有一次起始 N→C，协议要求报告转换。 | 中 | 是，stable 定义明确时可用；本处补一句更清楚。 | 改写（已补） | Each retained one initial N→C transition outside the stable interior. |
| 第7段：“These descriptive results concern new recordings for the method choices…” | 泛化边界 | IDMT 使用已知曲目和乐器型号；Klangio 母语料参与已发布网络训练或验证。以录音对当前方法选择是否新鲜描述，避免把它们写成独立的未见曲目或网络测试集。 | 高 | 是，材料性质直接影响结论范围；与固定协议一致。 | 保留 | 保留原文。 |
| 最后成本段：“fresh audio-to-interval calls totalled 68.47 s for the joint model and 121.60 s for `full_state_relabel`” | 成本范围与证据边界 | 完整 timing summary 对210文件的逐调用总和分别为68.470283689/121.600712912 s，另列启动、预热、检查和结果写入，避免混入共享实验或获取成本。 | 高 | 是，直接报告完整声学计算的可比较成本，并明确离线条件。 | 保留 | 保留原文。 |

## 三、综合建议

已补充 4011 的起始转换。保留逐参考身份标准、4027 的有害删除和第三类全错结果，这些信息改变主要结论，不能挪出正文。准确率和变化计数集中在第一张表；所有第三类赋值集中在第二张表，完整六方法和逐文件分组留在链接中，避免重复数字。

已补成功的420次完整管线计时和独立审计链接，逐方法总和来自完整声学重新计算。共享实验、获取历史、失败调用和审计成本保存在链接的完整记录中，不叠加到单次方法计时。最后补充了独立审计目录之外的 failed invocation 直接链接：其0.78秒、零模型调用记录单独保留。全部三次 Klangio 修改合为一图，图注只解释虚线，不重复正文数字。本次未发现需要外部文献核验的新科学主张。

正文初稿570词，最终稿640词（按空白分词，含表和图注）；计划和证据分配另存 [writing plan](third_state_confirmation_writing_plan.md)，未把审计日志塞入文稿。发现的写作特征不能证明文本由 AI 生成。
