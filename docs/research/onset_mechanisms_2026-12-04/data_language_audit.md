# Data note language review

## 一、整体观察

按 nature-writing（manuscript / methods / method / en / generic）与 academic-language-audit 审读新 `onset_data.py` 的说明、测试名称和 `data_notes.md` 全文。材料范围限于本次数据选择、文件核验与有界来源检查，没有审读新的模型结果。术语固定为 confirmation recordings、recording group、annotated change rate、strum rate；不把文件名前缀当演奏者身份，不把变化率当tempo。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| Scope：“without establishing independent performance of the learned weights” | 数据接触范围 | 新增处理未查看这些预测，但公开权重已使用该语料。 | 高 | 是；限定直接关系到确认含义。 | 保留 | 保留原文，紧邻确认定义。 |
| 首段：“previously unused Klangio performances” | 范围可能歧义 | unused指本项目此前预测与选择，不代表模型从未见过。 | 中 | 可以，但须给出排除来源和权重接触说明。 | 保留 | 第三段明确此前manifest/result folders，Scope说明模型接触。 |
| 第二段：“about 2.12% of scored time” | 类别覆盖 | 只剩一条minor录音，主指标主要反映major条件。 | 高 | 是；明确构成比比笼统说覆盖minor更准确。 | 保留 | 保留比例及对应30.05秒。 |
| Selection：“These rates summarize annotations and are not estimates of physical tempo.” | 测量定义 | 相同tempo可以有不同扫弦密度或换和弦频率。 | 中 | 是；术语区分对解释分层必要。 | 保留 | 保留原文。 |
| 来源检查：“did not identify another immediately usable, untouched set” | 检索范围 | 只进行了有界源检查，不能推断所有数据集都不合适。 | 中 | 是；后文给出具体来源和未读材料。 | 保留 | 不写“没有独立数据集”。 |

## 三、综合建议

方法说明按“新样本构成—可复现选择—确认范围”推进。文件校验与真实标注正确性分开说明。纸面训练来源只引用已读数据章节；不把公开权重接触历史写成已知的逐文件训练证明。新文没有领域综述型论断，无须用无关综述凑数。后续推理应另存结果和冻结信息，不能改写这份实施前数据记录。

8项测试通过，24个WAV均通过官方blob校验，旧17项冻结哈希未变。上述写作特征不能证明文本由AI生成。
