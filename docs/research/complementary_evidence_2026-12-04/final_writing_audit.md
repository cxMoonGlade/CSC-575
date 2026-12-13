# Final writing audit

## 一、整体观察

审阅范围为新研究的 `README.md`、`REPRODUCE.md`、`research_notes.md` 全文，项目根 README 新增首段，以及结果索引新增行；同时查看了转移统计图和示例数据。未重新审查旧论文全文或旧报告。沿用指定 nature-writing 的 methods、method/experiments、English、generic 设置及 academic-language-audit；术语与研究记录中的词表一致。

最终叙述准确区分了可计算的局部变化证据与完整解码路径的表现。主要结论保留确认失败，没有把 F1 上升替代预先规定的联合判据。主要数字、七方法表、两段表演的效应集中、307 个共同匹配的相同时间及运行成本均与保存结果一致。独立重算的 48 行主要指标最大差异为 `1.42e-14`。确认结果中的 47 次移除、36 次新增，以及四次正确变化丢失、一次新增均已核对。

示例中的 C→F 被拒绝，以及其后 C→G、G→F 的可行性，均由保存的分数与预测直接支持；示例文件明确标为确认后选取的说明案例。图中三个已暴露分层与新确认集分开显示。三个新文档的本地链接均存在。本次文本仅论述项目自身方法与结果，没有新增需要领域综述支持的概括。

## 二、逐条定位

以下记录初稿中实际发现的问题及已核验的修订。行号对应首次审阅版本；修订未改变段落位置。全部已解决。

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 新研究 `README.md:11`：“precise strum times alone could not distinguish repetitions from chord changes” | 证据范围 | 既有实验检验最近起音移动规则，不能据此判断所有仅使用时间信息的方法。 | 中 | 可作为口头概括，但书面表述应保留所测规则。 | 改写，已完成 | “In the onset study, nearest-onset snapping sometimes selected repeated strums instead of chord changes.” |
| `research_notes.md:5`：“It uses the same recordings” | 数据范围 | 新确认集使用另外 12 个表演；相同的是语料来源。 | 中 | 可能意指相同语料，但会模糊确认集是否重用。 | 改写，已完成 | “It uses the same corpus, vocabulary, event reference policy and evaluation code as the preceding studies, with a newly reserved confirmation subset.” |
| `REPRODUCE.md:51`：“checks introduced-minus-corrected errors against the accuracy difference” | 计算描述 | 代码核对的是纠正时长减新增错误时长，等于正确标注时长的变化；原描述的减法次序相反。 | 中 | 简略叙述可能只想表达两者有关，但会使复现核对方向不清。 | 改写，已完成 | “checks that corrected minus introduced error seconds equals the change in correctly labelled duration.” |

## 三、综合建议

目前没有未解决的实质性文字问题。正文约 920 词，包含完整方法对照表，作为独立实验说明与课程项目体量相符；无需为压缩而删去负面对照、数据接触范围或总成本。来源哈希、逐变化记录和描述性区间已留在独立文件，正文保留最短的“证据—方法—确认—失败解释”论证链。

已复核最后新增的 continuation state：28 个原有表演加 12 个新确认表演共 40 个已暴露表演；后续整体变化决策仍标为待研究问题，没有宣称新方案已经建立或验证。

此前发现的计时冻结键不一致和外部推断设置核对缺项均已在冻结前修复。最终检查中，72 个新冻结源文件及快照、此前 41 个冻结源文件记录和 193 个确认输出／参考文件哈希均匹配。完整测试套件的 436 项通过记录沿用主运行结果；本审阅单独执行并核验过 53 项解码与积分测试。最终文本未声称已作新人工听辨，也未把未重新审读的外部论文写成新核验来源。

发现的写作特征不能证明文本由 AI 生成。
