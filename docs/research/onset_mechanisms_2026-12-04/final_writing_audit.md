# Final writing review — 4 December 2026

## 一、整体观察

实际审读范围：本轮protocol与implementation addendum、新研究README、复现说明、根README新增段落，以及onset_mechanisms.py中的说明文字。独立审读见result_language_review.md；数据、展示、根音诊断和复现脚本另有专项记录。旧报告和旧参考文献列表未重新审读。

采用nature-writing的manuscript / research / method、experiments、discussion / en / generic设置，并执行academic-language-audit。主线保持为固定标签的时间修正、固定分段的证据比较、归一化与连续性的关系。没有把各差值相加为原始收益的百分比分解。确认后诊断单独标明，没有写成预先提出并证实的机制假设。

## 二、逐条定位

下列原句按研究README首版章节或独立审读版本定位；修订均已落实。

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| What was held fixed：“keeps every label and interval” | 操作定义 | 端点会改变，只有标签序列和区间数量保持不变。 | 中 | 可理解为简写，但不够精确。 | 改写 | “preserves the label sequence and number of intervals” |
| Timing correction，新增诊断：“the nearest-onset rule selects the repetition” | 证据范围 | 核查的是预测时刻与注释事件的邻近关系，未手工听辨。 | 中 | 类别简写常见，但这里需要保留注释依据。 | 改写 | “selects an onset near the repetition instead” |
| 同段：“Detecting strums accurately therefore leaves a separate problem…” | 由结果扩大结论 | 34个案例证明存在候选，不证明整个检测器具有独立测量的声学准确性。 | 中 | 推理方向合理，但开头扩大了已验证的范围。 | 改写 | “Even when both onsets are available, the rule must distinguish a repeated strum from a chord change.” |
| Why timing alone：“For eight intervals decoded entirely as B” | 统计单位 | 具体选择规则是detected segment的midpoint落在参考E区间内。 | 中 | 正文可简述，但应让构造方法明确。 | 改写 | “For eight reference E intervals, every detected segment with a midpoint inside the interval was labelled B.” |
| REPRODUCE，analysis示例指向原study | 复现一致性 | 命令会重写分析文件，与保留原结果的说明冲突。 | 高 | 示例路径常被简写，但有实际文件影响。 | 改写 | analysis和presentation均指向完整复跑生成的repeat目录。 |
| Pooling depends on decoding：“Raw averaging improves this confirmation sample slightly…” | 保留负结果与交互 | 确认raw差为正、开发learned raw差为负；共享λ8时收益未保留。 | 低 | 是；文本准确反映条件差异。 | 保留 | 保留原文及四列对照，不用“平均无效”概括。 |
| Timing correction中的196个共同变化 | 匹配集合 | 只比较两法共同正确匹配的事件，另报37/13个独有匹配。 | 低 | 是；这是避免用不同集合MAE进行排名的必要信息。 | 保留 | 保留共同集合及独有匹配数。 |

## 三、综合建议

四项实质修改已完成，并补充100-ms标签匹配与恒定参考区间裁剪定义。研究记录保留主要权衡：固定后移的准确率/F1较高，学习起音在共同变化上定位更准；原始汇聚收益在解码后未保留。归一化只在选中的λ8上没有改变路径，未推广为所有惩罚下都无作用。根音诊断区分了得分波动、累计优势和新增切换代价，没有猜测手机频响或演奏方式的物理原因。

### 结果放置与压缩

| 内容 | 论证功能 | 放置 |
| --- | --- | --- |
| 固定标签时间修正的确认收益 | 主结果 | 主表、一个描述性重采样区间 |
| 共同变化定位与独有匹配 | 必要权衡 | 主文相邻段落，完整对照保留JSON |
| 34/37与重复扫弦的邻近关系 | 确认后的规则诊断 | 主文短段，独立脚本与JSON |
| midpoint/mean的raw与shared结果 | 核心消融 | 小表与一段解释 |
| 归一化在其他λ下的变化、采样位置敏感性 | 限定结论 | 正文一句，开发grid和完整summary保留全部值 |
| 源码、环境、图像与完整复跑检查 | 可追溯性 | 复现说明和独立核验记录 |

主研究记录初稿1014词，必要修改增加了统计单位、匹配定义与一项新的失败诊断；没有添加新方法或新参数搜索。旧研究原样保留，根README只增加新记录的简短入口。

本文没有新增领域综述性断言。特定公开模型的来源、输入输出、训练接触、成本与限制沿用已有六字段审读；数据新鲜度仅针对新增处理选择。未用无关综述凑数，也未声称重新阅读未打开的论文。

视觉复核曾怀疑大图左侧被裁切，随后原像素裁片、较小预览和36个artist边框检查证明原PNG/PDF完整。记录已澄清这一预览问题；没有修改图中数值、布局或推理实现。

写作特征不能证明文本由AI生成。
