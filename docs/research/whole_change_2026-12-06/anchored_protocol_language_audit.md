# Anchored protocol 语言审查

## 一、整体观察

2026-12-06。逐行审阅 `anchored_excursion_protocol.md` 第 1–46 行；版本 SHA256：`602febe7f0cbdff9a398b8356af38905cb28db0c908ffca6e9275dcd8dc904e7`。采用用户指定的 nature-writing 与 academic-language-audit 技能，范围为英文算法方法与实验协议，按通用课程项目尺度审阅。正文、runner 和测试均未修改。初稿在正文读取与哈希计算之间遇到版本更新；此版已从同一次字节读取重新核对全文、哈希、引文及行号。

论证从已知失败条件推进到固定规则、删除性质和待验证的识别效果，未把结构保证写成准确率保证。三组开发比较及未用确认材料的地位已分清：Klangio 使用池级联合判据和逐文件参考身份保留；控制构造逐片段保留；IDMT 使用池级正确时长和逐文件参考身份保留。第 36 行区分“无有效性信息”和“门槛失败”。保留负结果、样本依赖和参考不确定性的文字各有具体作用，不宜为缩短而删除。未见集中的套话或夸大。沿用术语 A–B–A excursion、run、anchor、correct duration、matched reference-change identity；下面的身份和三元组说明留在实现记录，不要求修改已冻协议。

本次未重新计算第 9 行的十个样例或重新审读链接中的原始频谱；该段的数据正确性不由此次语言检查重新认证。全文没有需综述支持的领域 overview 论述；项目观察、局部证明和数据说明不机械套用三篇综述数量要求。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 第 32 行：“every formerly matched reference-change identity must remain matched in its original file” | 实现定义说明 | runner 以参考时间及有序前后标签识别同一变化，允许对应预测重新匹配；“identity”指参考变化而非固定预测配对。 | 低 | 是，与既有匹配定义一致。 | 保留 | 保留原文；实现说明：identity = (reference_time, before, after)。 |
| 第 34 行：“Every constructed clip must preserve correct duration”；“IDMT must preserve pooled correct duration”；“Use the same duration tolerance throughout.” | 门槛一致性核对 | 冻结正文已区分控制构造逐片段检查与 IDMT 池级检查，并明确统一沿用 10⁻⁹ 秒容差。初稿对容差承接的疑问已解决。 | 低 | 是，平行句式在此承担精确区分两个检查单位的作用。 | 保留 | 保留原文。 |
| 第 38 行：“Trace all deleted transition triples” | 实现定义说明 | triple 在此是每条被删边的时间及有序标签；每次选中编辑删除两条边。 | 低 | 是，tuple 语境下可理解，保存的结果字段能消除歧义。 | 保留 | 保留原文；实现说明：transition triple = (time, before, after)。 |
| 第 24–26 行：非相邻中心推导及“duration accuracy can move in either direction” | 必要保留 | 条件、推导和输出性质连续，明确区分删边保证与参考识别效果；未以样例代替保证。 | 低 | 是，这是方法性质的必要限定。 | 保留 | 保留原文。 |

## 三、综合建议

无需修改冻结协议。身份和三元组的精确定义已在本审查作为实现说明记录；统一容差在正文中已明确。十个已暴露样例与频谱观察继续以链接中的原始诊断为依据。IDMT 的新结果尚未读取，不能在此预写方法优劣或失败解释。

本次发现的写作特征不能证明文本由 AI 生成。
