# Root-error diagnostic writing review

## 一、整体观察

全文审读了 `results/onset_mechanisms/root_diagnostic/README.md`、新模块的说明文字和图上标签。使用 nature-writing：manuscript / research / experiments、discussion / en / generic；并执行 academic-language-audit。核心结果是“完整参考区间平均后可正确识别E，但正的累计分差仍小于额外切换代价”，而不是“整段声学特征错误”。固定三档裁剪、两个通道和所有参考E区间都保留。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| Scores and decoding：“These reference boundaries were supplied only to inspect the scores” | 可用信息范围 | 真值边界仅为诊断输入，不能把13/13参考区间正确当成实用系统成绩。 | 高 | 是；这是实验定义所需限定。 | 保留 | 保留在参考汇聚结果旁。 |
| 路径说明：“Seven alternatives added one switch … added two.” | 计分机制 | 切换代价必须根据邻居实际标签计算，不能默认每段总是两次切换。 | 高 | 是；具体数值解释正分差为什么不足。 | 保留 | 列出8与16两种代价，并提供完整路径表。 |
| Scores and decoding：“both fluctuating phone scores and the continuity objective” | 机制范围 | raw到decoded的错误转移、正均值与负帧时长可直接检查；声学成因未验证。 | 中 | 是；限定为代码内证据和目标函数。 | 保留 | 不延伸为麦克风频响、泛音或演奏技法的因果结论。 |
| 开头：“not explained by uniformly wrong template scores” | 对原解释的修订 | 各参考区间的汇聚argmax均为E；不能沿用“整段模板错排”推断。 | 中 | 是；它修正了分析前的候选解释。 | 保留 | 用13个区间的实际结果承接，不泛化到全部录音。 |
| 图初版页脚与x轴第二行文字 | 版面问题 | 视觉检查见页脚压住“Viterbi”和“raw”；不是方法或数值错误。 | 低 | 不适用；属排版问题。 | 改写 | 留出底部7%区域，页脚置于1%位置；最终图已再次视觉检查。 |

## 三、综合建议

主文按“分数并非整段错误 → 解码扩展误判 → 目标函数解释选择”组织。六类主要证据分配如下：内区间错误、参考汇聚和路径代价留正文；三档敏感性、逐区间数值与完整正确/错误转移放CSV；源码哈希、源快照及复现命令供核查。没有新增领域综述性主张，所用模板、参数和数据均来自前一轮已保存的实现和比较记录，无需补入无关综述。

初版诊断保持为快照；路径替换是在观察分数之后增加的探索性分析，其时间与范围记录在最终protocol。没有将事后分析改写成独立确认，也没有重新选择惩罚参数。术语固定为frame、simple segments、learned segments、complete joint model、reference interior；E/B分差明确不是同根大小调分差。

这些写作特征不能证明文本由AI生成。
