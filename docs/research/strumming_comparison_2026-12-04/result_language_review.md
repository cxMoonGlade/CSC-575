# Results README language review

## 一、整体观察

审阅对象为 `results/strumming_comparison/README.md` 全文，定位按本轮审阅时的行号。执行 `nature-writing` 与 `academic-language-audit`；对照了开发/确认集汇总、消融结果、配对分析、边界诊断、数据说明、示例区间及完整计时记录。未重新审读源论文，也未检查尚待编写的 `REPRODUCE.md`。

表格和正文数值一致：994.88 秒评分范围、292 次变化、两组准确率、共同匹配事件的误差、bootstrap 区间、25.13/3.87 秒互补结果和运行时间均有对应记录。另直接核对了联合模型与组合方案共同匹配的 223 次变化，时间戳最大差为 0。全文以研究问题、比较、消融和失败案例展开，结论未隐去组合方案不及完整模型的结果。需要改的是下列三处范围或条件不够明确的短语，无须扩写全文。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解的影响 | 优先级 | 是否可能属于正常学术表达及原因 | 建议 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 第 5 行：“most of the gain is also available with simple onset detection” | 条件遗漏 | 单独起音分段仅贡献组合相对帧基线准确率增益的约 36%；起音加连续性解码贡献约 83%。原句容易把两者混同 | 中 | 是，摘要式概括合理，但须保留决定结论的解码条件 | 改写 | “Most of the accuracy gain is also available with simple onset detection and continuity decoding.” |
| 第 33 行：“Shared performers and progressions limit wider population inference.” | 未核实的元数据 | 数据说明明确未核实演奏者身份；编号分组不能证明共享或独立的演奏者。配对分析的解释字段也有同样措辞 | 中 | 限定推广范围合理；将未知身份关系写成既知事实不合适 | 改写 | “These intervals describe the selected recordings; performer-level independence has not been established.” |
| 第 52 行：“Uncached audio-to-interval timing covers all 1,026.30 seconds…” | 成本定义 | 每次都重算特征与起音，但模型、数值内核、文件缓存和音符字典可以保持预热；uncached 容易被理解为全部冷启动 | 中 | 是，意图说明未读取保存的特征；应明确具体重算范围 | 改写 | “Full audio-to-interval timing recomputed features and detected onsets for all 1,026.30 seconds of confirmation audio.” |

## 三、综合建议

三处修改后可以作为这轮实验的结果 README 交付。保留当前长度、两张表和共同匹配事件的比较，不需要新增泛泛的综述或防御段落。若同步修正配对分析的解释文字，仅调整其未核实的演奏者措辞，不改变数值或实验选择。首次出现 MAE 时补出 “mean absolute error” 可进一步方便阅读。

这份结果说明没有概述整个领域的新论述；当前审阅不触发额外综述引文数量要求。发现的写作特征不能证明文本由 AI 生成。本次只保存审查意见，未修改 README、冻结方法或结果。
