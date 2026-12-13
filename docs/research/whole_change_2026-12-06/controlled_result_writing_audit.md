# 受控实验记录写作审查

## 一、总体判断

范围：`controlled_result_note.md` 全文，约 520 个英文词；只审本次固定对照结果，不代替项目全文审查。沿用 nature-writing 的 manuscript / algorithmic / experiments / en / generic 与 academic-language-audit。术语沿用 joint model、projection Viterbi、relative-evidence decoder、stable-interior switches 和既有 ABA 定义；N 表示无和弦标签。中心论点是“未产生目标假 excursion，因此不能据此验证删除能力”，而不是微小平均分变化。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段 “no neural label changes in the 352 constant-chord clips” | 证据边界 | 显式说明目标错误没有出现；不能将零错误当成某删除方法已成功。 | 高 | 是，本实验结论取决于这一分母。 | 保留 | 保留原文 |
| 表后 “588 initial N-to-chord entries and 15 chord-to-chord changes” | 指标含义 | 原始 unmatched 总数不是 stable-interior switches；独立事件拆分解释二者数量差异，不重定义指标。 | 高 | 是，避免误称 603 次稳定和弦假切换。 | 保留 | 保留原文 |
| 局部反例段 “a positive contrast in one case and a small negative contrast in the other” | 推断强度 | 两例都含 padding，但只比较其中材料部分的均值时一例变正，另一例仍为负；此分解没有改动预测或评价。 | 高 | 是，不把共同出现写成统一原因。 | 保留 | 保留原文 |
| 整段证据段 “zero true excursions in the padding-free stratum” | 分母与推广 | 正证据 312/312 均带尾部 padding，不能改写为无 padding 的保持率。 | 高 | 是，限定观测支持范围。 | 保留 | 保留原文 |
| 成本段 “exclude command startup” | 成本范围 | 各计时段之外还有启动、冻结检查与最终清单写入；没有虚称命令总耗时。 | 高 | 是，保留实际记录边界。 | 保留 | 保留原文 |

## 三、综合建议

核心结果、改变结论的零分母、两类局部反例与计时边界留在记录正文。完整 8 因子分层、44 来源对、逐事件匹配和哈希审计放在链接的机器记录中。文内没有需要综述支持的领域 overview 主张；本项目方法和实验事实直接指向协议与结果，不以无关综述凑数。此次新写，没有旧正文删改；各主张只在其证据段完整说明一次。发现的写作特征不能证明文本由 AI 生成。
