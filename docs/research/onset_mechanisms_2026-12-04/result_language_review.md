# Boundary-study writing review

## 一、整体观察

审读对象为 `results/onset_mechanisms/README.md`、`REPRODUCE.md` 和根 README 新增的 boundary-and-evidence 段。采用 nature-writing 的论证组织与简练表达规则，以及 academic-language-audit 的证据、措辞和一致性检查。旧进度报告、最终报告及根 README 的旧研究正文不在本次审读范围内。

主线与已保存结果相符：时间修正保持标签序列；平均证据在确认集的 raw 比较中略有收益，但共享 λ=8 后未保留该收益；根音案例的正 emission gain 小于实际新增切换代价。下表只列影响解释或复现的修改，不要求扩写实验史。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| Research README，What was held fixed：“keeps every label and interval” | 对照定义 | 区间端点被移动；保持的是标签序列与区间数量，并非原区间本身。 | 中 | 是，原句意图明确，但 interval 可被理解为时间范围。 | 改写 | “Boundary correction preserves the label sequence and number of intervals in the frame-Viterbi output.” |
| Research README，Timing correction：“the nearest-onset rule selects the repetition”及“Detecting strums accurately therefore…” | 证据归属 | 34/37 个结果落在注释重复扫弦附近，且各有合格的目标附近候选。这支持选择规则的诊断；未人工听辨确认物理扫弦事件。 | 中 | 部分是；从候选可用推到规则不足合理，但不宜省略“near”或扩大为声学检测已经准确。 | 改写 | “…the nearest-onset rule selects an onset near the repetition instead. Even when both onsets are available, the rule must distinguish a repeated strum from a chord change.” |
| Research README，root diagnosis：“For eight intervals decoded entirely as B” | 诊断单位 | 保存的八例指按 midpoint 落入参考 E 区间而选中的 detected segments 全为 B；不等于逐时刻证明整个参考区间均为 B。 | 中 | 是；是压缩表述造成的范围变化。 | 改写 | “For eight E-major intervals, all detected segments selected by their midpoints were labelled B.” 后接原有 emission 与 switch-cost 比较。 |
| REPRODUCE，Individual stages：`--study results/onset_mechanisms` | 操作与文字矛盾 | `onset_analysis` 将重写该目录下的 analysis、contrast 和 verification 产物，与开头“saved comparison is read only”不符。 | 高 | 否；命令目标与说明承诺不同。 | 改写 | analysis 与 presentation 的 `--study` 都改为 `results/onset_mechanisms_repeat`；presentation 输出使用该重复目录下的新子目录。明确 full runner 使用新目录中的 external outputs。 |
| Research README，Pooling：“Raw averaging improves … (+0.54 points) … Under shared decoding … 0.04” | 对照与方向 | learned raw：76.3193%→76.8583%；λ=8：77.3475%→77.3119%。development raw 差为 −0.7319 点。没有把单一分支泛化成平均法总是有益或无益。 | 中 | 是；条件和相反方向均明确。 | 保留 | 保留，勿压缩成“averaging does not help”。 |
| Research README，Timing：“196 true changes … 39.79 to 13.96 ms”；“37 … 13” | 共同匹配集 | MAE 仅来自共同匹配的 196 个变化；两种独有匹配数分别为 37 和 13。已避免在不同检出集合上直接解释 MAE。 | 中 | 是；比较口径明确，数值可由 analysis.json 重现。 | 保留 | 保留共同匹配限定及 F1/accuracy 的另一方向。 |
| Research README 表头：“Labelled-change F1”“Within-chord changes/min” | 指标定义 | 实现用 100 ms 配对容差，并从恒定参考区间两端各去掉 0.1 s。正文若独立阅读，这两个量的口径尚不直观。 | 低 | 是；协议中已有定义，不是数值错误。 | 精简补充 | 可在表后加一句：“Changes are matched within 100 ms with both adjacent labels correct; within-chord counts exclude 0.1 s at each reference boundary.” |
| 根 README 新增 boundary 段：“a switch penalty can sustain a wrong root despite positive accumulated evidence” | 算法解释范围 | 8 个替换路径的 emission gain 均为正且小于实际切换成本；结论只涉及已保存目标函数，未归因手机物理失真。 | 中 | 是；can 与 paired diagnosis 保留案例范围。 | 保留 | 原句可以保留，无需添加泛化承诺。 |

## 三、综合建议

先修正三个对象范围及复现命令，再保留当前紧凑叙事。结果表与确认集 CSV 一致：固定平移 76.83%→77.95%，配对描述区间为 0.51–1.68 个百分点；joint model 为 87.90%。新诊断的 34 个 near-repeat 案例均有合格目标候选，37 个总案例中共有 35 个。后验诊断与冻结对照已分开，不应写成新的预注册机制检验。

复现报告确认 1,256 个数值文件最大差为 0，包含 1,120 个预测 CSV 与 40 个参考 CSV，并重新计算 40 份特征。本轮只核对已保存文件与源码，未重跑实验或测试。376 项测试通过由主任务的测试记录提供；本审读不重新声称独立执行。

未增加领域综述性论断；方法来源、成本和数据覆盖沿用已核查的实验说明。建议不再添写泛泛的局限清单，也不以文字风格判断作者身份。
