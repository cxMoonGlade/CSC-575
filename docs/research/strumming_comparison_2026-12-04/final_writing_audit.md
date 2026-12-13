# Final writing review — 4 December 2026

## 一、整体观察

审读范围：新研究记录 `results/strumming_comparison/README.md` 全文、`REPRODUCE.md`、根目录 README 新增的扫弦研究小节、原计划的状态说明，以及 `strum_analysis.py` 的说明文字。其余适配器、数据、计时和展示代码的审读由各自记录补充；没有重新审查或改写旧报告。

执行 nature-writing：manuscript / research / method、experiments、discussion / en / generic。结果主线为：组合改善逐帧基线 → 简单分段加连续性已提供大部分准确率收益 → 学习起音主要改善定位 → 完整联合模型仍保留标签与成本优势。academic-language-audit 检查集中在组件归因、评价集合、确认范围与计时边界。数值依据原始 CSV、共同事件分析及独立复核，不以语言调整改变实验结果。

## 二、逐条定位

原句按首版研究记录章节定位；修订后的文本以当前文件为准。

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 开头：“most of the gain is also available with simple onset detection” | 组件归因不清 | 单独起音只提高约0.50个百分点；加连续性提高约1.15，接近组合的1.39。 | 高 | 可以作为简写，但此处会把解码收益归给检测器。 | 改写 | “simple onset detection and continuity” |
| Confirmation results：“Shared performers and progressions limit wider population inference.” | 证据范围 | 未核实录音组与演奏者身份映射，不能直接断言组间共享身份。 | 中 | 合理的依赖性提醒，但应说明实际已知内容。 | 改写 | “Only eight performances are resampled, and performer independence has not been established.” |
| Cost：“Uncached audio-to-interval timing” | 计时条件 | 重算了特征和起音，但模型、字典、文件系统与数值内核可保持预热。 | 中 | “uncached”有时仅指特征，独立读者可能理解为冷启动。 | 改写 | “Full audio-to-interval timing … recomputing features and onsets for every call.” 并链接详细计时条件。 |
| Confirmation results：“MAE includes each method's correctly matched changes, whose membership differs.” | 指标可比性 | 完整模型与组合的总体MAE相近，但共同223个变化的时间戳完全相同。 | 高 | 是；这是避免错误排名所需的定义。 | 保留 | 保留原文与共同事件比较。 |
| Study design：“not an independent test of the pretrained weights” | 确认范围 | 公开训练脚本将名义test组用于validation；本次仅冻结新增处理方法。 | 高 | 是；限定直接影响主结果解释。 | 保留 | 保留在数据与冻结说明附近，不在每段重复。 |
| What the comparison explains：“many apparent extra changes were boundary errors rather than repeated-strum label flicker” | 机制表述 | 开发集中77/119次位于正确变化前100–250 ms，支持时序解释；没有验证物理声学成因。 | 中 | 是；结论限定为观测到的标签与时间关系。 | 保留 | 保留具体计数和诊断链接；不扩大为吉他错误的一般原因。 |
| REPRODUCE：浏览器播放与手工标注审核状态 | 实施边界 | 图已视觉检查，音频字节和区间已验证，未进行实际浏览器播放或听审。 | 中 | 是；复现文档应说明已执行的检查。 | 保留 | 区分文件检查、视觉检查和未执行的听审。 |

## 三、综合建议

上述三项改写已落实。研究记录保留完整联合模型更好的结果、组合的额外成本和失败案例；没有把神经起音写成全面优于简单起音，也没有将离线时间戳误差等同于实时延迟。后续应先验证独立录音与连续标注，再开展新的候选选择。

本记录只讨论当前实验和一个明确引用的原始模型，没有新增需要领域综述支持的概括性论断。模型的输入、操作、输出、误差、成本与限制沿用 `recent_chord_literature_2026-11-15/guitar_and_systems.md` 的来源审读，当前权重与论文最佳配置的差异见 `external_notes.md`。不以无关综述凑足数量，也不声称重新通读了全部文献。

### 论证与压缩记录

| 结果 | 功能 | 放置 |
| --- | --- | --- |
| 组合相对逐帧基线的准确率与共同边界改善 | 主结果 | 主表与一段配对分析 |
| 简单/学习起音 × raw/decoded | 必要消融与归因边界 | 小表与相邻解释 |
| 完整模型更好，组合成本较高 | 改变主结论范围 | 开头、失败分析、成本段分别承担定向、证明与解释作用 |
| 8个演奏的逐项数值、全部匹配与互补性 | 可追溯证据 | JSON/CSV，不全部复述在正文 |
| 源码哈希、环境、下载、复现命令 | 来源与复现 | 独立复现说明和来源文件 |

首次研究记录为1088词，修订后1107词；主要替换不准确短语，没有添加新的实验分支。技术流程与检查细节放入复现文档，旧计划保留为实施前快照。根README只增加本次研究入口，不改旧研究的数据与结论。没有通过虚构细节、故意不规则句式或夸大贡献来改变文风。

交付核查：336项测试通过；完整独立目录复跑的611个预测、网格、汇总和分析文件数值一致，最大差为0；重算了32份特征。复跑所用录音未新增，因此不增加独立实验样本量。17项冻结文件哈希保持一致，原结果未被覆盖。

这些写作特征不能证明文本由 AI 生成。
