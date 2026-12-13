# Anchor review language audit

## 一、整体观察

审阅 [overlap_anchor_review.md](overlap_anchor_review.md) 全文，568词（空白分词），版本 SHA256 `fd9d8a01fc225492f3ab0857af7d79173483b0ce9c3396ea69dfed164d9e008f`。按 nature-writing 的 manuscript / hypothesis / discussion / zh-to-en / generic 路由起草，再单独按 academic-language-audit 检查。论证顺序为：锚点前提 → 全体候选及旧动作范围 → 预测端观测与冗余解释 → 两条独立评价轴 → 支持及停止条件 → 实现前缺项。没有把研究评审写成已冻结协议或已完成实验。

实际阅读了旧 third-state protocol、`whole_decode.py` 与 `whole_relabel.py` 的原run及动作定义、anchor temporal结果笔记、n16结果笔记，以及已独立核验的n16八张第三类总表。本文没有领域overview或外部论文评价，因而没有需新增三篇综述支持的综述性论断；项目内实证主张以三个本地来源链接承接，均已核对目标存在及内容支持。未执行新的数据分析、网络推理或方法试验。

| 固定术语 | 含义及使用决定 |
| --- | --- |
| E / P；a / b | 原事件的神经／投影24类分数及各自top class；小写a/b区别于run的A–B–A。 |
| anchor；whole-run action | 原A–B–A的两侧A run；对整个middle执行的既有动作，不因备用视图重新分段。 |
| all / core | 沿用n16几何范围；无备用视图不等于一致，core不等于参考正确。 |

## 二、逐条定位

位置使用当前文件行号；引文均取自实际稿件。未发现集中套话或重复结构，以下保留项涉及会改变研究含义的边界。

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| L3：“Specification remains open” | 执行状态 | 这是选定的证据问题；schema、绑定和报告定义仍待核验。 | 高 | 是，避免误读为已批准运行。 | 保留 | 保留原文。 |
| L5：“some support”及“establishes neither anchor error” | 证据强度 | n16的t_z是参考重叠时长，不能写成整个cell正确；上下文分歧也出现在原标签正确时。 | 高 | 是，对应实际部分覆盖及负例。 | 保留 | 保留原文。 |
| L7：“eligible and ineligible triples”及“complete chain” | 范围与选择偏差 | 全部自然ABA、unique run、37旧动作链均保留；constructed/no-alt不默删、不伪作一致。 | 高 | 是，防止只分析已选坏动作。 | 保留 | 保留原文。 |
| L9：“strong secondary candidate”及“margins zero” | 冗余反解释 | 第三类在原full24中可能已有较高分；a=b时旧候选对比为零，不能称已控制原confidence。需要原runner-up margin及alt rank/score。 | 高 | 是，限定新增观测与独立信息的区别。 | 保留 | 保留原文。 |
| L11：“Neither evaluation axis substitutes for the other” | 逻辑连续性 | 正确anchor仍可夹真实B；混合anchor也可邻接可获益middle。三次duration增益仍丢timing身份，不能用单一准确率定义安全。 | 高 | 是，明确两条评价链的必要性。 | 保留 | 保留原文。 |
| L13：“Useful actions need comparable alternate coverage” | 缺失与推广 | 若收益仅因没有备用视图而留下，不能归因于有效不确定性信息；不把任意、majority或比例择优作为结果。 | 高 | 是，针对具体可用性混杂。 | 保留 | 保留原文。 |
| L15：“verify the cached run/action schema” | 复现范围 | 文稿没有冒称schema、全输入hash和固定rank/tie定义已核完，也没有把缓存分析说成零成本。 | 高 | 是，说明实施前仍缺什么。 | 保留 | 保留原文。 |

## 三、综合建议

稿件保留一个问题及两条独立评价轴，且将full24冗余、观察机会和来源集中作为必要比较。没有需要再扩写的主张。实施前仍须核对原run/action字段、唯一身份与分支的连接、全部输入绑定，并固定tie、报告及可用性定义；当前审查不替代这些工作。只需在这些具体项确定后修订规格，不从已知错误或指标涨幅反推规则。

发现的写作特征不能证明文本由 AI 生成。
