# Whole-action R2 addendum language audit

## 一、整体观察

沿用 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 轴和 academic-language-audit，审阅 [R2 附录](whole_action_targets_r2_protocol.md)。读取 R1 complete_failure.json，结合根代理和实现方核定的字段差异、计时及零输出状态；没有评分或更改旧冻结协议。附录只解释 schema 兼容修复，不形成新假设或效果结果。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“before any action output” | 失败范围 | R1 complete 的 Baseline metric schema 检查失败，records 为空，没有 targets/evaluation completion。不能写成动作目标的科学负结果。 | 高 | 是，明确失败发生在结果前。 | 保留 | 保留原文。 |
| 第二段：“every computed central-metric key” | 验收未放宽 | 原 baseline 比中央 scorer 多19 metadata字段；R2只改集合相等为 actual keys⊆stored keys，并逐项核 actual。配对/稳定时刻 exact、连续数值 rtol0/atol1e−9 均不变。 | 高 | 是，精确说明修复没有跳过中央指标。 | 保留 | 保留原文。 |
| 末段：“separately frozen source … preserve R1” | 来源与成本 | 新目录及新source冻结绑定原输入、R1 freeze/failure/logs；原 prepare1.75及failed complete0.81秒保留，不与未来阶段产物拼接。 | 高 | 是，保留执行链而不扩成实验流水账。 | 保留 | 保留原文。 |

## 三、综合建议

本次论证计划是先说明失败发生点，再界定唯一代码修复与不变的科学条件，最后给出独立目录和来源绑定。正文保持约百词；没有新参数、阈值、目标或候选。原协议、动作定义及未来完整审计要求不变。

发现的写作特征不能证明文本由 AI 生成。
