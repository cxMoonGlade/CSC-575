# 和弦识别已知问题：检索与证据边界

检索日期与截止日期：2026-10-22（用户所在时区 America/Los_Angeles）。用途：为 CSC475 DP4 选择值得解决的问题；当前不确定 README 题目，不预先要求 RTM、Fourier、有限域同时进入方法。

## 范围

以音频自动和弦识别（Automatic Chord Recognition / Estimation, ACR/ACE）为主，覆盖声学表示、复杂和弦与类别不平衡、时间分段与音乐上下文、跨域泛化、数据与标签歧义、评价与成本。以 2014、2019 综述作为历史导航，补充奠基方法和截至截止日可获取的后续原始研究。声源分离、多音高转录、声学时间反演仅在与目标问题存在具体关系时纳入，明确输出任务差异。

这是用于选题的结构化范围综述，不是穷尽检索或元分析。不同论文的词表、数据划分、标签归约和评价指标不统一，因此不制作跨论文的直接准确率排行榜。预印本和正式发表版本分别注明；没有在本轮找到后续解决方案不等于问题至今无人解决。

## 纳入与审读规则

- 优先会议/期刊正式原文、作者公开稿、arXiv 版本和官方数据论文。
- 用标题与摘要筛候选；实质结论必须依据方法、实验、限制及相关附录。
- 对每篇实质引用记录：输入、操作、输出任务、误差/保证、总成本、失败条件，以及阅读深度和原文位置。
- 区分作者主张、数学条件、有限实验观察和本次推断。未报告或未读到的内容写“未知”。
- 区分任务/表示造成的信息损失、算法设计、训练与实现选择、实验覆盖不足。旧方法有缺点不代表所有当前方法都有同样缺点。
- 仅摘要可读的候选留在“待审读”清单，不据此宣称有效、无效或新颖。

## 检索渠道

1. Crossref works API：`query.title=automatic chord recognition&rows=40`。
2. OpenAlex works API：`search=automatic chord recognition&per-page=40`。
3. arXiv API：`all:"chord recognition"`，按提交日期倒序，最多 40 条。
4. 网页学术检索补充 ISMIR/ICASSP 原文、作者机构页面、数据论文及前向/后向引用。

前三项原始响应和请求 URL、状态码保存于 `searches/`，三项均成功返回。这些是截断候选集合，不是数据库总命中数。不得将三项条数相加后当作独立论文数。网页搜索日志和各主题审读文件记录补充查询。未安装 parallel-cli，因此使用当前可用网页检索工具及学术索引 API，未为本任务安装新服务。

## 搜索词组

- `automatic chord recognition` / `automatic chord estimation`
- `large vocabulary`、`rare chords`、`class imbalance`、`non-triad`
- `segmentation`、`temporal models`、`event-based`、`short chords`
- `chroma`、`timbre invariant`、`harmonic interference`、`pitch-class representations`
- `annotation ambiguity`、`expert disagreement`、`evaluation`、`cross-dataset`
- `source separation`、`reverberation`、`time reversal`

各主题文件应进一步保存实际搜索串；上述词组仅描述覆盖方向。

## 交付物

- 主综述：按问题综合证据、已有进展、剩余不确定性及研究方向；避免论文摘要堆叠。
- 主题审读：逐篇六项审计，可追溯正文位置。
- 问题图谱：区分信号、表示、学习、标签和评价中的障碍。
- 方法适用性：分别判断 Fourier、RTM、有限域针对哪些机制；保留取消某一工具的可能。

当前没有运行任何和弦识别模型，没有对用户音频建立误差基线。文献中的问题存在性与用户数据上的问题占比将明确分开。
