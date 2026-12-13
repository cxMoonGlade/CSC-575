# Presentation language review

## 一、整体观察

依据 nature-writing 的实验写作与简洁英文规则，以及 academic-language-audit，审读新 `onset_presentation.py` 的 docstrings、图标题、图注、HTML文字和 `presentation_notes.md`。本次展示读取两组已完成结果，不重新选择方法参数。固定术语包括 boundary correction、onset snapping、midpoint evidence、mean evidence、normalized mean evidence。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| Boundary图：“MAE on common changes” | 评价集合 | 方法各自成功匹配集合可能不同；此处采用四者交集并标明n。 | 高 | 是；给出可比较集合是必要定义。 | 保留 | 图注明确“matched by all four methods”。 |
| Aggregation图：“Shared λ compares fixed penalties, not equal smoothing strength.” | 归因范围 | normalized mean改变分数幅度，λ相同不保证实际平滑作用相同。 | 高 | 是；防止把尺度差异误当特征识别能力。 | 保留 | 保留简短条件，不在各子图重复。 |
| 案例标题：“Smallest gain” | 选择含义 | 最小差值可为负，也可能全部为正；不预先把它命名为失败。 | 中 | 是；与数值相符且对负结果开放。 | 保留 | 显示带符号百分点差，保持选择规则。 |
| HTML：“Onset snapping moves each eligible boundary to a nearby detected onset.” | 概念定义 | 单独使用snap会掩盖其只修改边界的作用。 | 中 | 是；定义之后可简写方法名。 | 保留 | 保留这一首次定义。 |
| 展示说明：“without selecting by local correctness” | 例子选择 | 先按全录音差值选样本，再按两预测的分歧选片段。 | 中 | 是；说明展示窗口不能当独立性能证据。 | 保留 | 主图和播放器均沿用同一规则。 |

## 三、综合建议

标题和图注不预设新方法有效，确认集保留了 +2.08 / −0.84 pp 的边界修正案例，以及 +0.46 / −1.81 pp 的均值相对中点案例；这些差值均按全录音计算。代码仅消费已有指标与预测，因此归因结论应来自实验分析，不能从展示选择推出。图与播放器沿用既有数据署名，不修改音频或标注。六张图已检查文字和图例，嵌入音频与原文件逐字节核对；没有新增领域 overview 论断，亦未宣称已听审或完成浏览器测试。

写作特征不能证明文本由AI生成。

## 四、图像复核记录

完整大图的工具预览曾让左侧坐标和子图编号看起来被裁掉。随后按原图像素裁片、110 dpi 完整预览及 36 个文字／坐标边框复核，确认原 PNG 的这些内容均在画布内。说明区分了预览显示问题与文件内容，没有虚称修复了原图裁切；源码、原 PNG/PDF 和绘图数值保持不变。复核时间与边框记录见 `presentation/review/segment_evidence_layout_check.json`。
