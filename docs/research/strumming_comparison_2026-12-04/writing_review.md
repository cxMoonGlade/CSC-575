# Writing review — 4 December 2026

## 一、整体观察

完整审读新实验计划的研究问题、比较矩阵、数据与评价、组合实验、结果解释和两条来源。使用 nature-writing（研究型实验计划；中文意图转英文；普通课程报告体裁）与 academic-language-audit。全文由“是否互补”推进到“能否利用互补”，未预设优势或实验结果。独立审读发现两处需要补清的定义，已在进入项目目录前修改。没有修改已有 README 或报告。

## 二、逐条定位

以下位置按草稿章节与表格行定位；原句来自修改前草稿。

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| Data and scoring，指标1：“Predicted label changes per minute inside stable reference chords…” | 定义不充分 | 每分钟的分母不明确；stable 可能被理解为声学稳定。 | 中 | 是，简短指标描述常这样写，但此处需要可复现分母。 | 改写 | 使用剔除100-ms边界邻域后、参考标签恒定的有效时长作分母。 |
| Initial comparison，第二行：“The same features with automatic onset segmentation, segment averaging and repeated-label merging” | 方法步骤缺失 | 段平均之后如何选标签尚未说明。 | 中 | 是，表格可以简写，但应交代与基线共享的评分。 | 改写 | 明确共享三和弦模板、逐段 argmax，再合并同标签。 |
| From comparison to combination：“Reference-guided selection … is only a diagnostic” | 证据边界 | 真值择优反映潜在标签互补，不能当实际方法输出。 | 低 | 是，必要的比较条件。 | 保留 | 保留原意。 |
| Interpreting the result：“A negative result concerns the tested methods, combination and recordings…” | 结论范围 | 一种组合无收益不排除其他组合。 | 低 | 是，对负结果的准确表述。 | 保留 | 保留原文。 |

## 三、综合建议

本次修订补齐了评分分母、共同参考区域和逐段标签规则。主要比较针对有支持的大小和弦区间，休止不计入该阶段成绩，预测 N 在参考和弦上算错。计划仍需在先导实验后确定组合组件、确认数据来源及可接受的指标取舍；这些是实验选择，未写成已完成事项。该文没有展开领域综述，所引原始论文与代码用于说明特定比较对象，无须以不相关综述凑数。

本地复用检查确认：isolated_compare.predict 可返回特征和 raw/decoded 区间；evaluate 的现有边界指标不检查前后标签；controlled_metrics.transition_statistics 有有序标签匹配，但其 false_switches 不是本计划的恒定参考区间切换率。新评估须保留这一区别。新扫弦数据、模型适配及 PyTorch 依赖尚未就绪，未运行新比较。

### 术语与来源

| 固定用语 | 本文含义 |
| --- | --- |
| complementarity | 同一批材料上，方法在标签或边界判断中的可测差异与潜在互补 |
| false changes | 恒定参考和弦有效区间内的预测标签变化 |
| boundary error | 离线预测时间戳与参考时间戳的偏差 |
| confirmation | 开发后冻结方法进行检查；预训练模型接触数据的历史另行说明 |

重新核实了官方 train_phone.py 的固定提交：test 被作为 validation，按 strums/avg/f1 保存 checkpoint。论文适用范围沿用已有六字段审读，并核查原文页面；没有把公开权重等同于论文最佳模型。尚未运行这些外部实现。

上述写作检查不能证明文本由 AI 生成。

