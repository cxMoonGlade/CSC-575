# Interval evaluation for the strumming comparison

Checked 4 December 2026. Implementation: [`strum_metrics.py`](../../../chordrec/strum_metrics.py). Tests: [`test_strum_metrics.py`](../../../tests/test_strum_metrics.py).

## Definitions

`evaluate_intervals(reference, prediction, duration, tolerance=0.1, stable_margin=0.1, repeated_strum_times=None)` accepts `(start, end, label)` intervals. Event predictions retain their actual event boundaries; callers must not convert them to midpoint cells. Labels are reduced with the existing `mir_eval` major/minor mapping. Reference `N`, unsupported labels and gaps are excluded. Missing, unsupported or `N` predictions on a supported reference chord count as errors.

Accuracy and root/quality errors use exact interval overlaps. Repeated contiguous reference labels are merged before evaluation. The denominator is supported reference duration, independent of each model's output.

Labelled changes require the correct ordered before/after chord labels within the matching tolerance. Matches are one-to-one, maximizing the count before minimizing total absolute time error. Matching is separate for each contiguous reference span and label pair; it cannot cross an annotation gap. The `boundary_*` diagnostic ignores chord labels. Timing errors are prediction time minus reference time. Zero event denominators give zero precision/recall with explicit counts; no matched changes gives no timing-error estimate.

`stable_switches` counts prediction changes inside the retained constant-label reference intervals, including changes to/from `N`. Each reference interval loses `stable_margin` at both ends. The rate divides by the remaining time in minutes. Changes near true boundaries and gap edges do not enter this count. It differs from `change_unmatched_predictions`, which also includes wrong labels and timing near true changes. A constant wrong prediction can have zero switches and zero accuracy; both measures are therefore retained.

Optional repeated-strum times partition scored time into three regions using 100-ms half-widths: true-change neighbourhoods, repeated-strum neighbourhoods excluding the first region, and remaining time. Overlapping windows are merged. The three durations and error totals add back to the full scored totals.

`pair_complementarity(reference, prediction_a, prediction_b, duration)` reports the four duration totals for both correct, only A correct, only B correct and both wrong. `reference_selected_accuracy` chooses the correct supplied label whenever either method is correct. It diagnoses potential label complementarity; it is not a deployable selection rule or a bound on boundary performance. Missing predictions remain in the common denominator.

## Verification

The 18 targeted tests passed. They cover exact error partitioning, enharmonic normalization, repeated labels, wrong ordered transitions, one-to-one matching, conflicting temporal orders between different label pairs, annotation gaps, reference and predicted `N`, stable-time denominators, constant wrong predictions, empty inputs, unequal event durations, complementary errors and overlapping error regions. Settings and interval overlap checks reject invalid input. JSON output contains no NaN in the tested cases.

## Writing review

### 一、整体观察

完整检查了新增代码的模块说明、函数说明、异常信息和本记录。沿用 nature-writing 的方法说明规则与 academic-language-audit，采用简短英文技术表述。重点是指标之间的区别、实际分母和诊断结果的用途，没有加入新颖性或实验收益声明。

### 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| `evaluate_intervals`：“Stable time trims stable_margin from both ends…” | 指标定义 | 明确分母不是整段音频时长，且同标签合并发生在裁切前。 | 低 | 是，必要的方法定义。 | 保留 | 保留原文。 |
| `pair_complementarity`：“It diagnoses potential label complementarity…” | 证据边界 | 真值选择不能用于实际推理，也不直接代表连续分段质量。 | 低 | 是，避免误读诊断指标。 | 保留 | 保留原文。 |
| Definitions，第3段：“Timing errors are prediction time minus reference time.” | 术语一致性 | 明确偏差符号，使提前与滞后能被区分。 | 低 | 是，复现所需的约定。 | 保留 | 保留原文。 |

### 三、综合建议

当前说明与测试一致。后续结果应同时保留假切换、真实变化召回、匹配边界误差和完整标签准确率；不要把现有无标签边界 F1 混入 `change_*` 字段。本文说明本地实现，不是领域综述，无需补入不相关的综述引用。写作特征不能证明文本由 AI 生成。
