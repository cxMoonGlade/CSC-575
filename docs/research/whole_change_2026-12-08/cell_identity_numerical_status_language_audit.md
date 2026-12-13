# Cell-identity numerical status language audit

## 一、整体观察

按指定 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由审阅 [cell_identity_numerical_status_note.md](cell_identity_numerical_status_note.md)，再应用 academic-language-audit。本审查记录对应 2026-12-08 R3 执行前的历史状态；后来完整结果另文报告。实际读取R2 fit_failure.json的current、completed/partial计数和numerical_report中状态、梯度、迭代及停止参数；R1和观察阶段事实来自此前已读取并审计的记录。没有打开部分候选预测文件、读取其标签内容或计算held-out指标。

独立R2失败审计现已通过，状态说明据已核事实定稿。另读取该审计run.json，确认7821哈希、完整gradient逐值差0、8accepted reports/32partial outputs只作完整性与数值检查，未读取预测内容或计算指标；ABNORMAL底层原因仍未确定。主线分为已验证的数据管线、尚未完成的固定拟合和仍未评估的科学问题，避免把数值日志扩展成方法正负结果。没有新增领域overview或外部文献。后续根代理明确提出R3并完成单次固定合成验证，因此本稿将其更新为ready for freeze，不声称真实执行。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“The fixed cell-identity study remains unevaluated.” | 科学状态 | 原观察/目标独立核验通过，但870拟合未完成；没有held-out metrics，不能称互补成立或失败。 | 高 | 是，结果状态先于数值细节。 | 保留 | 保留原文。 |
| R1段：“despite optimizer success” | 两种验收条件 | R1以relative reduction结束，但NumPy gradient∞4.086367e−6超过1e−6。原criterion未放宽；R2独立改ftol而非更换监督、目标或候选。 | 高 | 是，保留数值修正动机，不伪装效果驱动调参。 | 保留 | 保留原文。 |
| R2段：“below the acceptance limit, but … success false” | 停止状态与梯度 | R2 gradient∞5.890882e−8通过残差门槛，status2 ABNORMAL仍不满足optimizer success。单个通过条件不能替代联合验收，也不能据ABNORMAL断言模型表现差。 | 高 | 是，准确区别两次失败类型。 | 保留 | 保留原文。 |
| 部分输出段：“Eight fits … 32 partial per-record candidate predictions” | 完整性与未评分 | completed_fits为8、partial_predictions为32，heldout_metrics_evaluated=false。只读元数据计数，不打开预测内容；不得从部分输出构造成绩或挑头。 | 高 | 是，保留真实产物，同时限定可解释范围。 | 保留 | 保留原文。 |
| 末段：“2.07, 17.54 and 7.33 seconds” | 成本与核验 | R2 prepare/failed fit-predict/独立audit各外部wall分列；R1failed fit-predict10.40秒保留，原提取与其他审计另计。审计通过确认失败标准，不识别ABNORMAL的底层原因，更不等于方法通过。 | 高 | 是，不漏失败准备成本，也不把阶段成本当研究总成本。 | 改写（已用） | 保留已核时间和审计链接。 |
| 末段：“R3 is ready for freeze after one fixed synthetic validation” | 允许操作与研究范围 | 最小R3只把内部gtol对齐既有1e−6验收；两个前置检查已通过，仍没有真实R3fit或方法指标。不是对R2partial的追认，也不是审批阻断。 | 高 | 是，随核验结果更新状态，而不补造科学结果。 | 改写（已用） | 保留当前前瞻状态。 |

## 三、综合建议

全文保持200–300词，只留下理解状态所需的两种失败、完整拟合要求、部分输出范围和成本。避免使用“已收敛”“候选失败”或“方法有效”等超过证据的措辞；在所记录的历史阶段，仅能说未满足预先固定的全部数值验收条件。

独立失败审计通过后定稿，历史正文269词；R3完整结果出现后，在开头增加2026-12-08执行前状态限定及后来结果链接，现290词。旧失败事实和当时未评分状态均保留；当前状态以新结果为准。原冻结协议、源码、测试和已有结果均不修改。发现的写作特征不能证明文本由 AI 生成。
