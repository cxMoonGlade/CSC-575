# Cell-identity R2 amendment language audit

## 一、整体观察

按指定 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 路由审阅 [cell_identity_r2_protocol.md](cell_identity_r2_protocol.md)，再应用 academic-language-audit。读取原冻结协议、R1 fit_failure.json的current/numerical_report/完成状态，以及外部fit_predict计时记录；未读取或生成新候选预测、留出效果或新特征。

独立失败审计及唯一预先绑定的完整规模合成拟合现已通过。本稿更新为prospective、ready for source tests and preparation freeze，不宣称新R2真实拟合已开始或冻结已完成。另实际读取两项run.json，核对独立梯度、0候选输出、合成尺寸、迭代及退出原因。仅修改停止条件，不修改监督、模型族、正则、切分或评价目标。没有新增领域overview、外部论文评价或方法成功/失败结论。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“Prospective amendment, ready for source tests and preparation freeze” | 完成状态 | 两个前置核验已通过；仍待新source联合测试/prepare绑定，没有R2真实fit或方法效果。R1旧协议、源码和失败记录完整保留，原observations/targets只读复用。 | 高 | 是，准确更新进展，不将前置验证扩成研究成功。 | 改写（已用） | 保留当前prospective状态。 |
| 失败段：“4.086367e−6 … despite optimizer success” | 两种停止标准 | optimizer返回relative reduction成功，NumPy gradient∞仍超过固定1e−6；40次迭代/44次求值和loss138.896071来自保存报告。成功状态不能替代外部验收。 | 高 | 是，解释修复动机而不改验收门槛。 | 保留 | 保留原文。 |
| 失败段：“CPU/GPU gradients differed by at most 1.105e−15” | 数值归因 | 这是最终保存参数处的梯度核对，不证明整个优化轨迹完全相同，也不支持把问题归咎GPU或宣称后端无条件等价。 | 高 | 是，报告实际核对范围。 | 保留 | 保留原文，不添加因果扩展。 |
| 失败段：“No candidate predictions or held-out metrics” | 已生成产物与科学结果 | completed_fits与partial_predictions均为空，heldout_metrics_evaluated=false；目录内已保存原baseline复制品，不应泛称所有prediction文件都不存在。 | 高 | 是，准确限定为候选预测。 | 保留 | 保留原文。 |
| 测试句：“did not cover stopping behaviour of a complete full-size optimization” | 测试覆盖 | 原72项通过不意味着完整规模优化停机也已验证。此次明确承认覆盖缺口，不回写旧测试结果或夸大新合成检查。 | 高 | 是，直接关联数值失败和待补验证。 | 保留 | 保留原文。 |
| 新验证段：“still stopping on equal objective values, not `gtol`” | 合成证据的有限性 | 独立failure audit 6.78秒，重算梯度逐值一致，0优化/前向/候选指标；固定合成38567×780、24类、145组唯一拟合3.98秒、16迭代/17求值、CPU gradient∞2.661514e−8。其大于gtol1e−8，仍以相等目标值退出，只是通过原1e−6验收，不保证真实870拟合。 | 高 | 是，避免把ftol=0或单例成功写成gradient convergence保证。 | 保留 | 保留原文。 |
| 变更段：“changes only … ftol … restart all 870 fits from zero” | 单一变更与成本 | 其余目标/白化/正则/gtol/maxiter/CPU门槛和六头145LOGO保持原样；不warm start、不混合产物，不以旧失败点继续得到选择性结果。 | 高 | 是，保持方案和执行可比较。 | 保留 | 保留原文。 |
| 末段：“does not guarantee convergence … stop R2” | 失败条件 | ftol=0仍可遇到相同目标值、line-search或上限停止，且最终gradient门槛不变；若再失败停止另做数值诊断，不逐fit调参。 | 高 | 是，说明固定修改的实际限制而非保证收敛。 | 保留 | 保留原文。 |
| 成本句：“failed fit/predict stage took 10.40 seconds” | 成本范围 | 外部GNU time为10.40秒，包含阶段加载/统计等；报告中的单次optimizer内部fit约1.32秒不是完整阶段成本。后续R2与审计另计。 | 高 | 是，保留失败开销而不混同计算层级。 | 保留 | 保留原文。 |

## 三、综合建议

附录保持短篇，只回答哪一停止条件失败、为什么不能据此评价方法、R2唯一改变什么以及再次失败如何处置。合成成功仍不能说新ftol保证收敛，也不能说候选在识别或变化保留上失败。完整原科学目标和成本边界通过原协议继承。

附录正文292词，核验状态和6.78/3.98秒成本已更新。最终协议SHA为8fc47df2a3904f3afef5cca7c5b79efcda35f07e1322091ae041b8b671eeaf4e；此后停止编辑，供新source联测/prepare绑定。原冻结协议、数据、结果和索引均不修改。发现的写作特征不能证明文本由 AI 生成。
