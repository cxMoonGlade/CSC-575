# Cross-readout result language audit

## 一、整体观察

沿 nature-writing 的 manuscript / algorithmic / experiments / en / generic 轴起草 [结果正文](cross_readout_result_note.md)，再按 academic-language-audit 审查。实际读取已完成 summaries.json 的四项 primary_contrasts、两 dataset 的标量 CE/完整输出与 within-head 字段，没有展开 group_rows。完整独立审计首次通过后读取 run.json 及 post-exit process binding，确认 1672 predictions/metrics、836 within-head rows 和 836 diagonal exact 复现。现据此定稿并更新两处授权索引；没有修改冻结协议。

叙事只围绕四格交叉读出的结果：两个固定映射分别更偏好自己的训练输入类型。原 diagonal CE 差异不能单独归于平均操作；交叉输入可能超出训练分布，也不能据此证明物理持续性原因。完整匹配身份损失和原 E 目标仍单独报告，没有晋升某个输出。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“The four-comparison probability-transfer criterion failed.” | 固定判据 | point 头的 cell-minus-point CE 为 K +0.827020、IDMT +0.682769；cell 头分别 −2.450289、−3.396308，四项同时小于 −1e−9 不成立。不能只取后两项称平均输入普遍有益。 | 高 | 是，有限判据和实际符号一致。 | 保留 | 保留原文。 |
| 首段：“cannot be attributed to averaging alone” | 因果边界 | n18 diagonal 同时改输入、whitener 与 head；n19 固定各自映射后只见输入匹配依赖。没有物理成分干预或新监督因果检验。 | 高 | 是，纠正过强归因，而非称平均绝无作用。 | 保留 | 保留原文。 |
| 方法段：“original whitening, coefficients and discarded-direction rules” | 固定条件 | pc/cp 不重新估计 covariance、重新 whitening 或训练；保留同一留出组模型和原 null-space 外推约定。 | 高 | 是，解释交叉读出的对象。 | 保留 | 保留原文。 |
| 表格：“first letter … mapping and the second … input” | 记号与分母 | pp/pc/cp/cc 明确头与输入顺序；CE 分母保留 81/58 有定义组，26 文件/六零组仍在数据和输出中。 | 中 | 是，短定义避免逆读表格。 | 保留 | 保留原文。 |
| pp→pc 段：“lost … existing matched identities” | 原身份与净数 | K labelled/timing 丢 1043/368，IDMT 218/128；相同 cell 网格不保证 merged chord-change 身份保留。 | 高 | 是，完整后果不能被 CE 或净匹配掩盖。 | 保留 | 保留原文。 |
| cp→cc 段：“Recovery from cp is not improvement over … E” | 比较基线 | cp 本身交叉分布表现差；cc 相对 cp 提高正确秒数仍丢 52/278 和 16/133 原匹配，且四输出对 E 均失败。不能把差基线恢复写成新方法收益。 | 高 | 是，直接说明不同对照的意义。 | 保留 | 保留原文。 |
| 解释段：“does not identify a physical cause or exclude other temporal representations” | 推断范围 | 当前只有固定映射的缓存输入替换，所有材料已暴露。失败不推出所有时序方法或神经表示无用。 | 高 | 是，限于实际完成的试验。 | 保留 | 保留原文。 |
| 末段：“The independent audit … passed” | 状态及成本 | 审计核全部四输出和身份 trace，过程 22.96 秒；加 prepare/predict/evaluate 及 pretests，共 47.51913 process/test-wall 秒。历史提取/训练及未计时 post-exit bookkeeping 排除，不把缓存当免费端到端方案。 | 高 | 是，清楚区分 producer 完成与 audit 完成。 | 改写（已用） | 保留已通过审计及最终计时链接。 |

| 两索引接续：“did not support transfer across both fixed mappings” | 索引体量与结论 | docs/research/README.md 和 results/README.md 只在原 n18 条目接续一个 n19 链接，保留原主候选失败结果；不新增数据集、候选或泛化主张。 | 中 | 是，短链接承接结果，不复制正文。 | 保留 | 保留两个接续入口。 |

## 三、综合建议

保持短结果和一张四行表，完整对照及逐 ID trace 通过本地结果链接保留。独立审计通过后核对最终状态和时间，正文 424 词；两处索引仅作短接续。避免把“适合自己训练输入”写成普遍学习规律，也不补充阈值、平滑或新拟合方案来救本结果。

发现的写作特征不能证明文本由 AI 生成。
