# Cell-identity R3 amendment language audit

## 一、整体观察

按指定 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 路由审阅 [cell_identity_r3_protocol.md](cell_identity_r3_protocol.md)，再应用 academic-language-audit。实际依据是原冻结协议、R2附录、R2失败元数据和原固定合成recipe；数值审查建议由根代理提供。没有读取部分预测内容、执行新fit或计算held-out指标。

R2独立失败审计与单次固定合成验证现已通过；本稿定为ready for source tests and preparation freeze，没有声称真实R3拟合已执行。实际读取两项run.json，核对梯度、成功条件、原构造数组hash复用及合成停止原因。核心变化只把内部gtol与原验收门槛对齐；正文明确内部停止精度放宽100倍，而非假称所有数值精度不变。科学目标、模型、正则、数据和候选不变，没有新增领域overview或外部论文评价。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| R2段：“rejected because optimizer success is also required” | 既定验收 | R2 CPU gradient∞5.890882e−8虽低于1e−6，但status2 ABNORMAL、success=false。不能只取有利条件追认原fit，或把部分输出当完整科学结果。 | 高 | 是，保留完整失败标准。 | 保留 | 保留原文。 |
| 变更段：“relaxes internal stopping precision by 100-fold” | 数值精度变化 | 1e−8→1e−6确实放宽内部停止；只是新值沿用原已声明的验收accuracy，不是原solver precision保持不变。 | 高 | 是，避免将真实数值变化包装成零变更。 | 保留 | 保留原文。 |
| 变更段：“unchanged NumPy gradient gate ≤1e−6” | CPU最终核验 | 后端内部停止与CPU重算仍可能跨越阈值两侧，外部门槛不增加epsilon，也不以callback/fallback或换backend挽救。optimizer success和finite仍同时要求。 | 高 | 是，新gtol不是保证所有真实fits通过。 | 保留 | 保留原文。 |
| 验证段：“reused all five R2 generated-array hashes”及“projected-gradient criterion” | 固定合成材料与有限验证 | R3沿用原recipe和5个生成数组hash；只有optimizer gtol改变。单次38567×780/24类/145组合成拟合13迭代14求值，CPU gradient∞4.492996693548912e−7，以PGTOL退出，GNU3.89秒，GPU/CPU差1.94e−16。它通过原验收但不保证870真实fits或方法效果。R2failureaudit通过7.33秒，完整gradient差0。 | 高 | 是，限定数值前置验证，不把合成成功写成科学结论。 | 改写（已用） | 保留当前两项核验事实及成本链接。 |
| 执行段：“Restart all 870 fits … do not warm-start or combine” | 执行完整性 | R2八个已接受fit和32部分per-record输出保留而不被拼接到新study。所有六头、145LOGO从零，未使用真实held-out效果选数值方案。 | 高 | 是，新的拟合程序有独立可核验产物。 | 保留 | 保留原文。 |
| 结尾：“Retain every earlier failed-attempt cost” | 成本和失败条件 | 原提取/审计/失败拟合不因缓存复用消失；新阶段单列，若失败转单独数值诊断，不逐fit调参继续。 | 中 | 是，保留真实研究执行开销并限定后续动作。 | 保留 | 保留原文。 |

## 三、综合建议

维持“对齐已有验收目标”和“内部精度实际放宽”的区别。R3并非对R2失败的事后追认，也不是据科学效果挑选容差；其效果仍待全部固定拟合和完整评价才能讨论。

前置核验已完成，附录264词，已停止编辑并交付最终SHA 7e4457984eec428cd8b8de1c4abf84a2cdeb26059d2b3931f6a17f2c2bc4b0ec，供根代理source-bound联合测试/prepare冻结。未声明联合测试或真实R3拟合结果。数值状态说明269词，已同步R2审计通过及R3 ready for freeze；未更新索引，原R1/R2冻结材料均不修改。发现的写作特征不能证明文本由 AI 生成。
