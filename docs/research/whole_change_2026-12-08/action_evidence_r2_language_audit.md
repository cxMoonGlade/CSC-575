# Action-evidence R2 addendum language audit

## 一、整体观察

沿 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 轴组织 [前瞻数值附录](action_evidence_r2_protocol.md)，应用 academic-language-audit。实际读取 R1 freeze 的哈希及 fit_failure.json 的状态、fold、计数和标量数值，没有打开282旧模型或分数归档，没有计算留出损失。根代理与独立数学审查者均确认目标等价、含ridge的方向曲率界及R→0极限；独立失败审计首次通过后读取run.json：2820 hashes、282旧报告数值证书/归属核验、partial scores仅hash，失败fit梯度独立重算仍为1.1046295213951174e−6，完整gradient最大差1.17e−15。未重新优化或读其留出目标，basis按原冻结程序恢复后核moments/eigen；不声称basis算法独立。审核GNU0.96秒，原6.47秒失败成本保留；实现方现已确认schema固定：真实solver_success/status及Newton history，没有optimizer_success字段；parent markers/manifest bytecopy，observations/targets只读symlink，不读取旧coef。

附录只改变求解方式，不把数值失败解释为条件证据无效，也不声称新算法效果。三条公式自足说明两列公共分量消元、Newton Hessian和解析步长/下降界；没有补造外部引用或扩大文献论断。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| R1段：“above 1e−6” | 数值与科学状态 | SciPy success 为true，但CPU gradient∞1.1046295207289836e−6超过原门槛；282部分归档不构成完整评价，无prediction_complete或held-out loss。 | 高 | 是，保留联合验收条件，不追认部分结果。 | 保留 | 保留原文。 |
| 第一式：“¼‖w‖²” | 目标等价 | 原两列罚½‖Theta‖²，公共分量罚最小为0，Theta=(-w/2,w/2)得到¼‖w‖²；不是换成通常scalar logistic的½罚。 | 高 | 是，避免隐藏模型/正则变更。 | 保留 | 保留精确系数。 |
| 第三式：“in exact arithmetic” | 数学保证范围 | Hessian沿方向至多按exp(tR)增长，包含ridge项；解析步长下降界R→0为−q/2。不能推出有限精度loss每步严格下降或1000步必通过。 | 高 | 是，范围与独立核验一致。 | 保留 | 保留原文及下一段限制。 |
| 验收段：“actual Newton solver status” | 状态真实性 | 该执行使用新的求解器，不伪造SciPy success；每初值/迭代仍核原NumPy完整矩阵梯度和有限性，原1e−6不放宽。 | 高 | 是，区分目标不变与程序变化。 | 保留 | 保留原文。 |
| 重启段：“Restart all 444 fits” | 输入谱系和选择 | R2独立目录、全部零初始化；原观察/targets仅byte-exact复用，旧282模型/分数仅hash，不warmstart、不读取效果、不拼接部分产物。 | 高 | 是，保持科学范围及完整执行要求。 | 保留 | 保留原文。 |

## 三、综合建议

失败审计和科学schema核对均完成，附录现标记为R2拟合前固定的前瞻数值修正。保留真实失败成本与有限精度边界，不新增参数搜索、后验验收裕量或科学效果主张。原科学协议、R1来源和所有输出均不修改。

正文244词，最终SHA256：`559910db487d45f8de8462460ba3910a0c531c8c37ec77876d3467119b51610d`。协议停止编辑，供源绑定测试及准备冻结；尚无真实R2拟合或效果结果。

发现的写作特征不能证明文本由 AI 生成。
