# Choice-model numerical revision language audit

## 一、整体观察

审查 [disagreement_choice_r2_protocol.md](disagreement_choice_r2_protocol.md) 全文及括界公式，沿用 nature-writing 的 manuscript / algorithmic / method + experiments / en / generic 路由。实际读取R1失败fit报告、完成标记缺失、两阶段GNU time和独立失败审计；数学与程序定义同实现、审查代理交叉核对；最后复核补明Dg=0组的两类训练权均设为0，避免形式上的0/0。原协议及其SHA保持不变，本轮仅新增数值附录与本语言审查。

R1是独立数值验收失败，未完成预测或效果评价。独立审计重算梯度与KKT、核对停止产物，没有解析partial预测或计算held-out指标。R2尚未真实拟合。正文不把停止解释为selector有效性的负结果，不称求解器修复为模型创新，也不承诺相同预测。没有新增领域overview或外部文献评价。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| R1段：“reported success … exceeded the fixed … acceptance limit” | 求解状态与独立验收 | L-BFGS-B的relative-objective退出不是原KKT门通过；报告rho为1.061170440e−6，独立重算1.061170439934e−6，均大于1e−6。 | 高 | 是，解释停止原因，没有用接近门限代替通过。 | 保留 | 保留原文。 |
| R1段：“there is no prediction-completion marker or evaluation” | 结果边界 | 11个fit报告中10个接受，848个partial prediction pairs保留；没有完成标记和效果评价，独立失败审计也未读取这些预测内容。 | 高 | 是，区分保存中间产物与可解释的完整实验。 | 保留 | 保留原文。 |
| R1段：“Missing intermediate cost details remain unknown.” | 完整成本 | prepare/fit_predict/audit分别1.58/2.00/1.40秒；已保存fit函数时间，但失败前shared load/write细分未保存，不能补造分摊。 | 高 | 是，主文提供阶段总成本，链接保留未知细节。 | 保留 | 保留原文。 |
| R2段：“changing the solver can change held-out predictions” | 解的不唯一与实验隔离 | 目标一般不保证参数分解唯一，固定坐标顺序可能返回不同分解；全24从原初值重做，不拼接R1 partial路径。 | 高 | 是，避免“只改工程所以输出必相同”的无依据承诺。 | 保留 | 保留原文。 |
| 循环段：“solver success with zero cycles” | 数值规则 | 在原初始化先算完整目标与梯度；已满足1e−8时不再做根求解扰动。同规则适用于全部fits，未根据效果选择路径。 | 高 | 是，预先固定的终止定义，不是失败后放宽验收。 | 保留 | 保留原文。 |
| 验收段：“Keep the original … acceptance gate unchanged.” | 容差与失败处理 | 新求解器以1e−8为success要求，独立1e−6 gate不变；循环上限、root参数、顺序与无fallback均在真实执行前确定。 | 高 | 是，明确新求解程序和原验收标准各自作用。 | 保留 | 保留原文。 |
| 验收段：“do not guarantee convergence within finite precision or 1,000 cycles” | 数学保证边界 | 坐标严格凸及括界只保证精确坐标问题有适当根，不自动保证有限精度实现或固定轮数全局KKT成功。 | 高 | 是，区分已核数学性质与尚未运行的数值表现。 | 保留 | 保留原文。 |

## 三、综合建议

主文保持为原协议的数值附录，不重新叙述候选定义和效果标准。R1产物终止保留，R2单独冻结、全部重做、独立审计；完整模型族、目标和评价定义均不变，拟合程序单独指定。尚未生成R2结果，不更新主README或将数值修复写成方法成功。

附录382词（空白分词），两个新文档的3个本地链接已核对，目标均存在。原协议SHA保持不变。发现的写作特征不能证明文本由 AI 生成。
