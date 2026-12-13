# Action-order protocol language audit

## 一、整体观察

按 nature-writing 的 manuscript / algorithmic / method+experiments / en / generic 轴组织 [前瞻协议](action_order_protocol.md)，再用 academic-language-audit 检查。读取既有 n21 结果和旧 episode_protocol.json 的 observable 定义；新设计和分母来自根代理及独立审稿人已核定的规格。未读取新T值、执行观察、评分或修改旧来源。概念设计已获认可。根代理在正式输入/源码冻结、任何新观察之前授权唯一开头措辞澄清：将可能暗示信息丢失的问法改为native与run-mean-preserving reversal下的目标关联比较；统计量、对照、分母和所有判据均未改变。

问题只检验一个继承的端点统计量及一个固定反转对照。它不构成新信号、时序因果干预或可部署 selector；所有不确定性均贴合实际操作，不扩展成普遍不可能结论。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“inherit the relative-gate/episode diagnostic” | 新颖性与来源 | d及局部方向与旧方法同源；本次新增的是固定全动作目标和顺序对照，不可称新声学特征。 | 高 | 是，沿原研究链条命名。 | 保留 | 保留原文。 |
| 对照段：“complete (cell width,E,P) tuples” | 配对操作 | 宽度与分数一起反转才保duration-weighted means；均值核验rtol0/atol1e−12不声称bit-exact。不重生成参考或预测路径。 | 高 | 是，决定反转对照能解释什么。 | 保留 | 保留原文。 |
| 符号段：“structural check” | 正确性误读 | E winner恒定使两种次序下方向正为结构事实；P++只说明相对变化，不证明B为top或正确，非++也不是删除许可。 | 高 | 是，避免将同一argmax逻辑当独立声学佐证。 | 保留 | 保留原文。 |
| AUC段：“eight …155 …34 …683” | 评价分母 | 仅同时含strong/failure的source groups定义within-group AUC；其余样本全保留但AUC null。无反转变化仍纳入，差值记0，不能按效果删组。 | 高 | 是，无隐藏样本筛选。 | 保留 | 保留原文。 |
| 判据段：“more than 1e−9” | 两套数值约定 | 主AUC和成对差比较继承n21/effect的1e−9；描述sign用旧gate的1e−12；AUC score tie严格相等记.5，不混用容差。 | 高 | 是，防止浮点与信号门槛混淆。 | 保留 | 保留原文。 |
| 末段：“cannot establish temporal causality” | 解释边界 | 原支持窗口未变但顺序人工更换；结果不能证明信息独立于E/G，也不能证明安全动作。判据失败即结束本固定分支，不改统计或shift救结果。 | 高 | 是，与允许操作和未检验问题一一对应。 | 保留 | 保留原文。 |

## 三、综合建议

保持短协议、一个明确统计量和一个配对对照；所有原动作和目标支持保持可追溯。后续实现应照固定容差和分母，不根据结果修改逆序方式、AUC方向或统计量。新增计时单列，旧提取/评分不包装为免费。未更新索引或结果正文。

本次只改问题措辞，不另建数值/实验附录。此前未执行版本SHA256：`768fe64e0ee7af384fc1f7a897b49d544277c0538cdc902cd6c9185a09d69549`；最终协议346词，SHA256：`928234d8e8a41d0236cb47a23ab37ecbea6af244d87195efaa2ed0b1ffaf887c`。协议停止编辑，供正式源码和输入绑定。

发现的写作特征不能证明文本由 AI 生成。
