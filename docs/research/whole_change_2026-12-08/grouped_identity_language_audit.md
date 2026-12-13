# Grouped calibration protocol language audit

## 一、整体观察

审查 [grouped_identity_protocol.md](grouped_identity_protocol.md) 全文、两组公式、固定分折和数值验收规则，沿用 nature-writing 的 manuscript / algorithmic / method + experiments / en / generic 路由。实际读了原计划的第21、40、42–44行及上下文、前一pair诊断结果和已审计数据来源。本次尚未运行真实拟合；协议内容已完成最终复核，执行状态由实验产物记录。

研究问题接续原计划的开发设置、分数尺度和单/双来源对照。协议将学习对象限定为共享全局尺度，没有宣称学习到逐事件可信度选择。训练可用标注与预测时只用E/P及系数分开说明；OOF仅隔离各模型自身组的监督，不冒充新确认或未见数据。正文970词，无新增领域overview论述或外部论文评价。

执行前的方法复核发现原平方和惩罚会在复制输入时给双来源更弱的有效正则。经独立设计复核，现改为总非负尺度的平方，真实拟合仍未开始。该改动用于消除比较混杂，没有比较两种正则的实测分数，也没有增加模型网格。

下表按章节与实际文本片段定位；涉及初稿的条目明确标识版本。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 开头：“The learned quantities are global scales shared by every event.” | 方法范围 | 仅学习一个或两个共享非负系数，没有event-specific gate、class参数或recording-group参数；不能把它写成已学习何时信任某一来源。 | 高 | 是，清楚界定待检验模型族。 | 保留 | 保留原文。 |
| Material：“Canonical group IDs are dataset + ':' + source_group”及哈希分折 | 数据依赖 | Klangio同演奏的两声道、IDMT同piece的全部速度/乐器版本必须共享fold；dataset前缀和哈希盐固定可复现，不读标签分折。 | 高 | 是，分组规则直接决定监督隔离。 | 保留 | 保留原文。 |
| Objective：“This sums group-normalized losses; it does not average them.” | 分母与单位 | 每组分母是该组全部event-cell目标秒数；先归一再对training groups求和。若改成mean会改变相对固定惩罚强度，不能当等价实现。 | 高 | 是，消除可能改变模型的歧义。 | 保留 | 保留原文。 |
| Objective 初稿：平方和惩罚；现稿：“The fixed penalty acts on total nonnegative scale” | 比较混杂 | 若P=E，平方和可通过均分系数将同一总尺度的惩罚减半。现有总尺度平方与单来源系数为beta_E+beta_P时完全一致；单来源规则保持不变。 | 高 | 是，属于执行前公平比较设计，不是试结果后调正则。 | 改写（已用） | Penalty = 0.5 × (sum of active nonnegative coefficients)². |
| Objective：“Coefficients need not be unique; fixed initialization and optimization determine the returned decomposition.” | 可辨识性 | 新目标凸但不一般严格凸；重复来源可有多种等价系数分解。固定程序仍给出可复现模型，不把系数当唯一来源可信度。 | 高 | 是，避免由优化结果推断未被保证的机制解释。 | 保留 | 保留原文。 |
| Execution：“For each out-of-fold prediction, its model uses only labels from the other four folds” | 真值访问边界 | prepare可构造所有固定soft targets；某组在其他fold是训练组。隔离对象是每个OOF模型与其预测组，而非整个fit_predict过程从未读取任何held-out标签。 | 高 | 是，必须避免沿用此前纯诊断的全局真值屏障表述。 | 保留 | 保留原文。 |
| Prediction：“argmax of linear logits”与exact tie first index | 数值与输出一致性 | 不对softmax概率取argmax，避免极小正系数下概率舍入制造并列；正E-only必须复现原神经标签，零系数uniform并列保留。 | 高 | 是，直接影响比较可复现性。 | 保留 | 保留原文。 |
| Evaluation：“Event-supported correctness … a duration fraction rather than an event count.” | 指标定义 | 分子为每cell预测类的参考覆盖秒，分母为总支持event秒；mixed targets不硬化。另报有效组均值和duration pool，prefix仍由完整输出指标计入。 | 高 | 是，防止把duration指标误写为event-count accuracy。 | 保留 | 保留原文。 |
| Evaluation：“A cross-entropy gain alone does not satisfy the research goal.” | 目标一致性 | 主要CE检验固定族是否利用额外身份信息；假切换、准确时长和逐旧label/timing身份仍需完整报告。局部概率收益不能抵消真实变化丢失。 | 高 | 是，保留原始研究问题，未以更容易上升的指标代替。 | 保留 | 保留原文。 |

## 三、综合建议

定稿保留三固定模型、18次拟合、同fold/soft target/目标函数/优化器及所有原始实例。固定penalty、CE差1e−9的数值判据、独立KKT残差1e−6验收均在任何真实拟合之前给定，失败不放宽或重试。L-BFGS-B自身gtol仍为1e−8，两种数值检查没有混写。

材料全已暴露；分组OOF仅支持本固定族的开发诊断，未消除先前方法选择或已发布网络训练/验证的接触。构造材料不参与训练，保留22指法/88录音来源及变体依赖；4013标签疑点和26零支持文件仍保留。负结果仅限制该固定低容量族，不外推为学习融合无用。

已核对本地链接。无新数据、拟合结果或一般严格凸/系数唯一声明。随后由主流程冻结并执行；本次首句状态措辞更新未改变任何模型、分折、优化或评价规则。发现的写作特征不能证明文本由 AI 生成。
