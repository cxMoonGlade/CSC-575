# Overlap-context result language audit

## 一、整体观察

按 nature-writing 的 manuscript / algorithmic / experiments / en / generic 路由审阅 [结果笔记](overlap_context_result_note.md)，并应用 academic-language-audit。实际读取已完成 annotations/summaries.json 的两来源 all/core 总体关系、几何覆盖、固定切点，以及 interpretation/summary.json 的固定 margin 表、来源集中汇总和全部第三类 all/core 表。读取完整审计 run.json 的范围、状态与成本、storage.json 的分项；完整来源逐行重构由独立审查代理完成，本语言审查不重复神经前向或逐音频核验。

先行写作计划在 prepare 期间没有读取新观测或标签；正文在 annotation 完成通知后起草。全审计通过后，第三类八表另由独立代理从 annotation 重组复核。通过指保存结果和统计可复核，不代表已有可靠选择器。没有新增领域 overview、外部论文评价或方法推广。全文只把局部参考覆盖差称为局部差异，不将其改写为新输出准确率、真实变化保留或完整时长收益。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“selected a reference-supported label outside the two original argmax candidates” | 有限正证据 | 第三类存在 t_z>0 且 t_a=t_b=0 的案例，不能说上下文无信息或只随原错误漂移；没有新预测路径，后文说明这是候选参考覆盖。 | 高 | 是，保留与主问题有关的正证据，同时限制任务层次。 | 保留 | 保留原文及后文的 partial coverage 限定；结论明确尚未证明超出原24维完整分数的信息。 |
| 首段：“associated with a better candidate more often … varied by dataset and margin stratum” | 关联与分母 | 相对 keep_E，support_P 的非零 g 正例比例在两来源总体均较高；Klangio仍以负例为主。该比例不能把双方皆错或无参考支持事件算成正例，也不等于模型输出改善。 | 高 | 是，既不能只报富集，也不能据负例否定所有关联。 | 保留 | 保留主表四类分母及固定 margin 例子。 |
| 材料段：“exactly reproduced … all 38,567 native events” | 复现范围 | 全418文件原raw/frame/event数组及CSV完成精确复现，旧native网格未替换；原先未绑定的档案在本次freeze绑定，正文没有虚称早期已冻结全部档案。 | 高 | 是，复现是解释新增上下文观测的前提。 | 保留 | 保留原文。 |
| 表前：“g=t_b−t_a … local comparisons” | 误差与输出定义 | t为mixed cell中各候选参考覆盖秒；1e−9仅作符号分类，累计正负秒使用连续g，未相抵成净方法收益。双方皆错与unsupported另列。 | 高 | 是，定义决定小表可以回答的问题。 | 保留 | 保留原文。 |
| 几何段：“complete local acoustic support and two complete, unpadded contexts” | 子集选择 | core的选择依据已冻结几何，与真值无关；Klangio17712/23477、IDMT10750/15090，其他层及无alternate保留。选中与丢弃上下文不因此成为等质量、独立或概率读出。 | 高 | 是，避免将core当全部事件或自动可靠视图。 | 保留 | 保留原文及完整汇总链接。 |
| margin段：“77.1% versus 78.1% … 79.1% versus 54.0%” | 竞争解释 | 两格都使用预定中位数和非零effect分母。第一格没有额外富集，第二格仍有差异；粗分层不能排除连续margin混杂，也不支持“margin已解释全部”。 | 高 | 是，两个方向均保留，不依结果改分层。 | 保留 | 保留原文。 |
| 第三类段：“all 161 … 61 … 66”与“94 core … 51 … 20” | 子集与总体一致性 | Klangio agreement第三类总体+20.577/−29.562秒，core +17.286/−7.256秒。只给core会掩盖总体负向秒数更大；47个新支持中43集中在同五组。 | 高 | 是，完整与核心应并列解释。 | 保留 | 保留两套结果和来源集中性。 |
| 第三类段：“57 … while 344 … Relative to E … 65/77 … P … 59/155” | 新支持与选择优劣 | IDMT core disagreements共506，57案例有原两候选未覆盖的身份；344个有参考支持的cell对z无支持，另97无参考支持。第三类新增支持并不保证优于任一原候选。 | 高 | 是，对正证据提供对应负例和正确分母。 | 保留 | 保留原文。 |
| 结论：“No selector, new path or boundary-preservation result was produced.” | 研究阶段 | 此诊断只做既有事件观测和事后参考附着，既有boundary标记不是新路径评分；stable switch也不代表当前候选一定错误。没有学习、投票、平均或阈值扫描。 | 高 | 是，明确结果尚不能完成原目标，而非认定该方向无效。 | 保留 | 保留原文。 |
| 成本：“179.67 … 0.39 and 0.54 … 830.80 MiB” | 成本范围 | 四阶段168.78秒，全审计10.85秒，独立存储复核0.04秒；重组GNU计时0.39秒和只读独立重组复核0.538秒分列。830.80MiB是三个已核验stage工件，含343.09MiB segment档案，不含旧输入/snapshot/log/audit等。 | 高 | 是，完整replay不是免费；完整CPU user/system和历史研究成本未知，不补造。 | 保留 | 保留范围限定；开发synthetic wrapper 0.2344488秒另在审查记录中，不计入这些实验总量。 |

## 三、综合建议

正文保留“已有可观察身份差异”和“尚无可靠选择依据”两个层次。不要把部分支持写成整cell正确，也不要把core有利结果代替全体结果。来源集中性和粗margin控制只限制当前关联解释，不证明内在不可能；暴露材料、同曲多stream和同模型上下文均不构成独立新确认。

正文599词（空白分词，含表），一个四行表承担主比较；完整alternate关系、双方皆错、unsupported、无alternate、第三类、来源组和旧边界信息保留在原JSON，不凭主文精简删记录。三个结果写作文档及本轮索引审查共11个本地链接、三索引现有79个本地链接均有效。冻结overlap协议SHA仍为7590c578debfd8483bd90d3061c12dc5f4bbfb54585c5f33e962029b2d51ee68。独立数值审计复用原interval matcher，未再次做FFT或神经推断；本文件是语言与证据边界审查。冻结协议、代码、测试和结果数据均未修改。发现的写作特征不能证明文本由 AI 生成。
