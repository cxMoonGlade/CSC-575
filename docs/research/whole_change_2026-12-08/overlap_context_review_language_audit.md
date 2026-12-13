# Overlap-context review language audit

## 一、整体观察

审阅 [overlap_context_review.md](overlap_context_review.md) 全文，沿用 nature-writing 的 manuscript / algorithmic / method + experiments / en / generic 路由，并按 academic-language-audit 审查证据边界和术语。实际读取当前pinned `infer_utils.py`、`model.py`的分段和网络实现、`chordrec/strum_external.py`的保存/裁切/事件取帧代码、旧episode聚合代码与excursion_summary.csv，以及n15结果。另读取 [只读来源审计](overlap_context_source_audit.json)，使用独立代理对实际checkpoint及依赖代码的CPU元数据核验；本语言审查未另行加载checkpoint或执行forward。

这是后续可检验问题的技术便笺，不是冻结协议或实验结果。主文没有新数据集、阈值、融合器、窗口平均或按参考择优，也没有声称已得到可靠度。旧四帧均值的结果只用于排序研究问题，没有被写成排除所有有序模式的定理。没有新增领域overview或对外部论文的实质评价。

来源核验细节留在此处而不堆入主文。实际checkpoint SHA256为 `80297850d7d2150093d5ae2bcb090466566ad24fa835a5c1e67f16ca38a3ea44`；实际hparams记录16000Hz、100fps、10秒，未记录n_fft/hop。当前constructor硬编码2048窗及160 hop，STFT权重形状(1025,1,2048)旁证；残留`second_gru=False`等字段未被该constructor读取。八层时间3核、stride1、time pooling1给出名义前GRU半开支持，依赖torchlibrosa 0.1.0的center/reflect与Hann约定。声学分支各有两层双向GRU，拼接后的chord GRU另有一层双向处理。model eval/no_grad关闭dropout并使用固定BN统计，Logmel ref1/top_dbNone没有逐片最大值归一化。

当前代码与保存的外部source snapshot SHA相同：infer_utils为 `b51f3bfee58deb83bcf6528a962cfb8be197fe3e633f2580b16763508b3db46d`，model为 `8724a077524662e037548549637fbbf2b09e8991259a128b2b620331924d6396`。来源JSON的SHA为 `9115131a5b4c2423aad661bf64537f8c3ebaf292ee3cffeda0d24c6aea8b4e8c`，保存其余依赖hash、载荷阅读范围与未计时成本。归档核验只读一个raw_outputs实例的header和元数据，未读取新的预测值、音频或参考载荷；源码本身确认写出时已经deframe。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| 首段：“Keep the original event … a … b” | 任务固定 | 比较同一原生事件的同一全局帧，a/b不因另一上下文或参考标签而重选；讨论的是可观察证据，未构造新输出。 | 高 | 是，防止context检查偷偷加入重新检测或oracle择优。 | 保留 | 保留原文。 |
| 旧结果段：“favoured the current label over the preceding one” | 旧证据准确性 | CSV中false5+8=13全部target_window_positive，true65+79+83+32=259全部positive。该量是B相对A的均值差，不是24类argmax保证；代码先平均四帧，再跨run平均。 | 高 | 是，明确旧统计量及其不能排除的有序信息。 | 保留 | 保留原文。 |
| 几何段：“local frame k maps to global frame 500i+k”及保留区间 | 实际实现 | 10秒窗、5秒步、100fps的源代码映射；N>1先丢1000帧，N1保留端帧，不能对称地按真实音频端裁另一视图。 | 高 | 是，决定是否存在另一context及可匹配帧。 | 保留 | 保留原文。 |
| 支持段：“nominal pre-recurrent support … ±0.144 seconds” | 支持与模型范围 | 2048/16000 STFT加8个时间卷积扩到±2304样本；完整段内k15..985。实际16k波形末端与段末另验，不包含原采样域soxr范围，更非双向网络最终RF。 | 高 | 是，避免将局部前端支持误写成整个模型只看0.288秒。 | 保留 | 保留原文。 |
| 支持段：“chord and strum-regression outputs feed another bidirectional chord GRU” | 已有条件信息 | E已经包含strum分支输出及多级双向上下文，不能把另一context视为独立新传感器，或将变化唯一归因某一GRU。 | 高 | 是，技术事实直接限制解释。 | 保留 | 保留原文。 |
| 范围段：“Preserve … both-wrong … missing alternatives … tail-padding flags” | 负例与可用性 | wrong-P/both-wrong/third-class、单view、额外端点view、padding及round后crop外事件均保留，不能只分析有利的E错P对事件。 | 高 | 是，维持下一问题的完整证据范围，没有按真值筛选可用数据。 | 保留 | 保留原文。 |
| 成本段：“Export adds no forward pass within that rerun … complete inference again” | 成本范围 | 两个头每段1001×27×4=108108字节仅是原始数组payload；现缓存已丢segment轴，恢复必须完整重推，IO/压缩/总时间未测。 | 高 | 是，避免“已算过”被写成现在可免费取得。 | 保留 | 保留原文。 |
| 末段：“would not justify a selector” | 停止与证据强度 | 若只重复低margin/边缘/少数组模式，或正确E也同样被扰动，尚不能支持可靠修正。没有在便笺中选择阈值、组合或fallback。 | 高 | 是，预先保留可失败的解释，不预告方法成功。 | 保留 | 保留原文。 |

## 三、综合建议

优先问题保持为同一事件的另一个已有context，四帧顺序不并行另跑。所有表述区分代码与元数据事实、旧有限结果、待检验问题；selected中部与discarded边缘并非等质量或独立的概率估计。未来材料、完整对照和执行规则仍需独立冻结，本便笺没有启动这些工作。

便笺566词（空白分词），两个新文档的6个本地链接均有效。本轮仅保存两个新Markdown文件；不修改n15及以前冻结材料，不更新项目索引，不建立实验node或新数据集。发现的写作特征不能证明文本由 AI 生成。
