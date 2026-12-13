# Repeated passages for a six-week chord project

Review date: 2026-10-23. Purpose: assess a course implementation, not establish novelty. No project code or experiments were run.

## Direct precedent: six-item audit

Matthias Mauch, Katy Noland, Simon Dixon. **Using Musical Structure to Enhance Automatic Chord Transcription.** ISMIR 2009, pp. 231–236. [Official paper](https://archives.ismir.net/ismir2009/paper/000076.pdf); [local PDF](papers/Mauch_Noland_Dixon_2009_Using_Musical_Structure.pdf). DOI not checked.

| Item | Evidence and location |
|---|---|
| Input | 125 Beatles recordings, chord references, and manual/automatic beats and structural segments; §§3,5. |
| Operations | Beat-synchronous chroma, Pearson self-similarity, diagonal filtering, greedy repetition selection, elementwise averaging, Bayesian chord decoding; §3. Equal-beat positions are matched; this is not unrestricted DTW. |
| Output | Timed roots and major/minor/diminished/dominant chord qualities, plus no-chord; §§3.4,5. |
| Error/guarantees | Mean per-song correct-duration overlap: automatic beats/segments 63.4→65.9%; two-quality MIREX 70.7→73.0% (Table 1). Unsupported chords count incorrect. Empirical results, no recovery guarantee. |
| Total cost | Includes features, beats, pairwise similarity, segment search, pooling and decoding. End-to-end time/memory unreported; §3. Search restricts segment lengths and starts. |
| Failure conditions | Equal beat counts required; false grouping and beat errors propagate genuine major/minor differences; §§3.2–3.4,4, Figure 4. Median pooling is suggested, not tested (§6). |

Reading depth: §§1–7 read; Table 1 and Figures 1–7 visually inspected (pp. 234–235); references browsed. No appendix. Code and antecedent decoder paper not audited here.

## 对当前课程候选的评议

以下是本次设计判断，**不是作者已验证的结论**。

### 1. 比较对象必须包含简单平均

保留三个版本：

1. 本段独立识别，不共享证据。
2. 自动找到对应片段后，简单平均对齐的 chroma，再用同一识别器解码。
3. 只增加一种保留局部差异的规则，例如按局部与对应片段的一致程度调节共享权重。

第 2 和第 3 项必须使用相同的匹配片段、时间对应关系、前端和解码器。否则无法区分收益来自找到了更好的片段，还是融合规则确实有用。若使用线性模板分数，在其他处理不变时，先平均特征再评分和先评分再平均可能完全等价；不能把这种重排当成独立算法贡献。

简单平均可以成为课程项目的完整主体。第 3 项是否有帮助是实验问题，不应预先承诺；第 3 项失败，也不使一个实现完整、评价诚实的课程项目失效。

### 2. “保留局部差异”有一个真正需要测试的矛盾

共享信息最有用的时候，往往就是本段观测与其他段不一致的时候。因此，见到不一致就拒绝共享，可能同时拒绝了正确修复噪声的机会。反过来，统一标签又可能抹去真实变奏。高模板分数或较大的前两名分差也不保证本段判断正确。

检验方式应同时计数：原来错误、共享后正确的时长；原来正确、共享后错误的时长；以及保持不变的时长。对少量确有局部和弦差异的对应片段单独展示结果，并人工试听核对标签含义。不要只以重复段之间更一致作为成功标准：一致地错仍是错。

这不要求新建大型结构标注集。已有和弦参考能评价输出，另人工检查少量系统提议的对应片段即可。自动系统没有找到重复段时，应保留原输出，而不是强行配对。

### 3. 自动对齐是实质工作，不能藏在预处理里

建议先在拍级 chroma 上找相似对角线，限制候选长度和数量，再处理相应位置。对于 B 个拍，完整自相似矩阵需要二次规模的存储与比较，这是本次复杂度判断；不要直接把所有高帧率特征两两比较，再对每个候选运行无限制 DTW。

记录音频特征、拍检测、相似度构建、候选提取、对齐和最终识别的总耗时；显示自动检测到的对应段，便于发现错配。人工指定的理想对应关系只能作为诊断参照，不能替代主结果中的自动过程。

第一版无需同时解决转调、增删小节、任意变速和跨录音匹配。拍级位置匹配已经能形成完整系统；若它成为明确瓶颈，再把受约束 DTW 作为扩展。

### 4. 六周边界

| Week | Main result |
|---|---|
| 1 | 音频/参考对齐、固定开发与测试歌曲、独立识别基线。 |
| 2 | 拍级相似度和自动重复候选；在几首开发歌曲上可视化核查。 |
| 3 | 简单平均共享证据、统一解码和完整时间轴。 |
| 4 | 一种局部保留规则；固定参数；完成播放与对应片段展示。 |
| 5 | 测试集比较、修复/损害统计、总成本和具体失败例子。 |
| 6 | 报告、演示、整理可复现运行方式。 |

维持单个小词表和一个声学前端。不同时加入深度模型训练、全曲图优化、复杂结构语法和人工编辑传播。人工改一处并传播到其他位置可留作扩展。

### 5. 与此前 NTT 方案相比

这一候选直接使用录音里的额外观测来改善可播放的和弦谱，算法工作包含音乐特征、序列对应和有条件的信息共享。评价的中心是实际输出有没有变好，以及改善是否值得额外成本；不再主要证明几种算术实现等价。

因此，它更有课程项目价值，但不是更容易保证获得正结果。Fourier 自然用于音频分析；目前没有需要有限域才能解决的步骤。先例说明课程方案有可依循的起点，不构成否决，也不证明局部差异处理已经解决。
