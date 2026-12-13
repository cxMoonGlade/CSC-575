# 和弦识别：时间分段、时序建模与大词表问题审计

检索与阅读日期：2026-10-22。本文负责两个主题，不代表整个 ACR 领域的系统综述。审读 5 项工作、6 个全文版本；另外列出候选，不把摘要结论当作已验证证据。阅读以一手全文为准；没有运行模型或复现实验。下文“未知”包括论文未报告和本次尚未核验，两者分别标明。

## 按问题综合

| 已知问题 | 已有进展及证据范围 | 仍需区分的问题 |
|---|---|---|
| 时间模型可能主要学到重复标签，未充分利用和弦进行 | 2017 的负结果针对特定、仅看历史标签的帧级模型；同作者 2018 改用和弦事件和独立持续时间模型后获得端到端改善 [T1–T2] | 不能据旧标题断言复杂时间模型无用。声学条件、训练目标、时间粒度和推断近似须分别研究 |
| 帧级输出产生过分段 | 2026 事件 token 方法报告过分段评分改善 [T5] | 减少碎片是否同时漏掉短和弦，应按持续时间与边界分别测量；该文没有给出完整的短时长分层结果 |
| 长尾和弦被简化为常见类别 | 结构分解、重加权、Conformer 和事件建模已有进展，但审读工作仍报告残余混淆 [T3–T5] | 数据不足、扩展音声学证据不足、标签歧义是不同解释，现有混淆矩阵不能独立识别原因 |
| 成分表示与音乐语义不完全一致 | T3 允许按根音、三和弦、低音和扩展音预测；这是一种可修改的表示选择 | 相同音级集合可对应不同和声解释；扩大字典、改表示、引入上下文是不同研究选择，不能默认只优化已有分解 |
| 总体分数掩盖类别差异 | 已有类别平均召回、成分召回、分段及转位评价 [T3–T5] | 不能只凭 major/minor 或正确时长分数宣称扩展和弦、短和弦、转位均已改善 |

当前最扎实的结论是“这些具体实验仍存在错误和目标间的经验权衡”；尚无证据说明某个权衡是表示族或任务本身的必要障碍。也不能直接横向排列各论文分数：词表、标签归约、数据划分和汇总方式不同。

## T1：帧级语言模型的负结果，2017

**文献。** Filip Korzeniowski, Gerhard Widmer. *On the Futility of Learning Complex Frame-Level Language Models for Chord Recognition*. AES Conference on Semantic Audio, 2017. 实际读取 [arXiv v2](https://arxiv.org/abs/1702.00178v2)，[本地 PDF](papers/Korzeniowski_Widmer_2017_Futility_Frame_Level_arxiv_v2.pdf)。arXiv DOI：10.48550/arXiv.1702.00178；会议单篇 DOI 未核实。

1. **输入：** Billboard 去重后742首；571首训练/验证、171首测试；标签归约为24大小三和弦加 N，10 fps。
2. **允许操作：** 比较 Markov/LSTM 标签模型；接入相同声学预测后分别用 Viterbi/hashed beam search；另测去掉连续重复的事件序列。
3. **输出：** 下一标签概率、最终定时和弦。
4. **误差/保证：** log-probability 与 WCSR；ConvNet+HMM 78.9%、+RNN 78.7%（Table 2）。经验结果，不是任意帧级神经模型的“不可能定理”。
5. **总成本：** 频谱、声学网络、LSTM训练、解码；K40见致谢，完整耗时/内存未报告；RNN解码近似。
6. **失败条件：** 作者讨论自转移主导及时间模型看不到声学变化信号；近似搜索也是竞争解释。25类归约是设计选择。

**阅读位置与深度：** PDF pp.2–6，§2–5、Tables 1–2及图注细读；引用文献未逐篇核验；无附录。作者“futile on principle”的措辞不能扩大为一般结论。后续 T2 已展示改写建模任务的有效性。

## T2：分离持续时间与和弦语言模型，2018

**文献。** Filip Korzeniowski, Gerhard Widmer. *Improved Chord Recognition by Combining Duration and Harmonic Language Models*. ISMIR 2018, pp.10–17。[会议页面](https://ismir.net/conferences/ismir-2018/)、[实际读取 arXiv v1](https://arxiv.org/abs/1808.05335v1)、[本地 PDF](papers/Korzeniowski_Widmer_2018_Duration_Harmonic_Language_arxiv_v1.pdf)。arXiv DOI：10.48550/arXiv.1808.05335；会议存档 DOI 未核实。

1. **输入：** 1,125首音频，四折；另有去重后的符号标注训练语言/时长模型；25类归约。
2. **允许操作：** STFT/滤波组、CNN声学预测；GRU事件语言和二元变化/不变化时长模型；hashed beam search。
3. **输出：** 带边界的和弦序列。
4. **误差/保证：** Table 3，标准模型→最佳模型 maj/min WCSR 79.5→80.5%，分段分数80.4→81.4%；无普适保证，近似搜索无最优误差界。
5. **总成本：** 声学训练、额外符号数据、超参搜索、时长/语言训练与逐帧搜索均需计算；无完整时间/内存测量。有限阶模型另作精确解码比较。
6. **失败条件：** 采用均匀标签先验；实现的时长模型仅依赖历史变化，非声学及和弦内容。它们是建模假设；大词表、跨风格结论未知。

**阅读位置与深度：** PDF pp.2–6，§2–5与Tables 1–3细读，pp.7–8参考文献浏览；无附录。动态时长与事件语言的正结果修正了“T1意味着时间建模无价值”的误读。

## T3：结构分解与长尾，2019

**文献。** Junyan Jiang, Ke Chen, Wei Li, Gus Xia. *Large-Vocabulary Chord Transcription via Chord Structure Decomposition*. ISMIR 2019, pp.644–651。[官方全文](https://archives.ismir.net/ismir2019/paper/000078.pdf)、[本地 PDF](papers/Jiang_et_al_2019_Chord_Structure_Decomposition.pdf)。[DOI 10.5281/zenodo.3527892](https://doi.org/10.5281/zenodo.3527892)随后通过DOI Handle及DataCite题名/年份核验，记录见`searches/datacite_verification.json`。

1. **输入：** 1,217首、五折60/20/20划分，CQT及移调；范围文字 C1–C7 与252 bins不一致，精确配置需查代码。
2. **允许操作：** CNN/BiLSTM预测六组成分，重加权，字典约束CRF。
3. **输出：** 和弦标签与时间；301类及成分评价。
4. **误差/保证：** Table 2，无加权 frame/class 77.19/34.75%，(0.5,10)为74.59/40.22%；无统计泛化或罕见类识别保证。
5. **总成本：** CQT、增强、五折训练、成分到字典评分及CRF；完整耗时/内存未报告。
6. **失败条件：** §4.5–5明示复杂→简单、罕见扩展音漏检与重加权误报；遗漏音是否标注是作者推测。忽略不完整三和弦、六度编码方式是表示选择，不是任务必要限制。

**阅读位置与深度：** 正文pp.644–649，重点§3–5、Tables 1–2；Figure 5–6结论依据正文与图注，未逐格重算；pp.650–651参考文献浏览；无附录。作者也明确表示表示设计尚未完善。

## T4：ChordFormer——核验版本差异

**文献。** Muhammad Waseem Akram, Stefano Dettori, Valentina Colla, Giorgio Carlo Buttazzo. *ChordFormer: A Conformer-Based Architecture for Large-Vocabulary Audio Chord Recognition*. IEEE Transactions on Audio, Speech and Language Processing, vol.34, pp.581–595，2026卷；2025-12-23在线发表。DOI：[10.1109/TASLPRO.2025.3646468](https://doi.org/10.1109/TASLPRO.2025.3646468)。

实际先读 [arXiv v1](https://arxiv.org/html/2502.11840v1)，随后核对[作者机构接受稿](https://www.iris.sssup.it/retrieve/485be142-ac71-4f4b-92fe-624d1e8ac756/ChordFormer_A_Conformer-Based_Architecture_for_Large-Vocabulary_Audio_Chord_Recognition.pdf)；下列数字采用接受稿。它不是最终排版版。[本地接受稿](papers/Akram_et_al_ChordFormer_IEEE_Accepted_2025_3646468.pdf)，[本地v1](papers/Akram_et_al_2025_ChordFormer_arxiv_v1.pdf)。

1. **输入：** 1,217首、五折60/20/20，CQT+移调。
2. **允许操作：** Conformer、结构成分预测、加权损失、CRF；接受稿主配置16 attention heads。
3. **输出：** 定时和弦、301类及成分结果。
4. **误差/保证：** 接受稿Table III，无加权 frame/class **79.08/39.34%**，(0.7,20)为**74.16/44.71%**；新增转位与ARWCSR评价。无泛化保证。
5. **总成本：** CQT、增强、调参、五折训练、字典评分和CRF；未找到端到端耗时/内存表，不能以参数选择证明效率优势。
6. **失败条件：** §V仍报告相近性质混淆和加权代价；§VII提出根音及类别平衡改进。解释仍是特定数据的经验判断。

**版本纠正：** v1对应数字是78.77/38.84%，不可混用；接受稿增加消融，不能声称“没有消融”。**阅读位置：** v1正文§III–VI；接受稿PDF pp.7–9（§III-F、§IV、Table III）、pp.11–14（§V相关错误分析、§VI相关消融讨论、§VII）。接受稿完整§III及全部表格未逐项重审；图像未逐格复算。

## T5：事件 token 与过分段，2026

**文献。** Leekyung Kim, Jonghun Park. *An Event-Based Sequence Modeling Approach to Recognizing Non-Triad Chords with Oversegmentation Minimization*. ICASSP 2026, pp.15277–15281；DOI：10.1109/ICASSP55912.2026.11464925。会议身份核对[官方节目](https://www.cmsworkshops.com/ICASSP2026/view_paper.php?PaperNum=11517&bare=1)，DOI/页码来自[作者代码库引用](https://github.com/KimLeekyung/ACR_seq2seq)。实际读[作者arXiv v1](https://arxiv.org/html/2604.24386v1)、[本地 PDF](papers/Kim_Park_2026_Event_Based_Seq2Seq_arxiv_v1.pdf)，未比对会议最终PDF。

1. **输入：** 471首、25.6秒CQT片段，170类。
2. **允许操作：** Transformer编码/自回归解码，0.1秒时间token，整体或根音/性质拆分，以及相似度预训练。
3. **输出：** 定时和弦事件。
4. **误差/保证：** WCSR、DHD分段评分；Table 2，TE→最终模型 tetrads 66.1→73.2%、过分段分数81.4→92.9%。有限实验，无保证。
5. **总成本：** CQT、增强、预训练、训练和自回归推断；完整时间/内存未报告。
6. **失败条件：** §3.3仍报告maj6→maj。0.1秒网格是设计限制；短和弦分层性能未知。五折描述将留出折用于验证/早停，独立测试安排未明，不直接认定数据泄漏。

**阅读位置与深度：** arXiv全文§1–4，Table 1–2及图注；代码未审，Fig.3未逐格重算；无附录。不能将过分段改善等同于短和弦或跨曲风泛化问题已解决。

## 研究判断与可区分的假说

以下是本次综合后提出的研究问题，不是上述作者已经证明的结论，也未完成新颖性检索。

- **边界与短和弦：** 在固定声学预测下，分段策略改善是否主要来自删除错误碎片？应同时检查真实短和弦召回、边界偏差和长和弦碎裂，而非只选一个平滑分数。可能的失败结果是碎片减少但真实变化也被吞掉。
- **长尾与声学证据：** 固定训练先验，用配对声音改变扩展音强度/音色；另在不改声音时调整采样或损失。这样区分“听不到区别”和“类别先验压制”。还需多标注或人工复核排查标签解释差异。
- **表示设计：** 对实际词表检查成分表示是否有碰撞、遗漏、语义约定不一致，再研究替代表示；已有结构分解不证明该分解最合理。
- **代价：** 选择同等识别或分段误差比较全流程成本；固定GPU下的单一分数不能证明同精度端到端优势。

与原先方法兴趣的关系：这些证据并未指出空间波场传播误差是 Beatles 等录音的主要瓶颈，因而尚不支持把 RTM 定为核心解法。Fourier/有限域表示也必须对应明确的可辨识性、鲁棒性或总成本假说；可逆坐标变换本身不增加观测信息。数学性质与真实音频收益需分别证明或测试。

## 仅候选，尚未六项审读

以下只用于后续补齐文献，不能以其摘要宣称问题已解决。

| 候选参考条目 | 已核对范围 | 后续用途 |
|---|---|---|
| Brian McFee, Juan Pablo Bello. *Structured Training for Large-Vocabulary Chord Recognition*. ISMIR 2017,188–194。[官方PDF](https://archives.ismir.net/ismir2017/paper/000077.pdf)；DOI未知 | 官方首页/摘要及作者库说明 | 结构标签与辅助训练的早期对照 |
| Marcelo Bortolozzo, Rodrigo Schramm, Claudio R. Jung. *Improving the Classification of Rare Chords with Unlabeled Data*. arXiv:2012.07055v2，2020初投/2021修订；ICASSP2021身份来自T5参考文献，未另核期刊库。[条目](https://arxiv.org/abs/2012.07055v2)；会议DOI未知 | 本地arXiv检索元数据/摘要 | 半监督方法是否改善长尾，额外数据与成本 |
| Nghia Phan, Rong Jin, Gang Liu, Xiao Dong. *Enhancing Automatic Chord Recognition via Pseudo-Labeling and Knowledge Distillation*. arXiv:2602.19778v5，2026；作者comment称accepted DAFx26。[条目](https://arxiv.org/abs/2602.19778v5)；会议DOI未知 | arXiv元数据/摘要，未核会议全文 | 稀有类别、教师偏差、数据与训练成本 |

跨专题更新：BMACE（arXiv:2601.02101v1）已由[表示与成本专题R5](representation_audit.md)完成六项审读，因此不再属于整个调研的待审读候选。伪标签文献v5日期核为2026-07-03，处于截止范围内，仍未完成实质审读。

## 检索记录与覆盖范围

2026-10-22 使用网页检索、arXiv、ISMIR官方存档、作者机构IRIS与会议官方节目；复用团队 `searches/arxiv_raw.xml`。检索词包括：

- `automatic chord recognition short chords segmentation limitations transformer extended chord vocabulary paper 2024`
- `automatic chord recognition timbre generalization overtones paper chord boundaries duration bias`
- `Korzeniowski Widmer 2017 chord recognition temporal models frame level language modeling paper`
- `Jiang chord structure decomposition large vocabulary chord recognition reweighting paper 2019`
- `McFee Bello 2017 structured training large vocabulary chord recognition`
- `ChordFormer 10.1109`
- `An Event-based Sequence Modeling Approach 2026 conference`
- `Improved Chord Recognition by Combining Duration and Harmonic Language Models zenodo`

本分支有意选择“旧负结果→后续正结果”和“分解方法→近期更新”两条线。未完成引文穷尽、统一数据复现或代码训练划分审计，不据此声称已经确定当今最优算法。正文存在的模型选择、作者推断、有限实验与未知内容已分别标出。
