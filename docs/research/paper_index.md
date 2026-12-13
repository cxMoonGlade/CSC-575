# 实质审读文献索引

共22项论文/综述，另列1份作者项目报告。版本与实际阅读深度以对应专题的六项审计为准；“已审读”不意味着全文每段、全部代码和所有引文均已复核。所有条目都有一手原文依据，未获取全文的候选不计入本表。

| 编号 | 文献 | 年份/实读版本 | 审计 |
|---|---|---|---|
| F1 | McVicar et al., Automatic Chord Estimation from Audio: A Review of the State of the Art | 2014期刊 | [综述](foundational_audit.md) |
| F2 | Papadopoulos & Peeters, Joint Estimation of Chords and Downbeats from an Audio Signal | 2011期刊；HAL作者稿 | [节拍与和弦](foundational_audit.md) |
| F3 | Pauwels et al., 20 Years of Automatic Chord Recognition from Audio | ISMIR2019 | [领域回顾](foundational_audit.md) |
| R1 | Müller, Ewert & Kreuzer, Making Chroma Features More Robust to Timbre Changes | ICASSP2009作者稿 | [表示](representation_audit.md) |
| R2 | Mauch & Dixon, Approximate Note Transcription for the Improved Identification of Difficult Chords | ISMIR2010作者稿 | [泛音与低音](representation_audit.md) |
| R3 | Korzeniowski & Widmer, Feature Learning for Chord Recognition: The Deep Chroma Extractor | ISMIR2016；arXiv v1 | [学习特征](representation_audit.md) |
| R4 | Weiß et al., Learning Pitch-Class Representations from Score–Audio Pairs of Classical Music | ISMIR2021 | [音级与和弦目标](representation_audit.md) |
| R5 | Yuan & Devaney, A Mamba-Based Model for Automatic Chord Recognition | 文内ISMIR2024扩展摘要；2026上传arXiv v1 | [计算成本](representation_audit.md) |
| T1 | Korzeniowski & Widmer, On the Futility of Learning Complex Frame-Level Language Models for Chord Recognition | 2017；arXiv v2 | [时序](temporal_vocabulary_audit.md) |
| T2 | Korzeniowski & Widmer, Improved Chord Recognition by Combining Duration and Harmonic Language Models | ISMIR2018；arXiv v1 | [持续时间与事件](temporal_vocabulary_audit.md) |
| T3 | Jiang et al., Large-Vocabulary Chord Transcription via Chord Structure Decomposition | ISMIR2019 | [结构与长尾](temporal_vocabulary_audit.md) |
| T4 | Akram et al., ChordFormer: A Conformer-Based Architecture for Large-Vocabulary Audio Chord Recognition | 2025在线/2026卷期；v1与接受稿合计一项工作 | [版本与长尾](temporal_vocabulary_audit.md) |
| T5 | Kim & Park, An Event-Based Sequence Modeling Approach to Recognizing Non-Triad Chords with Oversegmentation Minimization | ICASSP2026；实读arXiv v1 | [事件与分段](temporal_vocabulary_audit.md) |
| P1 | Humphrey & Bello, Four Timely Insights on Automatic Chord Estimation | ISMIR2015 | [目标与评价](data_evaluation_audit.md) |
| P2 | Koops et al., Annotator Subjectivity in Harmony Annotations of Popular Music | JNMR2019 | [CASD与分歧](data_evaluation_audit.md) |
| P3 | de Berardinis et al., ChoCo: a Chord Corpus and a Data Transformation Workflow for Musical Harmony Knowledge Graphs | Scientific Data2023 | [数据转换](data_evaluation_audit.md) |
| P4 | Koops et al., SERENADE: A Model for Human-in-the-loop Automatic Chord Estimation | IoS2023；arXiv v1 | [人工纠正](data_evaluation_audit.md) |
| P5 | Majchrzak & Mańdziuk, Training Chord Recognition Models on Artificially Generated Audio | 2025；arXiv v1 | [跨域](data_evaluation_audit.md) |
| A1 | Walsh & O’Maidin, A Computational Model of Harmonic Chord Recognition | SBCM2005 | [早期声学证据](acoustics_rtm_audit.md) |
| A2 | Ueda et al., HMM-Based Approach for Automatic Chord Detection Using Refined Acoustic Features | ICASSP2010；作者上传全文 | [HPSS与DFT](acoustics_rtm_audit.md) |
| A3 | Cheuk et al., Jointist: Simultaneous Improvement of Multi-instrument Transcription and Music Source Separation via Joint Training | 2023；arXiv v2 | [转录辅助](acoustics_rtm_audit.md) |
| A4 | Ma et al., A High-Resolution Time Reversal Method for Target Localization in Reverberant Environments | Sensors2024 | [邻域任务边界](acoustics_rtm_audit.md) |

不计入论文数的低等级材料：A5，Daniel Ko，*Automatic Chord Recognition by Music Source Separation*，作者课程/项目报告，年份与同行评审状态未核定。[审计](acoustics_rtm_audit.md)。

## 引用核验

2026-10-22运行literature-review技能的DOI核验脚本，18个不同DOI均解析成功（包括候选的DOI，不等于18篇已实读文献）。随后用DataCite补齐7个arXiv/Zenodo条目的题名与年份；其余采用Crossref。记录在 `searches/doi_verification_input_citation_report.json` 和 `searches/datacite_verification.json`。

核验发现并纠正：R1作者机构书目页码与Crossref/会议目录不一致，采用1877–1880；源分离/混音候选章节2026-07-10在线但出版社建议引用年为2027；T4早期稿与接受稿数值不同，采用后者并保留版本说明。DOI可解析只证明标识存在，不能替代全文阅读或结论审查。

没有DOI或DOI未核实的条目，使用官方会议/作者原文和题名作者核对；不补造标识。
