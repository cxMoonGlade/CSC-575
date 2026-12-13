# 声学表示、音级与成本：原文审读

日期：2026-10-22。以下五篇已读正文相关方法和实验；不把特征检索、多音级预测或参数量改善直接等同于和弦识别的端到端优势。来源 PDF 与提取文本在 `papers/`，前四篇下载及 SHA-256 记录在 `representation_sources*.json`。

## 跨论文综合

已知声学问题包含泛音与基音混淆、音色和配器变化、八度折叠造成的低音信息损失。但存在另一个层次：即使知道乐谱中的全部音级，也未必知道标注者把哪些音视为和弦成员。前者需要信号/表示方法，后者涉及音乐上下文及目标标签；二者不能统一归咎于 FFT 精度。

NNLS、音色均衡和学习式 Chroma 已经针对声学问题取得进展。其存在不说明结构最优，也不支持“还无人考虑泛音”这种新颖性表述。2021 年工作给出任务相关的反例：面向乐谱音级的好表示，并不自动获得理想和弦标签。下一步可研究哪些信息应保留、哪些应有条件地抑制，不能预先将所有泛音或旋律音定义为噪声。

## R1 — Müller, Ewert & Kreuzer (2009)

**Making Chroma Features More Robust to Timbre Changes.** ICASSP, 1877–1880. DOI: [10.1109/ICASSP.2009.4959974](https://doi.org/10.1109/ICASSP.2009.4959974)。[作者 PDF](https://sebewert.github.io/publications_pdf/2009_MuellerEwertKreuzer_ChromaFeaturesRobust_ICASSP.pdf)。页码采用Crossref与会议目录；作者机构书目曾列1869–1872，与这两处不符，已纠正。

- **输入：**音频；实验包含合成配器/八度变体及真实录音中的对应音乐片段。
- **操作：**音高滤波器组、对数压缩、DCT、去除低阶系数、逆 DCT、八度折叠与归一化；检索使用 DTW。
- **输出：**CRP Chroma 与片段匹配结果；不是完整和弦序列。
- **误差/保证：**类内/类间余弦距离及匹配分离指标；有限实验支持音色鲁棒性，无普遍不变性或 ACR 保证。
- **总成本：**滤波、特征转换、DTW 都应计入；完整时间/内存未知。
- **失败/条件：**截断参数影响判别性；保留何种信息是表示选择。没有在此文验证扩展和弦、转位和全曲边界。
- **位置/深度：**全文 §§1–5、Tables 1–2、图注已读；未复现代码。实验数值仅用于该文任务。

**本次推断：**Fourier/DCT 可用于改变表示的统计结构；音色不变性须和目标和弦可辨识性一起衡量。

## R2 — Mauch & Dixon (2010)

**Approximate Note Transcription for the Improved Identification of Difficult Chords.** ISMIR, 135–140. [作者 PDF](https://webspace.eecs.qmul.ac.uk/s.e.dixon/pub/2010/Mauch-Dixon-ISMIR-2010.pdf)。

- **输入：**音乐音频；210 首 MIREX 2009 歌曲及标注。
- **操作：**DFT、调律估计与插值、谱标准化、理想泛音字典 NNLS、主/低音 Chroma、自动拍同步、DBN 解码。
- **输出：**含转位等类别的 121 状态和弦序列，另作 25 类归约评价。
- **误差/保证：**正确重叠时长及逐类结果。NNLS 在给定满列秩字典下解唯一，仅是优化性质。Table 1 显示同标准化条件下 25 类得分 79.0→80.0；不能把相对旧系统的约 6 点全部归给 NNLS。
- **总成本：**谱预处理、字典、逐帧 NNLS、拍检测及 DBN；端到端耗时/内存未知。
- **失败/条件：**理想泛音包络、近似幅度相加、固定调律/词表、拍网格都是模型选择；Fig.3 的 maj7 和 N 有退化。作者对 maj7 退化给出泛音可能有帮助的假说，未完成因果验证。
- **位置/深度：**正文 §§1–5、Table 1、Fig.3 与脚注已读；未复现。

**本次推断：**困难转位与泛音混淆具有直接历史证据；该文不能证明当代模型的主要错误仍来自同一机制。

## R3 — Korzeniowski & Widmer (2016)

**Feature Learning for Chord Recognition: The Deep Chroma Extractor.** ISMIR, 37–43. 实读 [arXiv:1612.05065v1](https://arxiv.org/abs/1612.05065v1)。

- **输入：**音频及和弦标签导出的音级目标；383 首歌曲，按歌曲八折。
- **操作：**对数频谱、约 1.5 秒上下文、三层 DNN、12 维输出、线性和弦分类器。
- **输出：**和弦相关 Chroma；评价为大/小三和弦及 N，共 25 类。
- **误差/保证：**WCSR；Table 1 总体 78.8%，原始对数频谱对照 76.1%，加权 Chroma 73.0%。这是该协议经验结果，无泛化保证。由标签生成的理想 Chroma 高分不是音频转录上界。
- **总成本：**STFT/滤波、训练、上下文推理及分类；硬件提到 Tesla K40，完整时间/内存未知。
- **失败/条件：**未来帧意味着额外等待；八度折叠不能保留一般转位信息；小词表评价不证明大词表有效。上下文长度和有效频带来自本数据实验。
- **位置/深度：**§§1–7、Table 1、Figures 2–7 图注与对应结果；未逐像素核对显著图，未运行代码。

**本次推断：**特征是否有价值应固定下游任务检验；不能由某一频带/上下文的局部结果宣布普适最优。

## R4 — Weiß et al. (2021)

**Learning Pitch-Class Representations from Score–Audio Pairs of Classical Music.** ISMIR, 746–753. DOI: [10.5281/zenodo.5624549](https://doi.org/10.5281/zenodo.5624549)。[机构 PDF](https://www.audiolabs-erlangen.de/content/05_fau/professor/00_mueller/03_publications/2021_WeissZZSM_DeepChromaChord_ISMIR.pdf)。用户提供的 `pitchclass_cnn` 对应该文。

- **输入：**预对齐乐谱–音频，含钢琴、室内乐、管弦乐及声乐；部分数据不可公开。
- **操作：**DTW 生成音级监督、HCQT、CNN；另用 Gaussian/HMM 将特征映射到和弦。
- **输出：**乐谱式音级激活；下游三种和弦词表。
- **误差/保证：**音级 precision/recall/F1/余弦相似度及 chord recall。Figures 5–7：特征接近乐谱音级对照，但明显低于由和弦标签直接生成的特征；有限古典音乐实验，无普遍保证。
- **总成本：**乐谱对齐与标注、五谐波 HCQT、CNN 训练推理、HMM；报告部分参数量，完整耗时/内存未知。
- **失败/条件：**乐谱音级与和弦成员不同；八度等价合并部分标签；跨域有所改善但范围有限。早期音级设置用演奏版本划分，下游和弦实验另外约束作品与演奏隔离，不能混为一个协议。
- **位置/深度：**正文 §§1–6、Tables 1–2、Figures 3–7 的图注和对应讨论已读；图上未标注的精确数值未估读，未审训练代码。

**本次推断：**“把音检测准”与“解释和弦”可以分别成为瓶颈；这支持先诊断，不能据古典音乐结果宣布流行音乐声学问题已经解决。

## R5 — Yuan & Devaney (2024 / arXiv 2026)

**A Mamba-Based Model for Automatic Chord Recognition.** 文内标为 ISMIR 2024 Late-Breaking/Demo extended abstract；[arXiv:2601.02101v1](https://arxiv.org/abs/2601.02101v1) 于 2026-01-05 上传。不得仅按上传年称作全新的 2026 正式长文。

- **输入：**uspop2002/MARL 音频标签，10 秒 CQT 片段。
- **操作：**归一化、双向 Mamba、分类头；对比 CRNN 与 BTC。
- **输出：**25 或 170 类和弦序列。
- **误差/保证：**Table 1 的 WCSR 与模型 GFLOPs/参数；作者称准确率差异可能不显著，无恢复或统计保证。
- **总成本：**报告模型计算量、参数和训练硬件；未给完整特征提取、训练、设备传输、延迟、内存和同精度端到端成本。
- **失败/条件：**双向上下文不直接支持因果流式推理。划分细节、独立测试和种子方差未充分报告；不能据此认定泄漏发生，也不能认定已经满足低延迟要求。
- **位置/深度：**短文全部正文 §§1–3、Table 1 和图注已读；未审代码。

**本次推断：**计算效率是真实的应用目标，但不能把参数少、理论线性或 GPU 存在直接当作低延迟结果；finite field 若主张效率也须接受同样核对。

## 实际补充检索

除 `searches/` 中三源索引外，本主题使用了以下网页搜索：

- `site.audiolabs-erlangen.de "chroma" "timbre" Müller Ewert 2010`
- `site.archives.ismir.net "chord" "Non-Negative Least Squares"`
- `site.arxiv.org "chord recognition" "feature learning" Korzeniowski Widmer`
- `"Approximate Note Transcription" Mauch Dixon pdf`
- `"Making Chroma Features More Robust" pdf`
- `"Learning Pitch-Class Representations from Score-Audio Pairs" pdf`
- `"A Mamba-Based Model for Automatic Chord Recognition"`

早期一条 Weiss/Schreiber 查询未命中正确作者；随后由用户提供的仓库 README 核正作者并定位原文。原始网页搜索结果保存在根节点日志。

## 尚未完成实质审读的补充候选

- Müller & Ewert (2010), *Towards Timbre-Invariant Audio Features for Harmony-Based Music*：已核作者/期刊/DOI；本轮实读的是 2009 前作，不混称读完 2010 长文。
- *What Makes a Good Layer? Assessing the Layer-Wise Intrinsic Properties of Music Foundation Models* (2026), arXiv:2608.14819：仅索引候选，不据此评价基础模型是否解决 ACR。
- *Enhancing Automatic Chord Recognition through LLM Chain-of-Thought Reasoning* (2025), arXiv:2509.18700：仅候选，不判断链式推理收益或成本。
- 调律偏差、非十二平均律和非西方和声：在综述中可见范围问题，本轮没有足够专项原始实验，不能给出已证实的当前性能差距。
