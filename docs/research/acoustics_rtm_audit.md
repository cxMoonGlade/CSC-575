# 声学干扰、声源分离与 RTM 适用边界审查

检索日期：2026-10-22（America/Los_Angeles）。任务：为 DP4 音频和弦识别寻找已有证据支持的问题，检验 RTM、Fourier、finite field 是否具有针对性。本文是总综述的一条支线，不是整个领域的系统综述，也没有把未检到当成不存在。

采用 nature-academic-search 的多源检索与六项适用性审计；学术专用 MCP 未挂载，使用网页检索定位会议原文、作者上传全文、arXiv、PMC 与出版社元数据。此前会话的网络预检可用。未运行论文代码、未复现实验，也未检查用户音轨。

## 1. 当前证据支持的判断

1. **混合音频中哪些成分承载和弦证据、哪些成分导致模型错误，是有实证基础的问题。**下面 Ueda 的受控模块比较直接涉及抑制打击乐；Jointist 则提供了音高转录表示辅助预测的证据。二者证明的对象不同，不能合并为“声源分离一定有用”。
2. **房间混响是 DP4 当前主要瓶颈，尚未建立。**早期小样本论文把余响列为可能原因；检索到了专门研究重录音乐的摘要，但没有取得完整实测结果。不能用语音识别中的去混响结论替代音乐和弦识别证据。
3. **去除人声或鼓声可能同时去除有用信息。**这是待检验机制：音符、和弦变化时刻与演奏声部不能简单按“和弦／非和弦乐器”划分。保留全部、选择声部、软加权融合与直接学习表示都应保持为候选。
4. **RTM 的物理输入与现有 DP4 数据不同。**成品音乐与已知几何的阵列测量不同；需要传播模型的回传方法不能仅凭一份单／双声道歌曲及和弦标注就获得所需物理条件。这个事实是数据与任务匹配问题，不构成数学上的不可能性证明。
5. **Fourier 有已知的统计建模作用；finite field 目前没有获证的针对性。**完整可逆变换不会增加观测信息。有限域算术的精确性与实际声学模型是否正确、观测是否充分、目标和弦是否可辨识是不同问题。

这些判断限定于下列阅读范围；文献已有某种方案不说明该方案最佳，也不要求新项目只能给原方法补功能。

## 2. 已实质审读的论文

证据标签：**作者**为作者陈述；**实验**为有限数据结果；**推断**为本次审查的判断；**未知**表示未报告或未读到。以下均没有提供对一般真实音频的和弦恢复保证。

### A1. Walsh & O’Maidin (2005)：早期和弦错误及混响解释

来源：[会议原文](https://compmus.ime.usp.br/sbcm/2005/papers/sbcm-paper-2005-1.pdf)。阅读：§2–7，重点 §6、表1–2、§7；未审读所引听觉模型原论文。

| 核对项 | 记录与位置 |
|---|---|
| 输入 | 7个采样合成和弦及 Bach 录音中11个和弦，每例4帧；§6。 |
| 允许操作 | 听觉滤波、毛细胞模型、自相关、音级归组与音程规则；§2–5。 |
| 输出任务 | 根音及和弦类型。 |
| 误差／保证 | 逐例标签正确性；小样本，无受控混响实验或恢复定理。 |
| 总成本 | 含160通道前端及相关计算；总耗时、内存未知。 |
| 失败条件 | 泛音混淆、属七／减和弦不稳定；§6。 |

**作者**在 §7 把早期帧错误归因于瞬态或前和弦余响的可能影响。**推断**：这里只能形成混响假说，不能确认因果，更不能量化其对当前 DP4 的贡献。

### A2. Ueda et al. (2010)：HPSS 与 Fourier chroma

来源：[DOI](https://doi.org/10.1109/ICASSP.2010.5495218)、[作者上传全文](https://www.researchgate.net/publication/224149882_HMM-based_approach_for_automatic_chord_detection_using_refined_acoustic_features)。阅读：§2–5及表1–3；未复现。作者上传页面的自动会议元数据有错，引用采用 ICASSP 2010、5518–5521。

| 核对项 | 记录与位置 |
|---|---|
| 输入 | Beatles 180首，单声道，专辑三折；§4.1。 |
| 允许操作 | HPSS、调音补偿、CQT/chroma、DFT、动态特征、HMM；§2–3。 |
| 输出任务 | 大小三和弦及无和弦序列；复杂标签折叠，表1。 |
| 误差／保证 | 10Hz帧准确率；表2全协方差 HPSS：74.24%→78.48%。 |
| 总成本 | 含分离优化、5候选调音与HMM训练／解码；端到端时间未知。 |
| 失败／假设 | 平稳调音；近循环协方差是近似建模条件；§3.4–3.5。 |

**实验**：完整 DFT 配全协方差结果不变；对角协方差下 DFT 更有效。**推断**：它支持该模型下的特征处理价值，不证明普遍去混响收益、神经模型中的相同收益或当前最优性。

### A3. Cheuk et al. (2023)：Jointist

来源：[arXiv:2302.00286v2](https://arxiv.org/abs/2302.00286v2)、[全文](https://arxiv.org/pdf/2302.00286)。阅读：§3–6，尤其 §4.2、§5.2、§6.1、表5、附录F–G；其余附录浏览，未审查代码。它与2022版本有重叠，本记录不把两个版本作为独立证据。

| 核对项 | 记录与位置 |
|---|---|
| 输入 | 音频；转录／分离训练用 Slakh2100，和弦评估含 Isophonics、RWC。 |
| 允许操作 | 乐器识别、联合转录／分离；转录表示与频谱输入 SpecTNT；附录G。 |
| 输出任务 | 主任务含转录／分离；下游和弦为大小三和弦加N。 |
| 误差／保证 | 表5帧MajMin：79.8→81.2、76.6→78.5；无普遍保证。 |
| 总成本 | 主模型用2×32GB V100；另需转录、表示转换及下游训练。完整成本未知。 |
| 失败条件 | 从头联合训练转录更差；稀有乐器识别较弱；§5.1–5.2。 |

**实验**支持混合表示的局部收益。**推断**：并未单独识别声源分离对和弦的因果贡献，也未验证房间混响。附录G数据划分的具体实施仍需代码核对；此处不据文字简略指控泄漏。

### A4. Ma et al. (2024)：声学时间反演的任务边界示例

来源：[作者开放全文](https://pmc.ncbi.nlm.nih.gov/articles/PMC11124834/)、[DOI](https://doi.org/10.3390/s24103196)。阅读：§2–5、表2–3、离网格实验；不扩大为 RTM 领域综述。

| 核对项 | 记录与位置 |
|---|---|
| 输入 | 阵列声音、几何与矩形房间传播模型；实测15麦克风。 |
| 允许操作 | 镜像法响应、频域共轭回传、稀疏贝叶斯迭代，实测白化；§2、4。 |
| 输出任务 | 声源位置，不是和弦或反射率图像。 |
| 误差／保证 | 位置RMSE、成功率、旁瓣；有限模拟／实测，无普遍定理。 |
| 总成本 | 响应字典、变换、迭代；表2计时是否含预计算未知。 |
| 失败条件 | §3.2.5区内离网格误差最高0.82m；低频未白化实测退化。 |

**推断**：传播模型和空间表示失配值得研究；但把它接入 DP4 会新增数据条件与任务。网格、稀疏点源是方法选择，尚不能认定为任务必要限制。

## 3. 低等级但有辨别作用的直接报告

### A5. Daniel Ko：Automatic Chord Recognition by Music Source Separation

[作者项目报告](https://ko28.github.io/chord-transcription/)，年份未核定，非已核验的同行评审论文。阅读全文文字，未独立读取图中全部数值或复现。

| 核对项 | 记录 |
|---|---|
| 输入 | 1217首歌曲及和弦标签；Data and Preprocessing。 |
| 操作 | Demucs提取bass+other；原音／处理音分别训练同结构模型。 |
| 输出 | 和弦序列。 |
| 误差／保证 | mir_eval多词表指标；作者报告分离版平均更差，无保证。 |
| 总成本 | 作者报告CPU预处理每曲约2分钟；现代设备与总训练成本未知。 |
| 失败／未交代 | 复杂和弦混淆；配对划分、重复种子和分离失真机制未充分交代。 |

**推断**：这是需要复制的反例，不足以裁决分离路线；也说明“更干净”不能直接替代下游指标。人声、鼓声的去除效果应与训练分布变化、伪影及丢失信息分开。

## 4. 待审读候选与检索缺口

| 候选 | 已核对范围 | 尚不能作出的判断 |
|---|---|---|
| Alvarado, Poblete, I. Gonzalez, Y. Gonzalez, *Robustness of the Deep Chroma Extractor and Locally-Normalized Quarter Tone Filters in Automatic Chord Estimation under Reverberant Conditions* | [作者摘要检索页](https://publications.waset.org/abstracts/search?q=Victor+Poblete)；涉及Beatles/Queen重录、不同距离与混响。日期／DOI未知；未取到全文。 | 摘要用预期措辞；未见结果，不计为混响损害或修复效果的实证。 |
| Yoshida, Mitoma, Furuya (2027书目年／2026在线), *Improvement of Musical Chord Recognition Accuracy Using Source Separation and Remix Models* | [出版社元数据](https://doi.org/10.1007/978-3-032-30573-2_24)，CISIS 2026，268–278，首发2026-07-10；出版社推荐引用年与版权年为2027，故在线版仍符合截止日期。全文打开失败。 | 尚无六项审计，不提取改善幅度，不宣称分离／混音方向新颖。 |
| Chang et al. (2025), *Enhancing Automatic Chord Recognition through LLM Chain-of-Thought Reasoning* | [arXiv元数据／摘要](https://arxiv.org/abs/2509.18700)；组合分离等多工具。 | 未审读本文方法，不把整体收益归于分离。 |
| MuQ-BTC (2026), *Audio Chord Estimation Using the SheetSage-Chord Dataset, Pre-trained Features, and Source Separation* | [MIREX列表](https://music-ir.org/mirex/wiki/2026%3AAudio_Chord_Estimation_Results)搜索结果；直接打开失败。 | 未核对提交PDF、切分、分离消融或评估日期，不能据此排名。 |

目前没有足够受控证据比较：真实演奏录音／商业混音中混响造成的和弦错误比例；单／双声道情况下的RTM收益；分离模型的听感或SDR提升与和弦指标之间的稳定关系。语音识别、声源定位、音符转录的证据只可提出机制候选，不能替换这几项验证。

## 5. 由问题出发的研究问题与判定标准

下列为本次提出的假说与实验要求，不是已发表结论。

### 问题一：怎样保留和弦证据而减少混合音频干扰？

核心疑问应是“哪些证据被当前表示错误利用或丢弃”，而不是预设“先去人声”。可比较原混音、HPSS、分离声部、原音与声部软融合、转录辅助表示。先在真实歌曲中定位错误，与同曲相邻正确片段配对；人工核验标注和录音版本，避免把标注歧义当声学失败。

有区分力的实验包括：固定识别器检验输入变化；分别训练识别器检验分布适配；同等训练预算下比较；使用真实分轨的可控混音区分干扰减少与分离伪影。真实分轨来源、许可和和弦标注需要另行核对，不能默认现有Beatles提供分轨。Oracle分轨只给诊断参照，不能替代真实分离器的端到端结论。

输出至少包括时长加权和弦指标、按歌曲的配对差异、稀有和弦与短片段表现、边界误差、预处理加识别总成本。若总体收益仅来自更多计算或换了数据切分，应改变主张；若真实分离器丢失的信息多于消除的干扰，应允许放弃分离并重设计表示。

### 问题二：传播失配是否造成了值得专门处理的真实错误？

只有目标使用情景明确为麦克风采集／重录音乐，且观测到足够损害时，才进入这一支线。先量化真实房间与设备变化，再选择盲去混响、数据增强、传播模型回传或稳健特征。不可直接用可控合成房间中的优势认定实际部署优势。

若保留物理回传，需明确可获得的几何、传播响应、校准成本，以及模型错误时的退化；至少比较合适的阵列处理／逆滤波方法。当前没有证据要求它一定叫RTM；经典反射成像、声源定位、源信号恢复的输出应分别定义。

### Fourier 与 finite field 的进入条件

Fourier可以用于时间频谱、音级结构或空间传播，三者需明确区分。有限域必须针对已定位的数学问题提出机制；把FFT换成NTT的精确整数卷积，只保证量化算术某部分正确，不自动改善观测、声学模型或标签。需同时记量化、模数选择、变换、还原及误差成本；不存在端到端收益时应移出核心贡献。

## 6. 检索记录与引用元数据

搜索词（英文原样，2026-10-22）：

- `automatic chord recognition reverberation robustness room acoustics paper`
- `"chord recognition" "reverberation"`
- `"chord estimation" "reverberation"`
- `"chord recognition" "source separation"`
- `"chord estimation" "source separation"`
- `"chord recognition" "harmonic percussive" paper`
- `"Robustness of the Deep Chroma Extractor"`
- `"Alvarado" "Poblete" chord reverberation`
- `"HMM-BASED APPROACH" "CHORD" pdf`
- `acoustic time reversal reverberation finite aperture room impulse response model mismatch paper`

实质讨论仅依据一手原文／作者报告。学术索引和搜索摘要用于发现候选，不把引用计数或搜索排名视为证据质量。已失败的访问包括：部分WASET摘要页直接打开、Springer章节全文、MIREX2026页面、Ueda作者页PDF下载链接。Ueda全文文字可读。arXiv v3不存在，最终核对实际可用版本为v2。

引用：

1. Walsh, R., & O’Maidin, D. (2005). *A computational model of harmonic chord recognition*. Brazilian Symposium on Computer Music（会议原文9页；DOI未核定）。
2. Ueda, Y., Uchiyama, Y., Nishimoto, T., Ono, N., & Sagayama, S. (2010). *HMM-based approach for automatic chord detection using refined acoustic features*. ICASSP, 5518–5521. DOI: 10.1109/ICASSP.2010.5495218.
3. Cheuk, K. W., Choi, K., Kong, Q., Li, B., Won, M., Wang, J.-C., Hung, Y.-N., & Herremans, D. (2023). *Jointist: Simultaneous Improvement of Multi-instrument Transcription and Music Source Separation via Joint Training*. arXiv:2302.00286v2. DOI: 10.48550/arXiv.2302.00286. 本文使用该预印本，不补造出版状态。
4. Ma, H., Shang, T., Li, G., & Li, Z. (2024). *A High-Resolution Time Reversal Method for Target Localization in Reverberant Environments*. Sensors, 24(10), 3196. DOI: 10.3390/s24103196.
5. Ko, D. (年份未核定). *Automatic Chord Recognition by Music Source Separation*. 作者项目网页；出版与同行评审状态未核定。

本支线不修改项目的总下载清单。下载状态如下；在线阅读成功与本地下载成功分别记录。


### 本地获取记录

- Walsh_OMaidin_2005_Harmonic_Chord_Recognition.pdf：未下载成功（failed / ConnectTimeout）；在线全文已通过网页工具审读。本地获取失败不改变阅读深度记录。
- [Cheuk_et_al_2023_Jointist_arxiv2302.00286.pdf](papers/Cheuk_et_al_2023_Jointist_arxiv2302.00286.pdf)：3103695 bytes；SHA-256 `edcd49caf18c1bcea5b4448bb302de609ef432b932808a72637a9fed8401b927`；来源 https://arxiv.org/pdf/2302.00286。
- Ueda 2010：作者上传全文文字可读，PDF下载链接未成功；Ma 2024：使用PMC开放全文，未另存PDF。
