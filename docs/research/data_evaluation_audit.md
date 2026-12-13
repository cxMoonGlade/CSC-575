# 和弦识别：数据、标注、评价与泛化问题审计

调研日期：2026-10-22。范围：Automatic Chord Recognition/Estimation from audio；本文件是问题导向的专题审计，不是穷尽式系统综述。5 篇论文进入实质讨论；未复现模型。用 **[作者]**、**[实验]**、**[推断]** 分别标记作者解释、有限样本观察和本次判断。未见的保证和成本均记未知，不把缺少保证解释成不可能。

## 1. 已知问题及尚未解决的部分

| 已知问题 | 支撑证据 | 既有进展 | 仍需检验的问题 |
|---|---|---|---|
| 同一声音可以有多种合理和弦描述 | P1 的跨参考案例；P2 的 50 首歌、4 名专家及明确的伴奏任务 | 多参考数据、个性化表示、P4 的稀疏纠正 | 如何输出校准的多解/用户相关结果；哪些分歧是任务差异，哪些才是听辨错误？ |
| 单一参考的准确率不能完整表达音乐用途 | P1 的逐帧声音识别与抽象转写之分；P2 的 pitch-class 指标不评价和声功能 | 分层词表、多个比较函数、人工协作 | 指标是否与用户可演奏性/编辑成本一致；多参考如何聚合才符合任务？ |
| 公开标注多，实际可用的同步音频较少 | P3 中 20,086 JAMS 只有 2,283 属于音频来源，其余是乐谱；P4 仅能使用 267 首 Billboard | 数据整合、预计算特征、P5 合成音频 | 限定音频条件下，如何增加有效覆盖并避免合成到真实的偏差？ |
| 合并语料与随机切片会混淆泛化 | P1 合并后去掉 18 个重复曲目；CASD 是 Billboard 子集；ChoCo 收录既有语料 | 录音/作品去重，版本分组；P5 将同作品两次演奏放在同折 | artist/song/version/domain 的独立性应分别报告；新作品、新录音、新风格不能混称同一泛化能力 |
| 格式统一不等于语义、时间或媒体统一 | P3 的音频秒与乐谱小节拍不同；罗马数字转换依赖调性；元数据链接未检验音乐内容 | JAMS、Harte、保留原始 Roman annotations、转换验证 | 可靠对齐、不同版本匹配、来源追踪、转换误差传播仍是实际问题 |
| 合成数据高分不能保证真实泛化 | P5 BTC 在合成域 MajMin 97.22%，到 Winterreise 47.25%；架构与目标域改变收益 | 合成/真实混合训练 | 哪些音色、配器、和声与标注差异造成失败；能否在固定真实数据和预算下稳定改进？ |
| 降低标注成本尚缺真实人力证据 | P2 专家平均每曲 20.25 分钟；P4 用理想 oracle 而非真人 | P4 展示纠正能传播到其他标签 | 纠正时间、错误的人工意见、反复交互、用户满意度与校准是否支持实际收益？ |

**边界判断。** P2 的平均人际一致率不是普适 Bayes 上界或不可突破定理；超过它并不能单独证明模型过拟合。P1/P2 说明任务定义和参考选择影响分数，不能推出声学识别已经做完。P3 缓解数据表示碎片化，没有把 2 万份标注变成 2 万首独立可训练音频。P5 是数据不足的一条尝试，不是合成数据普适替代真实音频的证据。

**与 RTM/Fourier/finite field 的关系 [推断]。** 上述证据没有建立“传播混响是现有 Beatles/CASD 等基准的主要瓶颈”，也没有表明有限域算术误差是当前和弦识别误差的重要来源。因此，尚不能以这些已知问题为 RTM+NTT 方案背书。Fourier/结构表示若服务于移调泛化、多解或鲁棒性，需要和这些明确任务对应；物理回传若服务于录音条件失配，需要另有目标场景与数据证据。

## 2. 逐篇审计

### P1 — Humphrey & Bello, 2015

**文献。** Eric J. Humphrey, Juan P. Bello. *Four Timely Insights on Automatic Chord Estimation*. ISMIR 2015, pp. 673–679. [官方全文](https://archives.ismir.net/ismir2015/paper/000294.pdf)。DOI 未在所核记录中找到，记未知。本地：[PDF](papers/Humphrey_Bello_2015_Four_Timely_Insights.pdf)。

**实际阅读深度。** 已读正文 §§1–5、Tables 1–3、Figures 1–2 周围解释；参考文献仅查相关入口，未运行 companion notebook。定位用论文印刷页 673–679。

| 核对项 | 原文核对 |
|---|---|
| 输入 | 混合商业音乐与已有时间对齐和弦标签；Isophonics、Billboard、MARL 合并得到 1,235 曲，识别并去掉 18 个重复后 1,217；200 首 Rock Corpus 留作额外分析（§§2.3、3，674–675）。 |
| 允许操作 | 比较 multiband chroma+GMM/k-stream HMM 与 CQT+CNN+Viterbi；同 157 类词表、五折；词表外标签训练时忽略；跨参考逐曲分析（§§2.1、3）。 |
| 输出任务 | 时间对齐和弦序列及误差诊断；指出瞬时声音识别与结构性转写可能要求不同结果（§4.3，677）。 |
| 误差与保证 | 时长加权 chord-symbol recall，分母为比较规则适用区间；多个词表。Rock Corpus 选每曲更匹配参考用于分析。无泛化或上界定理（§2.2、3.1）。 |
| 总成本 | 两系统五折训练、特征与节拍提取、去重和参考转换、解码、逐曲人工分析；论文没有统一端到端耗时/硬件/人工成本。 |
| 失败条件 | 非标准调音、用传统和弦难以充分描述的内容、词表/参考差异、同音集合的不同概括；这些是案例和协议相关失败，不证明相应音乐“不可分析”（§4）。 |

**证据判断。** [实验] “I Saw Her Standing There” 上模型与一个参考的 tetrads 分数低，却在多数时段能匹配至少一个人工观点（§4.4）。[作者] 倡议结构化/多标签与主观评价。[推断] 这为多参考稳健评价提供动机；案例不能量化当今所有模型误差中歧义所占比例。跨 Rock Corpus 得分降低同时伴随词表变化，不能归因为纯声学域偏移。

### P2 — Koops et al., 2019：CASD

**文献。** Hendrik Vincent Koops, W. Bas de Haas, John Ashley Burgoyne, Jeroen Bransen, Anna Kent-Muller, Anja Volk. *Annotator subjectivity in harmony annotations of popular music*. *Journal of New Music Research* 48(3), 232–252. DOI [10.1080/09298215.2019.1613436](https://doi.org/10.1080/09298215.2019.1613436)。[机构全文](https://research-portal.uu.nl/ws/files/236635069/Annotator_subjectivity_in_harmony_annotations_of_popular_music.pdf)；本地 [PDF](papers/Koops_2019_Annotator_Subjectivity.pdf)。

**实际阅读深度。** 精读 §§3、5.1–5.3、6.3–6.4、7，读取 §4 的时间统计与案例；§6.1–6.2 的统计建模仅定位/局部阅读，未复算因子模型。页码用期刊印刷页；PDF 有封面，印刷 236=PDF 7。

| 核对项 | 原文核对 |
|---|---|
| 输入 | Billboard 中能稳定在线访问、按播放量筛出的 50 首歌曲，4 名有音乐学位和 15–25 年经验的专家（§3.1–3.2，236）。 |
| 允许操作 | 按“在含低音/鼓与旋律的乐队中用自己乐器演奏”目标听写；手工验证的 beat grid、可扩展标签菜单、原视频和可选合成试听；允许保留分歧（§3.3，237）。 |
| 输出任务 | 每位专家逐拍和弦标签、主观难度、耗时；后续估计两两/多标注者一致性。不是训练一个音频识别模型。 |
| 误差与保证 | WCSR 多粒度比较、Krippendorff α、相关与统计检验。Table 3：majmin .73，sevenths_inv .54，tetrads_inv .52；没有普适预测上界的定理（242–246）。 |
| 总成本 | [实验] 每曲每人平均 20.25±11.55 分钟（5–60）；另有筛选、节拍核验、界面开发、格式/统计成本，金额与总工时未完整报告（§4.1，238）。 |
| 失败条件 | 50 首高可访问性流行歌、4 人和特定伴奏目标，不能代表所有音乐与用途；beat grid 排除了细粒度时间分歧；指标仅 pitch class，不反映功能（§3、7）。 |

**证据判断。** [实验] 转位纳入后平均一致率下降，分歧不只来自扩展音；调音偏差在本样本内未解释总体分歧（243）。[作者] 用“subjectivity ceiling”解释与 MIREX 的差异并提出个性化。[推断] Table 5 跨数据集比较和平均专家一致率不构成误差下界；作者的过拟合解释是可能机制，需要同录音、同任务与多参考实验验证。不能把所有分歧都当标签噪声，也不能把任何差异都认作合理主观选择。

### P3 — de Berardinis et al., 2023：ChoCo

**文献。** Jacopo de Berardinis, Albert Meroño-Peñuela, Andrea Poltronieri, Valentina Presutti. *ChoCo: a Chord Corpus and a Data Transformation Workflow for Musical Harmony Knowledge Graphs*. *Scientific Data* 10, 641. DOI [10.1038/s41597-023-02410-w](https://doi.org/10.1038/s41597-023-02410-w)。[作者全文](https://albertmeronyo.org/assets/pdf/s41597-023-02410-w.pdf)；本地 [PDF](papers/deBerardinis_2023_ChoCo.pdf)。

**实际阅读深度。** 精读方法中数据整合/转换 pp.3–7、Data Records pp.13–16、Technical Validation pp.17–19、Usage 中的数据格式说明；KG 本体设计 pp.8–12 只局部阅读，不对其推理完备性作评价。

| 核对项 | 原文核对 |
|---|---|
| 输入 | 18 个既有集合，含音频与乐谱标签、多种表示及不齐全元数据。 |
| 允许操作 | JAMification、原始符号解析与 Harte 转换、保留 Roman 功能信息、RDF 生成与外部链接；转换所需调性取原数据（pp.3–7）。 |
| 输出任务 | JAMS 注释库与知识图谱；v1.0 有 20,086 文件，其中音频来源 2,283、乐谱 17,803；不是音频估计器（p.13）。 |
| 误差与保证 | 72 个手工 gold JAMS 检验转换；4 专家审查规则并修正 27 条；196 个最终转换样例 193 正确（Table 7，98.5%）。样本验证，无全库零错保证。 |
| 总成本 | 数据专用解析器、元数据整理、表示转换、人工规则审查、图谱构造和链接验证；总时间/费用/下游训练开销未统一报告。 |
| 失败条件 | 乐谱的 measure:beat 不能直接当音频秒；调性灵活作品有多个正确转写；MIDI 链接按标题相似度，未验证音乐内容/转调（pp.7、14）；元数据不全；样本粒度不同可影响验证分数。 |

**证据判断。** [作者] 统一表示并保留来源有利于复用。[推断] 这是对整合问题的有效进展；尚不能把文件数当独立录音数。CASD/Isophonics/JAAH 都是被整合来源，再与原集合拼接会重复计入；训练划分应按作品/录音身份追踪。未对 ChoCo 全库进行音频指纹去重，实际跨来源重复率未知。

### P4 — Koops et al., 2023：SERENADE

**文献。** Hendrik Vincent Koops, Gianluca Micchi, Ilaria Manco, Elio Quinton. *SERENADE: A Model for Human-in-the-loop Automatic Chord Estimation*. 2023 4th International Symposium on the Internet of Sounds, pp.1–7. DOI [10.1109/IEEECONF59510.2023.10335212](https://doi.org/10.1109/IEEECONF59510.2023.10335212)。审读版本 [arXiv:2310.11165v1](https://arxiv.org/abs/2310.11165v1)，2023-10-17；[本地 PDF](papers/Koops_2023_Serenade.pdf)。

**实际阅读深度。** 已读全文正文 §§I–V、所有结果表/成本定义；参考未逐篇审读，无附录。

| 核对项 | 原文核对 |
|---|---|
| 输入 | 178 Beatles+267 可取得的 Billboard 曲目；22,050 Hz 音频的 bass/global NNLS chroma 与 60 秒全局 pitch profile；可额外提供 oracle 标签（§II–III）。 |
| 允许操作 | DenseNet 特征和双向 separable NADE，自回归预测并以 oracle 替换部分子标签/更新隐藏状态；固定曲目测试集为 Beatles 30+Billboard 61（§IV-B）。 |
| 输出任务 | 调根/调性、和弦根、相对根、性质、低音六种子标签；含人工约束的和声转写。 |
| 误差与保证 | root/majmin/sevenths；oracle cost=提供子标签占比，ROI=准确率增量/cost。纠正 10% 错误标签时平均 ROI 1.18（§IV-B.3）；是有限 oracle 实验，无真实用户提效保证。 |
| 总成本 | 175k 参数，单 GPU 约一小时训练（§II-B）；另有 NNLS、全局特征、第一次预测、选择纠正、第二次解码；人工时间与完整延迟未知。 |
| 失败条件 | oracle 模拟真人且标签无误；成本把连续帧和不同子标签等价，作者承认不合理（§V）；modal key 被排除、复杂和弦压缩；MIREX 对照使用不同测试子集（Table II）。 |

**证据判断。** [实验] 稀疏纠正可影响未直接纠正标签。[作者] 明确提出真实成本与长程一致性仍需研究。[推断] “模型何时应询问、如何传播局部修订、实际节省多少时间”是可验证的问题；不能把 1.18 解释成真人时间改善 18%，也不能把不同测试集 Table II 当排名。

### P5 — Majchrzak & Mańdziuk, 2025：合成到真实

**文献。** Martyna Majchrzak, Jacek Mańdziuk. *Training chord recognition models on artificially generated audio*. 审读 [arXiv:2508.05878v1](https://arxiv.org/abs/2508.05878v1)，2025-08-07，预印本；DOI [10.48550/arXiv.2508.05878](https://doi.org/10.48550/arXiv.2508.05878)。未核到同行评审 venue，不能当已审期刊论文。[本地 PDF](papers/Majchrzak_Mandziuk_2025_Artificial_Audio.pdf)。

**实际阅读深度。** 已读 §§1、3–6，Tables 1–4 与 Figures 3–4 的正文解释；相关工作仅查入口，未运行公开模型。无附录。arXiv 页面只列 v1，符合本次日期截止。

| 核对项 | 原文核对 |
|---|---|
| 输入 | AAM 3,000 合成曲；Winterreise 24 作品×2 可获取演奏；Billboard HT 用 739 曲。HT 的 AAM 因人工特征提取仅用 192 曲（§3、Table1）。 |
| 允许操作 | BTC 用 CQT（不是直接 raw waveform），HT 用 NNLS chroma；12 调移增广；从头训练/仅末层微调；单集合与混合集合六折，同 Winterreise 作品的两版本同折（§3.4、4）。 |
| 输出任务 | 25 类 maj/min/N 时间序列，不能据此评估复杂词表泛化。 |
| 误差与保证 | Root/MajMin 的 WCSR 与 CCM 加权分数，六折均值/标准差。BTC AAM训练：AAM 97.22±.34、Winterreise 47.25±9.26 MajMin；为该协议观察，无跨域保证（Table3）。 |
| 总成本 | 特征、增广、训练六折；HT 手工提取构成实际瓶颈。Table4 报每轮约1–180分钟，最长实验作者称可达10天；单GPU型号、总预处理/推理成本未见（§5.4）。 |
| 失败条件 | 合成和真实复杂度/标注不同，AAM仅maj/min；混合实验改变集合大小，单集合与混合并非固定数据量；只试2模型和少数域；仅末层微调不代表全部迁移方法（§4–6）。 |

**证据判断。** [实验] 合成数据可迁移部分能力，加入合成的收益随架构/目标域变化；不能从合成域高分推出实录解决。[作者] 称 BTC 混合与仅 Winterreise 差异不显著，所读正文未给具体检验统计/显著性方案，故不独立确认该统计结论。[推断] 值得研究的是针对某种可测失配的生成/适配策略，并固定真实训练集、增广数、预算与按作品划分；“加更多合成数据”本身没有充分论证。

## 3. 可由问题驱动的后续调查

1. **多参考的可靠性与任务条件化。** 在相同歌曲上测试模型置信度是否能区分专家一致段与分歧段；区分“检测分歧”“覆盖可接受解”“符合指定伴奏任务”。CASD 50 曲只够有限验证，不能把四人投票当普遍人类分布。
2. **具有明确来源的跨域失败。** 固定真实训练集，改变音色、配器、调音、和声或录音条件中的一个因素；分别报告同曲新演奏与新作品，不把二者合并。P5 给出问题证据，尚未隔离各因素的因果贡献。
3. **人机协作的实际代价。** 先复核局部修订传播，随后测真人的有效纠正时间、接受度与错误回退；不使用帧级 oracle 比例代替人力。
4. **数据与评价一致性。** 建立录音身份、作品身份、标注目的、词表和对齐来源记录；这是任何方法结论成立的必要研究条件，可以构成基准贡献，但单独“下载并转格式”不自动构成研究贡献。

这些不是最终选题排序。应结合其他声学/时序/结构线审计，选有证据的失败现象，再决定数学方法；不根据“实现容易”决定重要性。

## 4. 检索与访问记录

使用 nature-academic-search 的 multi-source-search/citation-verification 方法。专用 academic-search MCP 不在本会话工具中，采用搜索工具发现与出版社/作者机构/arXiv/官方会议全文；Crossref REST 核对 P2/P3/P4 的 DOI、题名、日期/venue。preflight：PubMed、Crossref、arXiv 三端点可达。父任务另保存三源批量检索记录于 `searches/`。

本专题主要查询（2026-10-22）：

- `chord annotation subjectivity dataset CASD agreement expert chord recognition Koops 2019`
- `Humphrey Bello Four Timely Insights Automatic Chord Estimation 2015 pdf`
- `ChoCo chord corpus Scientific Data 2023 harmony annotations limitations dataset overlap`
- `"automatic chord" "cross-dataset" recognition generalization`
- `"automatic chord recognition" "dataset bias"`
- `"Annotator subjectivity in harmony" filetype:pdf`
- `"Serenade" "Human-in-the-loop" chord pdf`

访问障碍：Nature HTML 跳转认证、PMC 浏览器检查；ChoCo 改用作者 PDF。CASD 的出版社/机构 `/files/` 路径 403，机构正式 `/ws/files/` 路径成功。ISMIR 2015 裸 PDF 在 requests 返回406，添加 `?download=1` 成功。没有因此把摘要当全文。

## 5. 待审读候选（不据此作实质结论）

- Ni, McVicar, Santos-Rodriguez, De Bie (2013), *Understanding effects of subjectivity in measuring chord estimation accuracy*, IEEE TASLP 21(12), 2607–2615。由 P2/P4 参考文献发现；未读原文，DOI 待核。
- Koops, de Haas, Bransen, Volk (2017), *Chord Label Personalization through Deep Learning of Integrated Harmonic Interval-based Representations*, International Workshop on Deep Learning and Music；[arXiv:1706.09552](https://arxiv.org/abs/1706.09552)。仅元数据/摘要。
- Schuberth (2021), 跨版本/跨数据集和弦识别硕士论文，[机构 PDF](https://audiolabs-erlangen.de/content/05_fau/professor/00_mueller/01_group/2021_Schuberth_ChordCrossVersion_MasterThesis.pdf)。只读搜索中的结论摘录，不能据此引用实验优劣。
- [arXiv:2602.19778](https://arxiv.org/abs/2602.19778)，父任务发现的伪标签/蒸馏后续工作；本专题未审读，需核定截至2026-10-22可用版本再评价。

## 6. 复核材料

本文件旁 `papers/` 保存本次 5 篇 PDF 及 `pdftotext -layout` 文本。所有页码以原论文为准；CASD 印刷页 232 对应 PDF 第 3 页，印刷页 236 对应 PDF 第 7 页。文本提取中的图表和数学符号可能失真，若复现统计/公式，应回到 PDF 图像与源代码。未声称完成原始数据重分析或模型复现。
