# 七和弦模板扩展：语言与证据审查

## 一、整体观察

本轮使用 `nature-writing` 与 `academic-language-audit`。范围为根目录 README 新增的 “Seventh templates” 小节及目标状态修改、扩展实验 README、protocol_notes，以及图中文字和播放器说明。真实吉他说明另见 [guitar_language_audit.md](guitar_language_audit.md)。历史论文正文和原参考文献未在本轮重新审查。

叙述顺序为问题与模板修改、主要比较、改变结论的失败条件、使用方式。核心结果是限定合成条件中的根音改善；六和弦失败和真实录音退步均保留在主要结果旁。没有把通过合成实验的预定规则写成默认模型升级依据。英文采用非人称表达，保留学生项目所需的具体参数、数据集身份和复现路径。

数值依据为冻结结果、重新汇总的图表数据和独立检查。图表已视觉检查；播放器已检查全部九种显示组合、播放和定位。完整代码测试为 252 项通过。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级 | 是否可能属于正常学术表达及原因 | 建议 | 建议修改版本 |
|---|---|---|---|---|---|---|
| 根 README 新小节：“These calibrated, duration-weighted scores cover full synthetic sequences and supported IDMT intervals.” | 比较条件与分母 | 合成覆盖全部片段，IDMT 排除缺标注和不支持的类别；紧接的句子另列两类数据的校准值 | 高 | 是，属于解释结果所必需的信息 | 保留 | 保留原文 |
| 扩展 README 开篇：“Adding seventh templates recovered roots in the controlled triad/seventh sequences, but reduced accuracy on recorded guitar and failed on major-sixth inputs.” | 证据边界 | 四个新主实验源组都有收益；真实数据和六和弦改变适用结论 | 高 | 是，一句交代收益及其边界，未夸大推广 | 保留 | 保留原文 |
| 扩展 README：“Full-duration quality error nevertheless increased from 1.83% to 2.24%; these errors occurred outside the trimmed interiors.” | 局部改善与总体指标 | interior 为零不能抹去边界附近错误；与全时长数值一致 | 高 | 是，保留会改变读者判断的反向结果 | 保留 | 保留原文 |
| 扩展 README：“A useful next question is whether note register or bass evidence, retained before octave folding, can distinguish the competing interpretations.” | 事实与假设 | 尚未实现或验证低音信息方法；句中明确写为后续问题 | 中 | 是，没有声称可解决真实数据退步 | 保留 | 保留原文 |
| protocol_notes：“Raising the root moves that component up twelve semitones; the generator also changes its phase because phase seeds depend on MIDI pitch.” | 操作定义 | 压力测试改变了音区和该分量的相位，不能归因于纯音高移动 | 中 | 是，说明代码实际实施的干预 | 保留 | 保留原文 |
| 根 README 表头的初稿：“Expanded-template accuracy” | 术语一致性 | 图中采用 Pooled 48，应在首次出现处定义并统一名称 | 低 | 原词本身正常，但跨材料名称不统一 | 改写，已落实 | “Pooled 48 accuracy”；前文定义 “This candidate is labelled Pooled 48.” |
| 扩展 README 初稿：“Triad-only interiors stayed correct, so the candidate passed the specified primary acceptance rule.” | 信息增量与规则表述 | 仅这一条件不足以证明全部预定条件通过；检查记录已保存完整规则 | 中 | “passed” 可用于实验记录，但此句推导过窄，也打断结果叙述 | 精简，已落实 | “Triad-only interiors stayed correct.” |
| 根 README 初稿：“On recorded guitar, fewer quality errors coincided with more root errors.” | 范围扩大 | 这组方向只适用于 fast IDMT；GuitarSet 的质量错误也增加 | 高 | 原结构正常，数据集范围必须具体 | 改写，已落实 | “On the fast-IDMT revisit, fewer quality errors coincided with more root errors.” |
| 扩展 README 初稿：“every scored frame selected the wrong root” | 解码条件遗漏 | 六和弦 calibrated 根音错误为 100%，raw 为 99.997984%，不能将全错用于所有解码器 | 高 | 可用于正确限定的结果 | 改写，已落实 | 前置 “With calibrated decoding” |
| protocol_notes 初稿：“Eight-second sequences retain the earlier envelopes and event timing.” | 实验操作定义 | 保留的是生成方式与时长设计，新源组改变衰减参数和时长分配 | 中 | 句子正常，但把生成规则误写成相同样本 | 改写，已落实 | “Eight-second sequences retain the earlier envelope model and event-duration design, with new phases, decay parameters and duration assignments.” |
| 扩展 README 初稿：“three examples fixed before scoring” | 时间证据 | 三例由任务会话在确认运行期间、结果输出前指定，不能称评分开始前固定 | 中 | 事先选择可说明示例用途，但需准确陈述时点 | 改写，已落实 | “These examples were chosen before inspecting the confirmation results.” |

## 三、综合建议

主文只保留会改变方法选择的比较。源文件哈希、完整参数表、全部源组结果和执行记录放在实验文件与审查说明中；未把工程校验写成研究贡献。术语固定为 Triad、Pooled 48、Projection、full-duration、interior、same-root quality error。根 README 净增加 183 个空白分隔词；独立结果说明为 577 词，包括表格、命令和链接。

新增文字讨论本项目的算法、可直接核对的音级关系和实验结果，没有新增领域 overview 论述。根 README 原有 Related work 及其三篇综述引用保持原样；本轮未重新检索或虚称重新核实这些文献。低音/音区方向是待检验问题，仍需新的实验设计和录音来判断。

发现的写作特征不能证明文本由 AI 生成。本审查关注语言质量、数值一致性与结论范围，不给出作者身份或生成概率判断。
