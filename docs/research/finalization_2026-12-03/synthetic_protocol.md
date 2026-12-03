# Proposed controlled synthetic study

This protocol follows the current README and the reviewed implementation of 3 December 2026. The design, manifest, configuration and source hashes are frozen before development results are collected. Writing route: manuscript / research / methods / English / generic course report. Experimental-design, nature-writing and academic-language-audit were applied.

The experiment tests how an added minor seventh changes same-root quality scores and complete chord decisions as third strength decreases. The treatment factors are third amplitude {1, 0.5, 0.25} and seventh amplitude {0, 1}; major and minor references occur within each sequence. Root and fifth amplitudes remain 1. Results describe this finite synthetic design.

Six source banks use seeds 2026120300–2026120305: the first two are development and the other four confirmation. All derivatives of a bank remain in its split. Each bank spans 12 tonic pitch classes, root-register bases {36, 48, 60}, and two timbres: a sinusoid or six sinusoidal partials weighted by 1/h. The full design contains 2,592 eight-second sequences: 864 development and 1,728 confirmation. Frames and derived variants are not independent replicates.

Each sequence has root offsets [0, 0, 5, 5, 7, 7, 0, 0] and qualities [major, minor, minor, major, major, minor, minor, major]. Use MIDI root = register base + tonic + offset, with modulo 12 applied only to labels. This fixes four same-root quality changes and three root changes. Independently for each bank/tonic/register, a seeded draw assigns two of the four major events and two of the four minor events duration 0.5 s; the others last 1.5 s. Both qualities therefore occupy four seconds. The duration assignment is shared by both timbres and every treatment variant. Duration effects are not a separate causal target.

Generate each event component deterministically and retain exactly the same waveform across its third/seventh variants. Phases, onsets, duration, envelope and all retained components must be identical within a pair. Normalize each enveloped note component to unit whole-note RMS before applying its coefficient; this defines amplitude as whole-note RMS strength. Apply the fixed gain 0.05 to every mixture and write floating-point WAV. The envelope is exp(-t/tau), multiplied by squared-sine ramps from zero to one during the 10 ms attack and from one to zero during the 30 ms release. Each bank draws tau once from Uniform(0.7, 1.3) s using NumPy SeedSequence([bank_seed, 3]). Phase seeds are [bank_seed, MIDI note, event index, 2]; duration seeds are [bank_seed, tonic, register, 1]. The six decay constants in bank order are 1.272704, 0.887394, 0.799849, 0.706182, 0.768829 and 0.970312 s. Exact values are reproducible from the frozen source and package versions. Known tuning is fixed at zero for all three primary front ends. Fundamental MIDI pitches remain within the existing 36–95 band; higher partials excluded by that band are an expected register-dependent property of the fixed front ends.

Sparse ideal vectors use the requested root, third, fifth and seventh coefficients. Their correct-minus-opposite-quality margin is alpha / (sqrt(3) sqrt(2 + alpha^2 + beta^2)). Record all maximizers within absolute tolerance 1e-12, deterministic single-label errors and reference membership in the maximizing set separately. Cm7 ties with its relative major whenever root and seventh strengths are equal. Ideal piecewise-constant sequences are an algebraic control; enveloped harmonic audio need not produce those sparse feature vectors.

Extract Long STFT, projection and NNLS features once per audio sequence. Compare raw predictions, the existing shared penalty 4, and a separately calibrated penalty for each representation. Select by duration-weighted development chord accuracy from {0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64}; choose the smallest penalty among tied scores under a fixed documented tolerance. Save the selections and development provenance before confirmation scoring. No method or penalty revision may use confirmation results.

Report full-duration chord errors, other-root errors, predicted N and correct-root quality errors separately. Report same-root correct-minus-opposite margins by reference quality, third level, seventh presence, timbre and register. Pair each seventh-present result with the corresponding seventh-absent result before averaging. The interior region trims 8192/(2 × 22050) + 0.03 = 0.215760 s from each end of every reference event. Score this region by exact overlap of midpoint frame cells with the trimmed intervals; retain 4.547846 s per sequence, equally divided between major and minor. Report interior and full-duration results separately.

For quality-change detection, reference events require an unchanged root and changed major/minor quality. A predicted event matches only if its before/after labels equal the corresponding reference labels and its time is within 100 ms. Use one-to-one maximum-cardinality matching, then minimum timing error. Report matched/reference events (recall), matched/predicted same-root quality events (precision), misses, and unmatched predicted quality events per minute. This stricter label-aware metric must be distinguished from the existing label-agnostic chord-boundary F1.

The main figures should show paired margin and error curves against third strength, split by major/minor and sine/harmonic input, with register detail retained in CSV. A player should expose the same audio under raw/shared/calibrated predictions. Retain example tracks for the preselected bank 2, tonic C, register base 48 across all treatments and methods. If a particular result is chosen for discussion after scoring, identify it as an illustration. Preserve configuration, source hashes, split membership and per-sequence results. Whole-clip gain rescaling is an implementation check.

The audio totals 20,736 seconds (345.6 minutes), about 1.83 GB as mono 22,050 Hz float32 samples. Generated waves can remain local with a reproducible manifest and selected embedded demo clips. Record synthesis, feature extraction and decoding costs separately, including cache construction; do not turn cached decoder sweeps into a full-inference runtime claim. Report descriptive finite-grid results without frame-level p-values or confidence intervals. Real-guitar transfer remains untested by this synthetic confirmation.

## 一、整体观察

核对了 README、当前模板/解码器、三类前端、合成实现和边界评分，以及 experimental-design 的因子和分组指导。以上是运行前方案，不含确认集结果。15 项定向测试已通过；另用一条开发条件做了临时提取检查，四种表示的 345 帧时间网格一致。主要修正是打散固定事件位置与长短时值的联系，明确整音 RMS 与理想激活的区别，并将源 bank 作为开发/确认分组。没有新增领域综述论断，因此未重复外部文献检索。

## 二、逐条定位

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
|---|---|---|---|---|---|---|
| 初始方案固定八个时值 | 时值与事件位置耦合 | 总 major/minor 时长平衡仍不能消除位置关联 | 中 | 固定配对本身合理，但可改善控制 | 改写 | 每 bank/tonic/register 内按质量平衡地随机分配短长时值。 |
| “unit-RMS after envelope” | 因子定义 | 表示整音 RMS，不能直接当作每帧稀疏理想激活 | 高 | 是，定义明确时合法 | 保留 | 明确 whole-note RMS；理想向量单独作为代数参照。 |
| “independent confirmation” | 推广范围 | 相位、包络源变体独立分组，不等于真实吉他或帧级独立重复 | 高 | held-out waveform confirmation 正常 | 改写 | 明确 source-bank split 与 finite synthetic design；不报告帧级显著性。 |
| “false switches and missed changes” | 指标定义 | 通用边界匹配不检查和弦根音、质量方向 | 中 | 概括正常，但需要明确可计算对象 | 改写 | 仅同根质量变化，前后标签匹配，100 ms 内一对一匹配。 |

## 三、综合建议

实现已通过审查，可冻结后运行。冻结材料保存包络参数、随机时值规则、根音 MIDI 构造、校准平分容差和质量变化匹配规则。选择核验会根据开发集候选表重算最优惩罚；确认阶段启动后不得改变选择文件。保留已有模板次序，并单列并列最优，避免把选边解释为声学机制。没有需要新增实验后才能决定的设计项。上述语言检查不能证明文本由 AI 生成。
