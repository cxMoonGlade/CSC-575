# Preconfirmation review

## 一、整体观察

实际审阅：`protocol.md` 全文、`complement_decode.py`、`complement_study.py`、`complement_data.py`、`time_methods.py`，以及诊断汇总与逐变化记录。未运行或查看新确认集预测。审阅时，新确认集外部输出目录和 `freeze.json` 均不存在。写作按指定的 nature-writing 和 academic-language-audit 执行；沿用 methods、method/experiments、English、generic 的范围。

方法与协议一致：神经事件分数决定路径目标，投影分数变化限制允许的转移；预测函数没有真值或另一通道输入。固定对照、主要联合判据、事件加权、失败条件与总成本均已说明。协议保留了误差集中于两段表演、全部新参考为大和弦及预训练模型接触过母语料的事实。此处讨论本项目的算法与观测，没有新增需要领域综述支持的概括。

53 项核心测试通过，包括穷举最优路径、数值不变性、事件积分与原实现一致性、时间区间对齐，以及约束可能增加切换的反例。此前 strumming comparison 的 17 个冻结源文件与 onset study 的 24 个冻结源文件均保持原哈希。新 12 个表演与已使用的 28 个表演无交集。此项哈希检查覆盖旧冻结记录列出的文件，不代表重新核验了全部旧结果文件。

## 二、逐条定位

位置使用审阅版本的文件行号；以下均为原文片段。

| 具体位置及原文 | 问题类型 | 具体依据及对理解或论证的影响 | 修改优先级：高／中／低 | 是否可能属于正常学术表达及原因 | 建议：保留／核实／精简／改写 | 建议修改版本 |
| --- | --- | --- | --- | --- | --- | --- |
| `protocol.md:9`：“Positive differences retain 264/270, 256/258 and 302/317 correctly matched changes” | 诊断与方法输出的界限 | 这些数值统计局部转移是否获准；全局最优路径仍可能移除获准的转移。`retain` 容易被读作最终输出保留数。数字与诊断表一致。 | 中 | 可以理解为局部筛选的简称，但下一节引入全局路径后需要区分。 | 改写 | “Positive differences permit 264/270, 256/258 and 302/317 correctly matched transitions in the three exposed strata.” |
| `protocol.md:30`：“preserving their values while breaking temporal alignment” | 对照解释的范围 | 固定循环移位改变差分向量与事件的对应，但重复和弦序列可能保留部分相关性；单次移位不保证完全破坏对齐。 | 中 | 常见的简短对照描述；这里的语料具有重复结构，应保留其具体操作含义。 | 改写 | “Shift the M−1 projection difference vectors cyclically by floor((M−1)/2), preserving their values while changing their event assignments. Periodic passages may retain some alignment.” |

## 三、综合建议

冻结前需修复两项实现检查。第一，`time_methods.py:verify_freeze` 读取 `manifest_sha256`，但主冻结文件写入 `confirmation_manifest_sha256`，会导致正式计时拒绝正确的冻结文件。第二，`complement_study.py:run_split` 当前只核对外部输出的音频哈希；应同时核对 `checkpoint_sha256`、`source_sha256`、`adapter_sha256` 与起音阈值，使输入输出记录对应冻结的推断设置。这是可复现性检查，未发现真值进入预测的路径。

其余不需重构。将局部判据的“允许转移”与全局路径的“保留变化”用词分开，并精确描述循环移位。诊断中的严格正号与实现的 `1e-12` 数值容差在已保存诊断行上没有分类差异；绝对判据的前侧平局约定也未改变这些行的分类。主要判据应保持已写明的三项联合要求，并保留正确变化的丢失与新增数，避免只凭切换总数判断成功。

计时和分析程序仍在完成中，最终冻结后还需运行对应检查。本审阅未审查最终报告全文、未重新审读外部论文，也未作新确认结果推断。发现的写作特征不能证明文本由 AI 生成。
