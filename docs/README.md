# DP4 — Chord recognition from Audio

下载日期：2026-10-22。用户列出的 10 项资源均已保存：4 项数据集资源、3 项代码/示例资源、3 篇论文全文。GitHub 仓库保存的是下载时默认分支的完整文件快照及 ZIP，具体 commit 见来源清单；不含 Git 历史。

## 数据集

| 资源 | 本地位置 | 已保存内容 |
|---|---|---|
| [Beatles / Isophonics](https://isophonics.net/content/reference-annotations-beatles) | [datasets/beatles](datasets/beatles/) | 官方网页、标注说明、原始 tar.gz 和解压标注；180 首的和弦 LAB，另含结构、节拍、调性与 RDF |
| [Chordify CASD](https://github.com/chordify/CASD) | [datasets/CASD](datasets/CASD/) | 完整仓库，50 个 JAMS，每首歌含 4 位专家的标注 |
| [ChoCo](https://github.com/smashub/choco) | [datasets/choco](datasets/choco/) | 完整仓库，包括 partitions、代码和说明 |
| [ChoCo 官方发布包 v1.0.0](https://github.com/smashub/choco/releases/tag/v1.0.0) | [datasets/choco_release/v1.0.0](datasets/choco_release/v1.0.0/) | 额外下载的统一数据包；jams/ 内有 20,086 个 JAMS，knowledge-graph/ 内有 20,317 个 TTL |
| [Jazz Audio Aligned Harmony / JAAH](https://github.com/MTG/JAAH) | [datasets/JAAH](datasets/JAAH/) | 完整仓库、113 个 JSON 标注、特征、文档及含 113 个 LAB 的 labs.zip |

这些数据资源主要提供标注、特征、元数据和处理代码，没有附带整套歌曲录音。2026-11-07 更正：此前误把题单中的 “I have the audio” 理解为用户已有音频；目前尚未获取 Beatles 录音，Isophonics 链接仅提供标注。Beatles 包中 beat/key 标注各为 179 首，chord/segmentation 标注各为 180 首，保留了官方原始内容。

2026-11-07 补充：[GuitarSet 开发备用数据](datasets/GuitarSet/README.md)已下载，包含 360 个麦克风 WAV 和 360 个配对 JAMS，两个压缩包约 696 MB，均通过官方 MD5 和 ZIP 校验。它是吉他演奏数据，后续结果应与 Beatles 实验分开报告。

## 代码和示例

| 资源 | 本地入口 | 已保存内容 |
|---|---|---|
| [librosa chroma](https://librosa.org/doc/0.11.0/auto_examples/plot_chroma.html) | [离线示例网页](code/librosa_chroma/plot_chroma.html) · [Python](code/librosa_chroma/plot_chroma.py) · [Notebook](code/librosa_chroma/plot_chroma.ipynb) | 网页、7 张示例图、页面资源、Python、Notebook、示例 ZIP 和 RST |
| [Pitch Class CNN](https://github.com/christofw/pitchclass_cnn) | [code/pitchclass_cnn](code/pitchclass_cnn/) | 完整仓库、预训练模型、示例及仓库附带的 4 个 WAV |
| [Chord recognition system](https://github.com/krist311/chords-recognition) | [code/chords-recognition](code/chords-recognition/) | 完整仓库，包括代码、标注、预测和报告等文件 |

用户提供的 librosa `main/auto_examples/plot_chroma.html` 返回 HTTP 404，改为保存官方 0.11.0 文档中的同一示例。离线页的图像、样式和源码下载链接指向本地，其他文档导航仍指向官网。原始网页保存在 `code/librosa_chroma/original.html`。示例没有执行，运行时可能由 librosa 获取示例音频。

`pitchclass_cnn` 的 README 明确说明完整训练数据不在仓库中；目前下载包含作者公开提供的代码、模型与示例，不能据此认定训练脚本可直接运行。下载过程中没有安装依赖或执行仓库代码。

## 论文

| 论文 | 本地 PDF | 保存版本 |
|---|---|---|
| McVicar et al., *Automatic Chord Estimation from Audio: A Review of the State of the Art* (2014) | [PDF](papers/McVicar_et_al_2014_Automatic_Chord_Estimation_from_Audio_A_Review.pdf) | 20 页；公开教学存档中的期刊排版副本；DOI 10.1109/TASLP.2013.2294580 |
| Papadopoulos & Peeters, *Joint Estimation of Chords and Downbeats From an Audio Signal* (2011) | [PDF](papers/Papadopoulos_Peeters_2011_Joint_Estimation_of_Chords_and_Downbeats.pdf) | 17 页（含 HAL 封面）；HAL 作者稿的 Internet Archive 快照；DOI 10.1109/TASL.2010.2045236 |
| Pauwels et al., *20 Years of Automatic Chord Recognition from Audio* (2019) | [PDF](papers/Pauwels_et_al_2019_20_Years_of_Automatic_Chord_Recognition_from_Audio.pdf) | 10 页；ISMIR 官方会议论文；DOI 10.5281/zenodo.3527739 |

第二篇在用户清单中标为 2010；期刊卷期 19(1):138–152 的正式出版年份为 2011，BibTeX 与文件名使用 2011。三篇论文均检查了 PDF 文件头、可解析性、标题、作者和实际页数；这里只完成检索与身份核对，没有进行方法、定理或实验的实质审读。

## 来源与校验

- [下载总清单](download_manifest.json)：10 项请求资源与完成状态。
- [仓库及 ChoCo 发布包来源](repos_sources.json)：原始 URL、分支、commit、文件数量和范围说明。
- [Beatles 来源](datasets/beatles/sources.json)。
- [librosa 来源](code/librosa_chroma/sources.json)：原始下载与离线改写文件的校验值分别记录。
- [论文来源与版本](papers/sources.json)及 [BibTeX](papers/references.bib)。
- [SHA-256 校验清单](CHECKSUMS.sha256)：下载归档、论文和网页相关文件。
- [archives/](archives/)：5 个 GitHub 仓库 ZIP 和 ChoCo 发布包 ZIP。Beatles 原始包位于 `datasets/beatles/`。

原始压缩包与解压内容均保留，因此 ChoCo 仓库及其统一发布包会占用多份存储。下载和解压完整性已检查；这不代表代码依赖或训练流程已通过运行验证。
