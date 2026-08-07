# MiMoTable 论文中文精读版

论文：MiMoTable: A Multi-scale Spreadsheet Benchmark with Meta Operations for Table Reasoning  
作者：Zheng Li, Yang Du, Mao Zheng, Mingyang Song  
机构：Tencent Hunyuan  
来源：[arXiv](https://arxiv.org/html/2412.11711v2)，[ACL Anthology](https://aclanthology.org/2025.coling-main.173/)

说明：本文档不是逐字翻译版，而是按论文正文结构整理的中文精读/意译版。图、表、公式细节不逐一复刻，只保留理解论文和服务项目讨论所需要的正文信息。

## 1. 这篇论文想解决什么问题

这篇论文关注的是大模型在真实 Excel / spreadsheet 场景下的表格推理能力。

过去已经有很多表格推理 benchmark，比如 WikiTableQuestions、WikiSQL、ToTTo、HiTab、Text2Analysis 等。这些数据集推动了 TableQA、Table2Text、表格编辑、数据分析等任务的发展，也让研究者能比较不同模型的表格理解能力。

但作者认为，已有 benchmark 和真实业务里的 spreadsheet 之间还有明显差距。很多传统数据集里的表格都比较规整，常见特点是：

- 单个表格为主；
- 表头简单，通常是一行或一列；
- 数据结构更接近数据库表；
- 很少出现一个文件多个 sheet；
- 很少出现一个 sheet 里多个表；
- 问题类型相对单一。

真实 Excel 则复杂很多。一个 Excel 文件里可能有多个 sheet；一个 sheet 里可能放多个表；表头可能是多级表头、合并单元格、层级结构；不同 sheet 或不同文件之间还可能存在相似字段和相似数据。用户提出的问题也不只是查一个值，可能同时需要查找、计算、比较、推理、画图或编辑。

因此，作者提出 MiMoTable，希望构造一个更接近真实 spreadsheet 使用场景的 benchmark，用来测试当前大模型是否真的具备处理复杂表格的能力。

一句话概括：

> MiMoTable 是一个面向真实 Excel 场景的多尺度表格推理 benchmark，它不仅关注表格本身复杂不复杂，也关注问题需要哪些基础操作能力。

## 2. MiMoTable 的主要贡献

论文把贡献总结成三点。

第一，作者构建了一个新的 spreadsheet benchmark。这个 benchmark 包含 428 个真实场景 spreadsheet，覆盖中文和英文，表格类型包括简单表头、复杂表头、单 sheet、多 sheet、单文件、多文件、单 sheet 多表等。基于这些 spreadsheet，作者构造了 1,719 个问题-答案样本。

第二，作者提出了用 meta operations 来刻画问题难度的方式。传统 benchmark 通常按任务类型分类，比如 TableQA、Table2Text、Table Manipulation、Advanced Data Analysis。但同样是 TableQA，问题难度可能差很多。MiMoTable 不只看任务大类，而是把问题拆成更底层的操作能力，例如 Lookup、Calculate、Compare、Reasoning 等。

第三，作者用多个大模型做实验，证明 MiMoTable 对当前 LLM 仍然很有挑战，并且验证了 meta operations 作为难度度量标准是有解释力的：数据集难度越高，模型整体表现越差。

## 3. 表格类型和难度设计

论文认为，真实 spreadsheet 的复杂度至少来自四个维度：

1. 表头类型；
2. 一个文件中 sheet 的数量；
3. 一个 sheet 中表格的数量；
4. 输入是否包含多个文件。

表头类型被分为简单表头和复杂表头。简单表头一般是一行或一列；复杂表头则包括多级表头、层级表头、合并单元格等情况。复杂表头比简单表头更难理解，因为模型需要判断不同表头层级之间的关系。

sheet 数量和文件数量也会增加难度。单 sheet、单文件的表格通常比较容易；多 sheet、多文件意味着模型需要在更多上下文中定位目标数据。如果多个 sheet 或多个文件长得很像，模型还需要判断到底哪一个表才是问题真正需要的。

此外，一个 sheet 里多个表也是 hard case。因为很多文本化或 markdown 化处理会把表格区域混在一起，模型很容易搞不清某个表头、某个数值到底属于哪张表。

基于这些维度，论文把表格难度分成三类：

- simple table：通常是单文件、单 sheet、简单表头；
- medium table：可能有复杂表头、多 sheet 或多文件，但还没有达到最复杂情况；
- hard table：通常涉及复杂表头、多 sheet、多文件、或者一个 sheet 内多个表格。

这个分类对我们项目也很重要。因为 Excel RAG 的难点不仅是“问题难”，还包括“表本身是不是难检索、难解析、难压缩”。

## 4. Meta Operations 是什么

Meta operations 是这篇论文最关键的设计之一。

作者认为，仅仅按 TableQA、Table2Text、Table Manipulation、Advanced Data Analysis 这种任务大类划分问题，不足以刻画模型真正需要哪些能力。于是他们提出六类更底层的表格操作：

1. Lookup  
   定位目标信息，例如查找某个产品编号、某个学生成绩、某个字段的值。

2. Edit  
   对表格进行修改、删除、添加、标注等操作，例如把某一列高亮成红色。

3. Calculate  
   数值计算，例如求和、平均值、最大值、计数等。

4. Compare  
   比较多个对象，例如找最高分、最低成本、增长最快的区域。

5. Visualize  
   生成图表，例如画柱状图、折线图、饼图、雷达图等。

6. Reasoning  
   基于表格内容进行推理，答案不一定直接出现在单元格里，例如分析贷款期限、月利息和总利息之间的关系。

这些 operation 可以组合。一道题可能不只是 Lookup，而是 `Lookup + Calculate`；也可能是 `Lookup + Compare + Visualize`。这就是为什么我们在数据集中看到很多“复合问题”：它不是筛选错误，而是 MiMoTable 有意设计的。

论文还给这些操作赋予了不同难度等级：

- Lookup 和 Edit 是等级 1；
- Calculate、Compare、Visualize 是等级 2；
- Reasoning 是等级 3。

然后，作者用问题包含的 meta operations 来计算问题难度。难度分数范围大致在 1 到 4 之间。一个问题如果只需要 Lookup，难度就低；如果同时包含计算、比较、推理，难度就更高。

这个设计的价值在于，它可以跨任务比较问题难度。比如两个数据集都叫 TableQA，但一个主要是简单 Lookup，另一个需要 Compare + Calculate，那它们对模型的要求并不一样。Meta operations 提供了一种更细的解释方式。

## 5. 数据集是怎么构造的

MiMoTable 的数据构造大致分为三步：表格收集、问题生成、答案生成。

### 5.1 表格收集

作者选择 `.xlsx` 作为主要文件格式，因为 Excel 是真实场景中最常见的 spreadsheet 形式。

数据来源是公开互联网资源。中文表格主要来自百度文库，英文表格主要来自 Google 搜索。数据覆盖七个常见领域：

- 建筑；
- 金融；
- 办公；
- 教育；
- 会计；
- 电商；
- 制造。

为了让数据尽量接近真实场景，作者主动收集了不同结构的 spreadsheet，包括简单表头、复杂表头、单 sheet、多 sheet、单文件、多文件、单 sheet 多表等。

对于多文件场景，作者会随机抽取一些独立 spreadsheet，组合成 2 到 5 个文件一组，然后基于这些文件生成问题和答案。

为了保证质量，作者人工清洗了噪音大、乱码、非表格格式明显的文件。同时，他们还对可能涉及隐私的信息进行了匿名化处理，例如人名、联系方式、地址等会被遮盖或重新生成，但表头会保留，因为表头对理解表格语义很重要。

最终，数据集中保留了 428 个高质量 spreadsheet。

### 5.2 问题生成

问题主要由 GPT-4o 生成，再经过模型检查和人工筛选。

生成流程大致是：

1. 先把 spreadsheet 内容抽取成 markdown；
2. 基于表格内容和预设的 meta operations，让 GPT-4o 生成问题；
3. 每个 spreadsheet 一次生成多个问题；
4. 要求问题覆盖不同 meta operation 组合；
5. 对多 sheet 或多文件表格，提示模型生成需要跨 sheet 或跨文件分析的问题；
6. 先小规模生成 50 个样本，人工检查问题质量，再迭代修改 prompt；
7. 生成后再让 GPT-4o 检查问题是否符合表格内容和 meta operation 标注；
8. 最后人工过滤掉不合适的问题。

最终保留了 1,719 个问题。

这些问题覆盖四类传统任务：

- TableQA；
- Table2Text；
- Table Manipulation；
- Advanced Data Analysis。

也就是说，MiMoTable 不是只做问答，它也包括编辑、可视化、数据分析等更接近真实办公场景的任务。

### 5.3 答案生成

答案生成也比较复杂，因为有些任务不是纯文本答案，而是需要生成编辑后的 Excel 文件或图表。

作者使用 GPT-4o 加 Code Interpreter 来生成初始答案。对于计算、画图、编辑这类任务，模型可以直接读取 spreadsheet，生成 Python 代码并执行，从而得到结果文件或图表。

为了保证答案质量，作者做了几层检查：

1. 如果 GPT-4o 生成的代码不能正常执行，就认为该答案不可靠；
2. 对每个问题-表格对做多次推理，选出现次数最多的答案作为候选；
3. 如果多次答案都不一致，该样本可能被视为无效；
4. 邀请有数据分析经验的专家人工标注和校正答案。

论文中提到一共有 10 位专家参与标注，其中中文母语者和英文母语者各占一半。每个答案会被标注两次，标注一致性较高。

最终，MiMoTable 的答案不只包含文本答案，也包含 Excel 文件和图表文件。

## 6. 数据集统计

MiMoTable 总共包含：

- 428 个 spreadsheet；
- 1,719 个 `(spreadsheet, question, answer)` 三元组；
- 中英文两种语言；
- 七个真实应用领域；
- 三档表格难度；
- 六类 meta operations。

从问题难度来看，论文把问题分数分成三个区间：

- `[1, 2)`：311 个，占 18.1%；
- `[2, 3)`：1,150 个，占 66.9%；
- `[3, 4]`：258 个，占 15.0%。

这说明大多数问题不是最简单的纯 Lookup，而是中等复杂度的复合任务。这个现象和我们本地看数据时的感受是一致的：很多问题往往是先查找，再计算、比较或画图。

从 meta operations 分布看，Lookup 出现最多，因为几乎所有表格任务都需要先定位信息。Calculate、Compare、Reasoning 也占了相当比例，说明数据集不是只测简单查值，而是希望覆盖更完整的 spreadsheet reasoning 能力。

## 7. 实验是怎么做的

论文的实验目标有两个：

1. 评估代表性大模型在 MiMoTable 上的表现；
2. 验证 meta operations 是否能作为有效的问题难度标准。

### 7.1 评测模型

作者评测了 16 个模型，包括闭源模型、开源模型和表格专用模型。

闭源模型包括：

- Claude-3.5-Sonnet；
- GPT-4o；
- Gemini-1.5-Pro。

开源模型包括：

- Llama 系列；
- Qwen 系列；
- Mistral；
- Deepseek-Coder；
- Gemma。

表格模型包括：

- TableLlama。

作者也说明，很多表格专用模型要求输入是已知表头的单表，这不适合 MiMoTable 的复杂 spreadsheet 场景，所以不是所有表格模型都能自然接入。

### 7.2 输入方式

论文主要比较了两种 spreadsheet reasoning 方法。

第一种是文本输入方法，也就是把 spreadsheet 内容转成 markdown / text，然后直接喂给模型回答。论文中 GPT-4o-TXT 就属于这种方式。

第二种是代码执行方法，也就是把 spreadsheet 文件交给模型，让模型写 Python 代码，在 Code Interpreter 里执行，再根据执行结果回答。论文中 GPT-4o-CI 就属于这种方式。

这两种方式各有优劣。

文本输入的优点是模型可以直接看到表格内容，适合 Lookup 和 Reasoning，前提是上下文窗口足够。缺点是大表、复杂表、多 sheet 时上下文会很长，而且 markdown 转换可能破坏表格结构。

代码执行的优点是适合严格计算和比较，尤其是简单或中等难度表格。缺点是复杂表格下模型可能先定位错数据，导致写出来的代码也错；如果表头层级、多个相似 sheet、多表区域没有处理好，代码执行也救不了。

### 7.3 评价指标

论文使用 accuracy 作为主要指标。

由于大部分模型输出是自由文本，作者使用 GPT-4o 作为 judge，对比模型预测答案和人工验证过的参考答案。对于少数开放式问题，GPT-4o 会给 0 到 1 之间的分数。

需要注意的是，为了公平比较，主实验排除了 Edit 和 Visualize。原因是很多模型不能稳定生成修改后的 Excel 文件或图表，所以正式准确率比较主要集中在 Lookup、Calculate、Compare、Reasoning 这些文本答案任务上。

## 8. 实验结果和分析

### 8.1 总体表现

Claude-3.5-Sonnet 表现最好，overall accuracy 为 77.4%。GPT-4o-CI 和 GPT-4o-TXT 接近，分别约为 69.2% 和 69.0%。Gemini-1.5-Pro 约为 60.2%。一些开源大模型表现低于闭源模型，小模型表现进一步下降。TableLlama 在这个 benchmark 上表现也不理想。

这个结果说明，即使是很强的大模型，在真实复杂 spreadsheet 上也还没有完全解决问题。尤其是在 hard table 和高难度问题上，准确率明显下降。

### 8.2 文本方法和代码方法的差异

论文中特别比较了 GPT-4o-TXT 和 GPT-4o-CI。

结果大致是：

- 在 simple / medium table 的 Calculate 和 Compare 上，GPT-4o-CI 更有优势；
- 在 hard table、Lookup 和 Reasoning 上，GPT-4o-TXT 反而更好。

这其实很符合直觉。计算和比较任务，如果表格结构比较清楚，代码执行能减少模型心算错误。但 hard table 下，最难的不是算，而是先找对表、找对列、理解复杂表头。一旦定位错了，后续代码计算只会把错误放大。

文本方法在 Lookup 和 Reasoning 上有优势，是因为模型直接看到上下文后，可以做语义理解。但它也依赖上下文长度，遇到很大的 Excel 时并不一定可行。

### 8.3 当前模型的主要短板

论文认为，当前大模型在复杂表格上主要卡在两个地方。

第一是复杂表头。原始 Excel 中层级表头、人类视觉上可能很清楚，但转成 markdown 或纯文本之后，层级关系会变得不直观。模型很难判断某个子列到底属于哪个父级表头。

第二是多个相似表格。多 sheet 或多表场景中，不同表可能字段很像、结构很像，模型必须结合问题语义判断真正需要哪张表。如果只是粗糙地把所有内容塞进去，模型容易混淆。

这两个结论对我们项目非常关键。因为我们做 Excel 知识库时，最容易出错的也正是：

- 相似 Excel 召回；
- 多 sheet 定位；
- 多表区域切分；
- 复杂表头结构保留；
- 小模型上下文压缩。

### 8.4 Meta operations 的有效性

论文还用 WikiSQL、WikiTableQuestions 和 MiMoTable-Simple 做对比，验证 meta operations 是否能解释数据集难度。

虽然 WikiSQL 和 WikiTableQuestions 都属于 TableQA，但模型表现差别很大。传统任务标签很难解释为什么同样是 TableQA，一个数据集明显更难。

作者用 meta operations 重新给数据集打分后发现：

- WikiSQL 难度较低；
- WikiTableQuestions 更难；
- MiMoTable-Simple 更难一些。

随着数据集难度分数上升，模型准确率下降。作者据此认为，meta operations 不只是 MiMoTable 内部的标注方式，也可以作为跨 benchmark 的难度分析工具。

## 9. 相关工作

论文把表格推理相关任务分成几类：

- TableQA：表格问答；
- Table2Text：表格到文本生成；
- Table Manipulation：表格编辑和操作；
- Advanced Data Analysis：高级数据分析。

已有 benchmark 中，TableQA 最多，比如 WikiTableQuestions、WikiSQL、FeTaQA、HybridQA、TATQA 等。Table2Text 代表是 ToTTo。表格编辑相关有 WikiTableEdit 和 SPREADSHEETBENCH。高级数据分析相关有 DAEval、DS-1000、Text2Analysis 等。

作者认为，已有 benchmark 大多只覆盖部分任务或较简单表格。MiMoTable 的不同点在于，它同时覆盖四类任务，并且使用更贴近真实 Excel 的多尺度 spreadsheet。

这里的“多尺度”可以理解成多个层面的复杂性：表头尺度、sheet 尺度、文件尺度、表格区域尺度。

## 10. 结论和局限

论文最后总结说，MiMoTable 是一个面向真实 spreadsheet 场景的多尺度 benchmark，覆盖四类表格推理任务，并提出了 meta operations 作为更细的问题难度划分方式。

实验表明，当前大模型在 MiMoTable 上仍然有明显提升空间。尤其是复杂表头、多 sheet、多文件、多相似表格场景，对模型来说仍然很难。

论文也承认几个局限：

第一，他们没有对模型做监督微调。未来可以通过 SFT 分析不同 meta operation 对模型能力的影响。

第二，除了 TableLlama，其他模型基本使用相同 prompt，没有针对不同模型优化 prompt。这保证了公平性，但也可能没有发挥每个模型的最佳能力。

第三，超参数使用官方默认值，没有针对模型单独调参。

第四，未来还可以发展长上下文表格推理 benchmark，并研究 in-context learning 在表格推理中的作用。

## 11. 对我们 TabRec 项目的启发

MiMoTable 对我们项目最大的意义不是“直接拿来做 RAG benchmark”，而是提供了一个真实 spreadsheet reasoning 的任务集合。

它原本的设定是：

```text
给模型 spreadsheet + 问题 -> 看模型能不能答对
```

而我们的系统设定是：

```text
Excel 知识库里有很多文件 -> 先检索相关表格 -> 再交给 Agent 分析 -> 输出可追溯答案
```

所以我们不能把 MiMoTable 原样当作端到端知识库 benchmark。更合理的用法是拆成两层实验。

第一层是 Oracle 实验：直接给系统正确 Excel 或正确 TableIR，测试 B/C 的 Agent 分析能力。这对应 MiMoTable 原始任务。

第二层是端到端实验：把 Excel 放入知识库，只输入用户问题，先由 A 做检索，再交给 B/C 分析。这是我们在 MiMoTable 基础上补出来的 retrieval 场景。

此外，MiMoTable 的实验结论也能支持我们的产品包装：

1. 直接把 Excel 丢给模型不是万能的。复杂表格下，模型可能定位错表、理解错表头。

2. 代码执行也不是万能的。代码适合算，但前提是找对数据、理解对结构。

3. 表格检索和结构化表征很重要。对企业知识库来说，难点不是“给模型一个表”，而是从很多相似 Excel 中找准表，并用小模型可处理的方式表达表格上下文。

4. Multi-agent 或工具调用的必要性要靠实验验证。MiMoTable 中 Calculate、Compare、Visualize 等任务可以作为验证计算工具、绘图工具是否必要的样本来源。

5. Edit 任务可以先排除。因为我们的知识库应该是只读的，不应该直接修改原始文件。Visualize 可以保留，因为它生成的是新的图表结果，不需要修改知识库中的原文件。

最适合我们对外讲的一句话是：

> MiMoTable 证明真实 Excel 推理本身已经很难；我们的项目进一步面向企业知识库场景，补上“从大量 Excel 中找准相关表格”的检索环节，并通过 Agent 完成计算、比较、总结和可视化。

## 12. 组会可以怎么讲

如果只用 1 分钟讲这篇论文，可以这样说：

MiMoTable 是腾讯混元提出的一个真实 Excel 表格推理 benchmark。它认为传统表格 benchmark 太规整，不能反映真实 spreadsheet 的复杂性，所以收集了 428 个真实 Excel，构造了 1,719 个问题答案样本，覆盖中文英文、七个领域、多 sheet、多文件、复杂表头和多表格场景。它最重要的设计是提出 meta operations，把问题拆成 Lookup、Edit、Calculate、Compare、Visualize、Reasoning 六类基础操作，并用这些操作组合来衡量问题难度。实验发现，即使 Claude-3.5-Sonnet 最好也只有 77.4% accuracy，说明真实 Excel 推理对大模型仍然很难。对我们项目来说，它可以验证“给到正确表后 Agent 会不会分析”，但它本身没有知识库检索，所以我们需要额外补上 RAG 召回实验。

如果只用一句话讲：

> MiMoTable 做的是复杂 Excel 上的大模型表格推理评测；我们做的是在企业 Excel 知识库中先找准表，再用 Agent 完成表格分析。
