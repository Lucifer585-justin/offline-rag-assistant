# Offline RAG Assistant V1.1

面向个人电脑的离线文档问答工具。支持 PDF、Markdown 和纯文本。模型、文档和索引保存在本机。Windows 上可在启动 Ollama 后运行 start-local.cmd，访问 http://127.0.0.1:5030 。默认使用 bge-m3 和 qwen2.5-coder:7b。

### V1.1 上下文与显存

日常使用建议保留 **自动合并同页片段**。升级后重启本地服务并刷新网页即可，沿用已有知识库和依赖。

| 对话页“上下文”选项 | 接口值 | 作用 |
| --- | --- | --- |
| 自动合并同页片段 | `auto` | 默认。按原排序合并相邻或重叠的同页证据，沿用配置的窗口 |
| 原始片段 | `off` | 保留原分段和窗口，便于对照 |
| 节省显存 | `compact` | 合并后对符合条件的短请求使用 4096。只建议显存紧张且连续短问时开启 |

[合并规则](resource_policy.py)在证据检查后执行。逐字核对原页和位置，跳过存在间隔、顺序颠倒、子问题、特定辅助标记或表格分隔符的情况。只有保留已选证据、保留相同历史且估算输入更短时才使用结果。来源编号与页内范围同步更新。节省显存仅对配置窗口大于 4096 的 qwen2.5-coder:7b 启用。按 UTF-8 字节和消息开销保守估计整段输入，包含历史，并至少预留 1200 个输出 token。长请求或其他模型沿用原窗口。窗口变化可能触发模型重新加载。

- `POST /api/chat` 新增可选参数 `resource_mode`。使用检索片段生成时，`X-Ctx.resources` 提供模式、请求窗口、选择原因、合并数、去重字符数和估算减少的输入量。直接摘录和拒答可无该字段。修正 `total_tokens` 重复计入上下文的问题。
- `review=true` 时，NDJSON 末行可附带 `metrics` 中的首字毫秒数、Ollama 预填与生成 token 数。普通文本客户端不需要改动。
- 小库的短页如果存在明确的俗名或重要材料原句，在满足向量阈值和主体唯一等条件时可以复核原句，减少误拒。评测新增片段边界和姓名分隔符复核提示，保留旧评分。

#### V1.0 同机复跑 → V1.1 默认模式

| 题集 | 可答 / 无答案 | 返回标注 | 要点 | 引用覆盖 | 联合 | 误拒 | 正确拒答 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| window 新文档 | 40 / 10 | 39→39 | 32→32 | 37→37 | 30→30 | 1→1 | 10→10 |
| efficiency 开发 | 40 / 10 | 39→40 | 34→34 | 38→40 | 32→34 | 0→0 | 10→10 |
| verify 回归 | 40 / 10 | 39→39 | 36→36 | 39→39 | 35→35 | 0→0 | 10→10 |
| reading 短文开发 | 6 / 6 | 5→6 | 5→6 | 5→6 | 5→6 | 1→0 | 6→6 |
| regression 英文 PDF | 28 / 12 | 28→28 | 28→28 | 25→25 | 25→25 | 0→0 | 12→12 |

共 202 对。联合要求答案要点与正文引用同时通过。冻结后首次评测的 window 组来自 CMRC 2018 开发集筛选排序后第 530 至 549 项（从零计），另从未入库文章抽取 10 道题。新文档成绩持平。其余组参加过开发或分析。20 道题触发合并，预填 token 中位数 890→862，整轮用时中位数 554.5→549.5 ms。此次真实文档主要省去重复的来源标签，尚无整体加速的证据。

在 RTX 5060 Laptop 8 GB 和本机 Ollama 上，固定重叠片段的 35 轮对照中，窗口 8192→4096，模型驻留显存估计 4555.3→4432.3 MiB。每次切换首轮约 5.6 秒。另将 window 同一批 50 题按原始、节省、自动顺序各跑一次，累计请求耗时分别为 20.65、101.14、21.90 秒。节省模式在组内切换 13 次。三种模式联合均为 30/40，正确拒答均为 10/10。复跑不增加独立样本数。耗时受硬件、缓存和负载影响。

复现需要本地 Ollama、上述模型与 bge-m3。第一条使用合成检索结果和真实模型生成。其余命令读取原版 cmrc2018_dev.json，脚本会校验文件指纹。每次使用新的输出文件名。

    python -X utf8 -B scripts/eval_resources.py cost.jsonl
    python -X utf8 -B scripts/eval_holdout.py window cmrc2018_dev.json window-off.jsonl --repeat --resource-mode off
    python -X utf8 -B scripts/eval_holdout.py window cmrc2018_dev.json window-compact.jsonl --repeat --resource-mode compact
    python -X utf8 -B scripts/eval_holdout.py window cmrc2018_dev.json window-auto.jsonl --repeat --resource-mode auto

### V1.0 引用与答案复核

- 聊天页的“逐句核对”会自动展开缺引用、编号越界、疑似错引和部分冲突。原句旁的“定位”跳转到本轮片段内的具体句子。若正文变化，页面提示重新提问。仅本次响应返回这些提示，历史消息不重新生成核对结果。
- [原句复核](answer_review.py)只使用本轮送入上下文的片段。漏引或疑似错引时，有唯一相同原句才另外展示候选，不改写模型正文、会话记录或得分。局部匹配只供对照。文字相同仍需核对上下文和否定条件。
- 开启证据检查后，部分中文单问可直接摘录同时明确主体和“俗名”或“重要材料”关系的原句。找不到明确关系或存在歧义时提示证据不足。部分里程、地区称谓和价格冲突也可逐句对照。只覆盖有限的简短中文句式，长句、断句、跨段指代、同义改写及检索遗漏可能导致误拒或漏判。
- 接口兼容原有纯文本。请求 review=true 时，NDJSON 最后一行的 checks 可含 locations，每项有来源序号 n、页内字符区间 start/end 及 text。冲突对照的 comparison 独立于正式引用。普通拒答仍可能返回纯文本。无需安装新依赖或重建索引。

可在空白测试库分别导入工艺.txt“桦木用于制造家具。桦木是制作滑板的重要原材料。本记录供资料核对使用。”和村志.txt“沙桃俗名为甜桃。沙桃俗名为山桃。本记录供资料核对使用。”，再问“桦木是制作什么的重要材料？”和“沙桃有哪些俗名？”。检索到完整材料时，前者应定位滑板，后者应说明不唯一并展示两条原句。

#### V0.9 同机复跑 → V1.0

| 题集 | 可答 / 无答案 | 返回标注 | 要点 | 引用覆盖 | 联合 | 误拒 | 正确拒答 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 新文档保留 | 40 / 10 | 39→39 | 36→36 | 39→39 | 35→35 | 0→0 | 10→10 |
| 原保留回归 | 40 / 10 | 40→40 | 35→36 | 40→40 | 35→36 | 0→0 | 10→10 |
| 原句专项 | 6 / 6 | 5→5 | 4→5 | 5→5 | 4→5 | 1→1 | 1→6 |
| 英文回归 | 28 / 12 | 28→28 | 28→28 | 25→25 | 25→25 | 0→0 | 12→12 |

11 组共 346 对。新文档选自冻结 CMRC 2018 开发集排序后的第 350 至 369 项（从零计），额外 10 题来自未放入测试库的文章。未见总体提升。其余 10 组为开发或回归，标题对照与匿名组题目重叠。原句专项为合成材料，拒答按统一格式计，旧版部分回答已表达不确定或列举不同结果。旧版原保留第 35 题本轮复跑自带引用，历史漏引单独回放。固定种子仍存在波动。

[诊断脚本](scripts/answer_diagnostics.py)分别记录原文锚点未覆盖、缺引用、编号越界、引用对象待核、要点待核、格式或同义及单位待核。返回标注要求完整覆盖预设上下文，片段边界会造成误判。要点和引用同时过关才算联合通过。诊断只供抽查，不改原分，也不验证全文蕴含。

    python -X utf8 -B scripts/eval_holdout.py reading . reading10.jsonl --repeat
    python -X utf8 -B scripts/eval_holdout.py audit cmrc2018_dev.json audit10.jsonl --repeat
    python -X utf8 -B scripts/eval_holdout.py verify cmrc2018_dev.json verify10.jsonl --repeat

比较旧版时用本版脚本，指定 --root 指向旧工程并改用新输出文件。已公开的保留题只适合回归。下文历史数据保留原评分。

### V0.9 回答前核对适用范围

- 对部分中文单问，[范围核对](scope_evidence.py)在生成前核对三类证据。线路与路段长度须能定位到所问对象，区域称谓须与对象在同一句中对应，设备价格须同时匹配型号、年份和价格类别。型号识别支持单字母带连字符的写法。
- 条件明确且取值唯一时直接回答并附来源编号，缺少依据或存在多个取值时说明原因。聊天页显示核对类别，接口沿用 X-Evidence，X-Ctx.scope 可能为 length、region、price 或空值。复合问题只逐项拦截缺口，全部通过后仍走生成流程。
- 例如导入“云岚铁路全长218公里，其中南段长76公里。青屿高速东段全长31公里，西段全长46公里。”，问“云岚铁路全长多少公里？”应得到 218 公里与引用。问“青屿高速全长多少公里？”应说明缺少全长。
- 检查只覆盖检索后进入上下文的片段。未召回的冲突、跨页关系、隐含主体、单位换算、别称和复杂时间条件仍可能漏判或误拒。未识别的问法保持原流程。关闭证据检查时也会关闭本功能。无新增依赖，无需重建索引。

#### V0.8 同机复跑 → V0.9

联合通过要求命中答案要点且正文引用覆盖标注来源。返回标注来源、要点、联合和误拒均只计可答题。下表保留原评分。

| 题集 | 可答 / 无答案 | 返回标注来源 | 要点 | 联合 | 误拒 | 正确拒答 | 问答中位 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 范围专项 | 8 / 12 | 8→8 | 8→8 | 8→8 | 0→0 | 5→12 | 333→86 |
| 新增保留 | 40 / 10 | 40→40 | 35→35 | 34→34 | 0→0 | 10→10 | 498.5→483 |
| 首批复测 | 40 / 10 | 38→38 | 33→33 | 31→31 | 2→2 | 10→10 | 471.5→409 |
| 中文回归 | 20 / 5 | 18→18 | 17→17 | 17→17 | 2→2 | 5→5 | 382→367 |
| 标题对照 | 20 / 5 | 20→20 | 19→19 | 19→19 | 0→0 | 5→5 | 410→401 |
| 干扰测试 | 6 / 10 | 6→6 | 6→6 | 6→6 | 0→0 | 10→10 | 185→94 |
| 中文开发 | 6 / 2 | 6→6 | 4→4 | 4→4 | 0→0 | 2→2 | 532.5→540 |
| 中文扩展回归 | 40 / 10 | 37→37 | 33→35 | 33→35 | 3→3 | 10→10 | 381.5→376 |
| 英文回归 | 28 / 12 | 28→28 | 28→28 | 25→25 | 0→0 | 12→12 | 264→267 |

范围专项是开发用的合成题。中文扩展回归为 V0.8 已揭晓的 20 篇文档。标题对照与中文回归使用相同问题。首批复测最初揭示一例时间误判，修正后整组重测。其余已测 184 题及子问题均未触发改动，沿用同轮实测。新增保留为最终冻结后首次揭晓的另 20 篇 CMRC 2018 文档，抽样方法和局限同下。单轮结果不能外推到全部模型与文档。

另作复核时，将 DEV_208_QUERY_2 改判为无答案，标注值与旧回答均为不同路段的里程。对 CMRC 参考词与回答统一进行 NFKC 归一化。中文扩展回归联合通过 34→36/39，正确拒答 10→11/11。原 JSONL 中 ok 保留原评分，normalized_ok 为仅进行字符归一化的结果。

按下文准备本机模型和数据。比较旧版时仍使用本版脚本并附加 --root 和旧工程目录，另指定输出文件。每次运行使用独立临时库。

    python -X utf8 -B scripts/eval_holdout.py scope . scope09.jsonl --repeat
    python -X utf8 -B scripts/eval_holdout.py unseen cmrc2018_dev.json unseen09.jsonl --repeat
    python -X utf8 -B scripts/eval_holdout.py audit cmrc2018_dev.json audit09.jsonl --repeat

### V0.8 主体核对、文件名检索与查询加速

- 中文单问时，若唯一候选已过语义阈值、向量和关键词均领先、与下一候选相差至少 0.08，且开篇同时出现完整主体和对应字段，可保留原本因单段分数接近阈值而被过滤的片段。规则仅覆盖部分家境、幼年阅读、作者、连载和负责人问法。全局最低相似度保持 0.55。
- 询问作者或连载期时，可用 TXT、Markdown 的完整文件名匹配书名。要求唯一标题和开篇正文依据，带明确署名的部分小说可直接提取作者。文件名可能有误，建议以准确标题命名并核对正文。默认策略下标题路径可独立于普通分数门槛生效，显式传入 min_score 或把全局阈值设在 0.55 以上会停用标题路径。
- 对包含设备型号和年份的具体数值问题，在含中文年份的资料里检查同一分句。表格、跨句条件、复杂多型号和简称可能误拒。主体规则和逐句面板都无法保证完整语义正确。
- BM25 建库时生成内存倒排索引。每个知识库在内存中按查询摘要缓存最近 64 批向量，重载索引即清空。每次重新检索和核对，聊天记录仍按原有机制保存。设置 `RAG_QUERY_CACHE=0` 可关闭向量缓存，上限 256。无需重建已有知识库。
- 聊天页显示本次检索时间和缓存命中情况。`X-Ctx` 的 search_ms 为检索耗时，rerank.cache_hit、rerank.support 分别记录是否复用查询向量及主体或文件名匹配。

#### 同机对照

每格为 V0.7 本轮复跑 → V0.8。联合通过要求答案要点命中，且正文引用覆盖全部标注。耗时单位为毫秒。复查只重复检索，不重新生成回答。

| 题集 | 可答 | 联合通过 | 误拒 | 无答案正确拒答 | 整次问答中位 | 重复检索中位 |
|---|---:|---|---|---|---|---|
| 中文旧题 | 20 | 15→17 | 4→2 | 5→5 /5 | 371→382 | 33.95→0.19 |
| 同题改用原始标题作文件名 | 20 | 15→19 | 4→0 | 5→5 /5 | 373→404 | 35.9→0.21 |
| 合成干扰 | 6 | 3→6 | 3→0 | 9→10 /10 | 256.5→171 | 36.72→0.22 |
| 新增中文保留 | 40 | 33→33 | 3→3 | 10→10 /10 | 448.5→376 | 43.63→0.21 |
| 英文 PDF 回归 | 28 | 25→25 | 0→0 | 12→12 /12 | 317.5→296.5 | 71.84→1.18 |

中文旧题、标题对照和合成干扰题参与调试。两组旧题共享正文，不能当作独立题合并。新保留组按下述 CMRC 2018 数据的相同规则另选 20 篇，短答案与简单负例有局限。模型可能接触过公开语料。单轮请求受模型加载、温度与缓存影响，整次耗时没有稳定下降。旧版首题模型加载用时约 6.63 秒，新版首题为热启动，不据此比较冷启动。

按下文准备 Ollama 与数据。在项目根目录运行以下命令，各次输出使用新路径。可替换为 holdout、titled、dev 或 regression，后者的输入为已有公开 PDF 目录。challenge 为内置合成题，输入位置填点号。比较旧版时使用本版评测脚本，另加 `--root <旧项目目录>`，按顺序运行以减少相互影响。

```text
python -X utf8 -B scripts/eval_holdout.py fresh cmrc2018_dev.json fresh08.jsonl --repeat
python -X utf8 -B scripts/eval_holdout.py challenge . challenge08.jsonl --repeat
```

以下各版本保留当时的历史数据。

### V0.7 逐句核对与合同条款定位

回答结束后，在聊天页展开本轮核对面板，可以按句检查引用编号、返回原文并查看高亮。对于缺少引用、编号越界，或数字、单位、主体、否定和条件可能不一致的句子，面板会提示风险。规则无法验证完整语义，改写、多来源和自动取值仍需阅读原文。系统不自动补引用。部分英文授权和独家销售条款支持按主体提取，复杂交叉条款仍有混淆风险。无需重建索引。

`POST /api/chat` 默认保留原有响应。请求体增加 `"review": true` 后返回 NDJSON 流，供前端显示核对结果。历史对话不追补逐句核对。

#### 同题对照与复现

本机使用 bge-m3、qwen2.5-coder:7b、Top 3、关闭神经重排，评测固定 seed 700。表内先列 V0.6 本轮复跑，再列 V0.7。证据覆盖指返回给用户的来源包含全部标注片段。联合通过要求命中答案要点，且正文引用覆盖全部标注片段。两者都无法单独证明答案正确。

| 题集 | 证据覆盖 | 要点命中 | 联合通过 | 误拒 | 无答案正确拒答 | 请求中位数 ms |
|---|---|---|---|---|---|---|
| 10 篇中文保留样本 | 16→16 /20 | 14→15 /20 | 5→15 /20 | 4→4 | 5→5 /5 | 459→1503 |
| 3 篇中文开发样本 | 6→6 /6 | 4→4 /6 | 1→4 /6 | 0→0 | 2→2 /2 | 814.5→720 |
| 8 份英文 PDF 回归 | 28→28 /28 | 26→28 /28 | 15→25 /28 | 1→0 | 12→12 /12 | 1089→432.5 |

中文样本从 [CMRC 2018](https://github.com/ymcui/cmrc2018) 的公开开发集按文章分组抽取，选取标注一致、原文唯一的短答案，另以未入库文章的题目构造简单负例。保留样本仅对本轮调试隔离，不能排除模型见过公开语料。要点多命中的一题只涉及引号差异。英文回归和中文开发题参与调试。单次运行受缓存影响，耗时不含建库。下文 V0.6 数字保留历史口径。

安装项目依赖、启动 Ollama 并准备本地模型后，在项目根目录运行。输入为原始 [cmrc2018_dev.json](https://raw.githubusercontent.com/ymcui/cmrc2018/master/squad-style-data/cmrc2018_dev.json) 或已有的公开 PDF 目录。输出路径须不存在。对照老版本时在同一脚本后追加 `--root <旧项目目录>`，另选输出名。

```text
python -X utf8 -B scripts/eval_holdout.py dev cmrc2018_dev.json dev.jsonl
python -X utf8 -B scripts/eval_holdout.py holdout cmrc2018_dev.json holdout.jsonl
python -X utf8 -B scripts/eval_holdout.py regression public regression.jsonl
```

CMRC 2018 由 Cui 等发布，见 EMNLP 2019《A Span-Extraction Dataset for Chinese Machine Reading Comprehension》，遵循 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。源码包不含数据集、权重或用户知识库。

### V0.6 中英检索、表格取值和答案复核

用中文提问时，如果知识库含英文片段，系统会识别部分财报、论文和合同术语，把原问题与英文检索词一起交给本地向量模型，结合 BM25、原文术语和文档范围选段。可通过环境变量 `RAG_BILINGUAL=0` 关闭。未匹配词表、中文证据优先或跨语言路径缺少候选时沿用原检索。启用此路径不需要重建索引，也不需要安装翻译模型。神经重排仍默认关闭。

聊天页的“表格取值”表示系统按单一指标、年份和期间从已解析的行中直接取数，未调用生成模型。支持下文所述英文季度表和部分 Markdown、制表符分隔的年度表（如“指标 | 2025年 | 2024年”）。原始引用区间仍指向清洗后的原文。匹配到对应指标但没有指定期间、或同一指标出现不同结果时，默认提示证据不足。英文正文的美元 million、billion 表达在生成前换算到亿美元。其它币种、复杂单位、扫描件、跨页表格和多主体条款仍需人工核对。旧版索引若已丢失换行、年份等内容，需要重新索引相应文件。

#### 本机评测

采用 bge-m3、qwen2.5-coder:7b、Top 3 和默认关闭的重排。原有 30 道中文提问加 10 道补充题，来自相同的 8 份英文 PDF，全部参与过开发。两版语料指纹一致，每题创建独立会话。

| 检查项 | V0.5 | V0.6 |
|---|---:|---:|
| 原 30 题，检索层找齐标注片段 | 8 / 21 | 21 / 21 |
| 原 30 题，检索层拒答无答案题 | 6 / 9 | 9 / 9 |
| 合计 40 题，最终答案通过要点检查 | 12 / 28 | 26 / 28 |
| 通过要点且返回片段覆盖全部标注 | 9 / 28 | 26 / 28 |
| 通过要点且正文引用编号覆盖全部标注 | 3 / 28 | 14 / 28 |
| 最终拒答无答案题 | 12 / 12 | 12 / 12 |

检索报告按原始片段和生成前检查计算，未做聊天时的同页补全。补充 10 题的检索层找齐 6 / 7，拦截 2 / 3。聊天层补齐了亏损行对应的年份，也拦截了表中缺失的季度。教材开发集和测试集的检索结果分别保持在 87 / 94 和 38 / 46，负题拦截为 40 / 40、19 / 20。另有四领域干扰测试找齐 12 / 12，拦截 8 / 8。

要点规则只检查部分数字、单位或关键表述，存在误判和漏判。引用检查对照文件、页码、字符范围内的原文及正文编号，不能证明每个结论都成立。公开题 public-21 涉及两个主体，新版混入另一方的销售范围，public-26 虽然检索到了授权条款，生成模型仍拒答。样本有限，数值不代表新文档上的准确率，模型生成也可能波动。

运行下面的命令可在临时目录重新建库并调用本地聊天接口，输出 JSONL、JSON 和独立 HTML。确认本地 Ollama 已运行，8 份公开 PDF 的文件名和校验值与清单一致，输出目录尚不存在。可加 `--baseline 上次的answers.jsonl` 对照同一语料与题序下的旧结果，脚本仅检查题目与顺序。评分文件 `data/eval/answer_keys.json` 仅供评测脚本使用。

```powershell
python -X utf8 scripts/eval_answers.py --docs 'D:\Codex插件\Offline-RAG\public' --out .\reports\answers-v06
python -X utf8 -m unittest discover -s tests
```

### V0.5 本地神经重排与跨领域评测（历史结果）

输入框上方可按需勾选“本地重排序”。单问先按原规则判定是否有候选，然后在融合排名前 8 名中挑选达到门槛的片段，交给 BGE 交叉编码器打分。复合问题的每一问分别选取至多 8 段，优先保留各问的首选证据。默认返回 3 段，最后仍需通过证据检查。候选不足或 K 大于 8 时跳过重排。网页会显示执行情况和耗时。模型加载或推理失败时保留原排序，评测脚本则报错停止。

默认关闭重排。以下结果来自同一索引、同一题集和同一阈值的两轮检索，唯一切换项为重排。记录 Top 3 找齐全部标注证据的正题数，按文件、页码和片段定位。负题拦截数在两轮中相同。测试未计入答案生成，不能据此推断最终回答正确率。

| 题集 | 关闭重排 | 开启重排 | 无答案题拦截 |
|---|---:|---:|---:|
| 教材开发集 | 87 / 94 | 83 / 94 | 40 / 40 |
| 教材测试集 | 38 / 46 | 39 / 46 | 19 / 20 |
| 公开英文 PDF，中文提问 | 8 / 21 | 9 / 21 | 6 / 9 |

本机教材测试集检索和检查耗时中位数由 64 ms 增至 882 ms，公开文档独立复测由 62 ms 增至 656 ms。CPU 量化模型在教材测试中首次预热约 2.2 秒，Python 进程工作集从约 59 MiB 增至 628 MiB。ONNX 使用 CPU，Ollama 仍可能使用 GPU。重排无法补回未召回的证据。公开材料里存在术语跨语言匹配失败，以及回购总额被当作足以回答佣金问题等误放行。每类仅 10 道自建题，同主题题目相关，结果仅用于发现问题。

新版 PDF 清洗保留独占一行的年份和金额，可能保留少量页码。现有索引保持不变，旧 PDF 若需要新的清洗结果须重新索引。教材评测沿用旧索引快照，公开文档使用新索引。英文年份仅做片段检查，多年并列的财务表格仍需核对列名、单位与期间。

#### 聊天时的财务表格处理

聊天在检索之后增加了专门的表格读取步骤。它只识别文本层中以英文季度和 Full Year 为两组表头、年份依次重复、每行四个数值且有点线分隔的表格。明确单年单问时，命中表格的一整行即可在同页补齐不超过 2000 字符的连续行，引用区间相应扩大。简单年度问题默认取全年，明确季度的问题取相应季度，保留原文供核对。检索评测不含这一步。跨页、合并表头、隐含比较、单位例外和不同版式仍需查原文。

#### 配置重排与复现实验

- 本机通过 `start-local.cmd` 启动时自动查找同盘的 `Codex插件\Offline-RAG\bge-reranker-base`。也可用环境变量 `RAG_RERANK_DIR` 指定，未指定时直接运行 Python 默认使用项目内的 `models/bge-reranker-base`。设置 `RAG_RERANK=1` 可默认开启。聊天接口以布尔字段 `rerank` 覆盖单次请求。
- 源码包不包含权重。复现实验可安装 `python -m pip install onnxruntime==1.31.1 tokenizers==0.22.2`（本机 Python 3.14），从 [Xenova/bge-reranker-base 固定版本](https://huggingface.co/Xenova/bge-reranker-base/tree/280bcc27a84e0b898c251e06fddb25171bd9b101) 取得 `onnx/model_quantized.onnx` 和 `tokenizer.json`，将两个文件平放在模型目录。首次加载核对 SHA-256。每批最多 4 对，每对截断至 384 个 token，长片段末尾可能遗漏。
- 公开集包含 Berkshire Hathaway 的 2023、2024 全年业绩公告，Vaswani 等的 *Attention Is All You Need*、Devlin 等的 *BERT* 及 [The Atticus Project 的 CUAD](https://www.atticusprojectai.org/cuad) 中 4 份 Affiliate Agreements（Hendrycks 等，2021，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。中文问题和短证据标注由本项目另行编写。原文地址与摘要值见 [公开文档清单](data/eval/public_sources.json)。

在项目目录运行以下 PowerShell 命令，保持本地 Ollama 和 bge-m3 可用。公开集使用独立临时索引。选择一种文档来源即可，输出目录须为新目录。下载选项会联网获取公开 PDF，文件版本变化时校验会停止评测。

```powershell
$env:RAG_RERANK_DIR = 'D:\Codex插件\Offline-RAG\bge-reranker-base'
python scripts/eval_public.py --docs 'D:\Codex插件\Offline-RAG\public' --out reports/public-local
# python scripts/eval_public.py --download --out reports/public-download
```

已有匹配教材索引时可复现教材测试。将 test 换为 dev 可测开发集。

```powershell
$env:RAG_RERANK = '0'
python scripts/eval_rag.py --split test --json before-test.json
$env:RAG_RERANK = '1'
python scripts/eval_rag.py --split test --compare before-test.json --json test.json --html test.html
Remove-Item Env:RAG_RERANK
```

### V0.4 跨页和跨文档检索

复合问题按问句边界或“分别”句式拆成两到三个子问题。原问题和子问题在同一次请求中向量化。每个子问题单独召回向量和 BM25 候选，按语义相似度、关键词、短语、原问题相关度和融合排名进行本地规则重排。每问优先保留一段，重复片段合并，再用排名接近的候选补足 Top K。普通单问继续使用原有的 RRF 检索。无需下载重排模型或重建索引。

页面标出每个来源关联的子问题。上下文裁剪后逐问检查，如果某问没有候选或缺少关键字段，整轮停止生成并提示缺口。年份检查适用于明确写出单个年份的取值问题，要求片段中有相应年份标记。页面标题单独记录年份、同一表格并列多列年份、隐含指代和跨段推理仍可能导致漏检或误判。

#### 实测范围

同一本教材 504 个文本块、Top 3、本机 BGE-M3 实时检索。开发题用于调参，保留题曾在历史版本中分析过。指标仅衡量标注证据的检索结果和负例拦截情况。

| 指标 | V0.3 | V0.4 |
|---|---:|---:|
| 开发集跨页题找齐证据 | 5/14 | 11/14 |
| 开发集全部正题平均召回 | 90.4% | 94.1% |
| 保留集跨页题找齐证据 | 3/6 | 3/6 |
| 保留集全部正题平均召回 | 85.9% | 85.9% |
| 保留集负题拦截 | 19/20 | 19/20 |
| 保留集检索与证据检查 P95 | 76 ms | 121 ms |

另有财报、技术文档、论文、合同四类自编模拟样本，每类 5 道题。在 8 份文档上，开关拆分均找齐 12/12 道正题。额外加入 8 份近似文档后，关闭时为 10/12，开启时为 12/12。四次均拦截 8/8 道负题。两种环境复用同一组问题，样本小且用于开发，尚不能推断真实业务的表现。模拟文档在临时库中加载，页码 0 表示不分页文本。

#### 复现

以下命令在工程目录中运行。前两条仅需本地向量模型。教材评测依赖匹配的默认索引。对照组使用当前版本的证据检查，关闭问题拆分。原版 V0.3 的实测对照另见交付报告。

~~~powershell
python scripts/eval_domains.py --out reports
python scripts/eval_domains.py --out reports --stress
$env:RAG_MULTI_QUERY = "0"
python scripts/eval_rag.py --split test --json reports/off.json
$env:RAG_MULTI_QUERY = "1"
python scripts/eval_rag.py --split test --compare reports/off.json --json reports/test.json --html reports/test.html --check
python -m unittest discover -s tests
~~~

回放只复核记录中的候选和子问题归属。修改检索策略后须重新执行实时评测。

### V0.3 生成前的证据检查

普通知识问题会先检索，再按上下文预算筛选片段。系统只检查实际准备发给生成模型的内容。若没有候选，沿用原来的固定拒答。若发现明确缺口，直接说明缺少的依据，保存该轮对话并跳过生成。若未发现缺口，继续流式回答并标注来源。对话记忆和空库聊天有独立路径。

检查由本地 Python 规则完成，覆盖英文名称、型号、词语重合度，以及邮箱、链接、价格、日期、编号、人数、版本、型号、时长、比例等具体值。规则检查值周围是否出现问题对象。它不能证明每条结论都成立，也无法可靠判断否定关系、所有数字归属、中文别称或多段推理。对概念和计算类问题会放宽对具体数值的要求。

响应头 `X-Evidence` 取值包括 `empty`、`insufficient`、`candidate`、`history`、`plain` 和 `disabled`。拦截时 `X-Ctx` 说明原因，`X-Sources` 留空列表。网页会显示本轮是否跳过了生成。关闭检查可在启动应用前设置环境变量 `RAG_EVIDENCE_GATE=0`，原有检索门槛仍然生效。

#### 固定候选回放

以 V0.2 记录的候选位置、分数和同一份 504 块索引作对照。开发集用于设计规则，保留集来自同一份教材，题目在上一版分析时已可见。这组结果反映在既有候选上的变化，不能外推为真实用户问题的准确率。

| 指标 | V0.2 | V0.3 |
|---|---:|---:|
| 开发集无答案题拦截 | 16/40 | 40/40 |
| 保留集无答案题拦截 | 10/20 | 19/20 |
| 其中术语相关但无答案 | 1/10 | 9/10 |
| 保留集正题放行 | 46/46 | 46/46 |
| 保留集证据召回 | 85.9% | 85.9% |
| 保留集跨页证据齐全 | 3/6 | 3/6 |
| 旧版题库正题放行 | 34/38 | 33/38 |
| 旧版题库无答案题拦截 | 13/15 | 15/15 |

现存漏判涉及中文手机型号对比。旧版题库的 LRU 硬件开销题多了一次拒答，原候选只讨论硬件组成。保留这一结果用于后续改进检索。回放只测检查耗时，未重新执行向量检索和模型生成。命令行按独立问题评测原始 Top K，网页还会处理历史指代和预算裁剪。

以下命令可从工程根目录生成基线并回放。已有对应基线时可直接运行第二条，无需模型服务。使用 `--check` 时会沿用下方 80% 和 90% 的目标。

```powershell
python scripts/eval_rag.py --split test --no-gate --json before.json
python scripts/eval_rag.py --split test --replay before.json --html comparison.html --json after.json --check
python -m unittest discover -s tests -v
```

**在 8 GB 显存的笔记本上，跑一个断网可用、能查私有文档、还记得你上一句话的本地 AI 助教。**

> A fully offline RAG assistant for consumer GPUs — local LLM + local embeddings + hybrid context budgeting.
> No API key. No telemetry. No network after setup.

---

## 这个项目解决什么问题

市面上的 RAG 教程大多假设你有 24 GB 显存和稳定的外网。真实场景是：一台 8 GB 显存的笔记本、一间断网的教室、一份必须留在本地的教材 PDF。把开源方案直接搬过来，会撞上三个具体的墙：

| 痛点 | 常见做法 | 为什么会坏 | 本项目的做法 |
|---|---|---|---|
| **显存不够** | 生成模型 + embedding 模型都塞 GPU | Ollama 发现放不下，把 7B 整个退回 CPU，生成速度从 58 tok/s 掉到 5 tok/s | embedding 固定 `num_gpu=0` 跑 CPU，GPU 全留给生成模型；`ollama ps` 稳定显示 `100% GPU` |
| **模型爱编** | 在 prompt 里写"不知道就说不知道" | 7B 级别的模型对指令的服从性不可靠，照样一本正经胡说 | **架构级拦截**：知识库就绪时，普通知识问题无召回则直接返回固定话术 |
| **没有记忆** | 每次请求独立发问 | 模型本身是无状态函数，"记忆"必须由调用方把历史重新喂进去 | SQLite 存会话 + token 预算裁剪，历史装不下时按轮次丢弃，绝不撑爆上下文 |

---

## 架构

```
                        ┌──────────────────────────── 浏览器（手机 / 电脑） ───────────────────────────┐
                        │  Tailwind UI · marked.js 渲染 · highlight.js 高亮 · 流式打字机               │
                        └───────────────────────────────────┬──────────────────────────────────────────┘
                                                            │ HTTP (同源, 无 CORS)
┌───────────────────────────────────────────────────────────▼──────────────────────────────────────────┐
│  app.py  —  路由层                                                                                    │
│    /api/chat     组装上下文 → 流式转发 → 落库                                                         │
│    /api/upload   接收文件 → 交给引擎入库                                                              │
│    /api/stats    知识库 / 记忆 / 预算状态                                                             │
└───────────────┬──────────────────────────────────────────────┬───────────────────────────────────────┘
                │                                              │
┌───────────────▼──────────────────┐            ┌──────────────▼──────────────────────────────────────┐
│  rag_engine.py                   │            │  memory.py                                          │
│  抽取 → 清洗 → 切块(500/100)      │            │  sessions(sid, turns)                               │
│  → bge-m3 编码 → SQLite 向量库    │            │  messages(sid, role, content)                       │
│  → 余弦检索 Top-K                │            │  一轮一问一答，一次事务写入                          │
└───────────────┬──────────────────┘            └──────────────┬──────────────────────────────────────┘
                │                                              │
                └──────────────────┬───────────────────────────┘
                                   │ HTTP 127.0.0.1:11434
                        ┌──────────▼───────────┐
                        │   Ollama (本机)       │
                        │  qwen2.5-coder:7b    │  100% GPU  ← 生成
                        │  bge-m3              │  100% CPU  ← 向量（不与生成抢显存）
                        └──────────────────────┘
```

### 一次提问的完整链路

```mermaid
sequenceDiagram
    participant U as 浏览器
    participant F as Flask(app.py)
    participant M as memory.py
    participant E as rag_engine.py
    participant O as Ollama

    U->>F: POST /api/chat {message}  + Cookie: sid
    F->>M: history(sid, limit=40)
    M-->>F: 历史对话
    F->>E: search(当前问题 [+上一轮尾部])
    E->>O: /api/embed (bge-m3, num_gpu=0)
    O-->>E: 1024 维向量
    E-->>F: Top-K 片段 + 最高分
    alt 知识库就绪且无召回，普通问题
        F-->>U: 固定拒答并结束本次请求
    else 无召回，询问对话历史或知识库未就绪
        F->>F: 使用 SYSTEM_NO_DOC 或 SYSTEM_PLAIN
    else 片段存在但检查发现缺口
        F-->>U: 说明缺少的证据，跳过模型生成
    else 命中
        F->>F: 使用 SYSTEM_RAG（只能照片段答 + 标编号）
    end
    opt 需要生成回答
    F->>F: 预算裁剪：num_ctx - reserve → 砍最旧的历史
    F->>O: /api/chat (stream=true)
    O-->>F: NDJSON 逐 token
    F-->>U: chunked 纯文本流
    F->>M: 写入本轮问答（finally，客户端断开也记录）
    end
```

---

## 功能

- **混合检索**：向量（语义）+ BM25（关键词）双路召回，RRF 融合排名。改善缩写和专有名词召回 —— "BTB" 这种纯向量只有 0.25 分的查询，BM25 能精确命中
- **引用可定位**：每个片段记录字符区间，点 `[1]` 直接展开原文并高亮模型读到的段落
- **增量索引**：文件 sha256 未变则跳过，二次重建从分钟级降到 0 秒
- **本地 RAG**：PDF / TXT / Markdown 上传即刻入库，不需要改配置或重启
- **多轮记忆**：SQLite 持久化，刷新页面不丢；支持一键清空
- **双层防幻觉**：相似度阈值 + 区分度判据 + 提示词硬约束
- **上下文预算**：`num_ctx` 固定上限，历史按轮次裁剪，响应头 `X-Ctx` 可查分配明细
- **文档管理**：列表 / 删除 / 一键重建，全部在 UI 里完成
- **离线优先**：Tailwind、marked、highlight 全部本地化，断网不影响渲染
- **多知识库**：每个库一个 `.db` 文件，顶栏下拉切换（计组 / 数据结构 / 操作系统各一个，互不污染）
- **PWA**：可"添加到主屏幕"，全屏无地址栏，像原生 App
- **可观测**：结构化日志（控制台 + 轮转文件），每个失败分支都有 `log.exception`

### V0.2 原始检索基线

在默认知识库仅含 `computer-organization-zh.pdf` 的索引副本上，使用本地 BGE-M3、431 页讲义、504 个文本块、Top 3，向量阈值 0.55、区分度 0.015、BM25 下限 8.0。以下结果只衡量检索。题目来自同一份讲义，不能直接推断其他学科的效果或最终回答准确率。

| 指标 | 开发集 134 题 | 保留集 66 题 |
|---|---:|---:|
| 正题返回材料 | 92/94 | 46/46 |
| 至少找到一处标注 Hit@3 | 94.7% | 89.1% |
| 平均证据召回 Recall@3 | 90.4% | 85.9% |
| 正题证据找齐 | 81/94 | 38/46 |
| 跨页题证据找齐 | 5/14 | 3/6 |
| MRR@3 / nDCG@3 | 0.807 / 0.817 | 0.732 / 0.752 |
| 术语相关但没有答案，成功拦截 | 1/20 | 1/10 |
| 范围外问题，成功拦截 | 15/20 | 9/10 |
| 检索耗时 P50 / P95 | 48.76 / 66.23 ms | 45.34 / 65.31 ms |

**如何读这些结果**　保留集 46 道正题都返回了材料，其中 5 道没找到指定证据，3 道只找齐了一部分。另有 10 道术语相关的无答案题，9 道通过了检索。即便讲义解释过 DMA，也无法据此得知某台实验机的硬盘序列号。当前主要风险是把主题相关当作证据充分。

**题库设计**　[开发集](data/eval/dev.json) 和 [保留集](data/eval/test.json) 共 200 题，包含 60 道直接查询及其 60 道改写、20 道跨页题、30 道相关但缺证据的题、30 道范围外题。按标注页分组隔离，调参只读取开发集。每份证据指定文件、PDF 页码及原文短语，匹配时统一字符宽度、大小写和空白。每页证据只计一次，重复片段仍占排名。其他页可能有同义答案，短语匹配也不能保证整句支持结论。换语料时应重标正题并复核负题。

**计分**　每道正题按找回的不同证据数除以所需证据数，再对所有正题取平均得到 Recall。未返回按零计。MRR 看第一处命中排名的倒数，nDCG 衡量所有命中的排序。负题只有返回空列表才算成功拦截。旧版 53 题没有页码标注，历史示例库中的 37/38 仅表示正题返回了材料，旧题继续单列返回率和关键词覆盖。

#### 在工程根目录复现

先按下方快速开始准备 Ollama、BGE-M3 和依赖。讲义来自 [YNUSharePlatform](https://github.com/YNUSharedHub/YNUSharePlatform)，现有 `scripts/fetch_textbook.py` 的输出目录写死在 D 盘，异机请先核对路径。将对应 PDF 以原文件名导入独立的默认库，确认索引完成。评测会检查标注在当前库中是否存在。使用其他资料可按同样结构编写题库，用 `--questions 路径` 指定。

```powershell
python -m unittest discover -s tests -v
python scripts/eval_rag.py --split dev --json dev.json --html dev.html
python scripts/tune.py
# 修改待测策略后在同一份索引上做逐题比较
python scripts/eval_rag.py --split dev --compare dev.json --html changes.html
# 确定策略后检查保留集
python scripts/eval_rag.py --split test --json test.json --html test.html
python scripts/eval_rag.py --split legacy
```

- `--k` 默认沿用应用的 Top K。对比要求评测版本、题库、语料指纹和 K 相同。HTML 可离线筛选误放行、漏召回、提升或退步的题，JSON 包含题目、证据短语和来源，分享前请检查隐私。
- `--check` 可用于自动回归。默认要求证据召回至少 80%、负题拦截至少 90%，缺少指标或未达标会返回 1。旧题使用正题返回率代替召回。**当前基线未达到拦截目标**。可选的 `--llm` 仅供旧题通过本地 Web 服务检查回答关键词，会产生会话记录。
- 调参脚本复用查询向量，扫描 36 组参数，按 45% 证据召回和 55% 负题拦截排序。此次最高分组合 0.50 / 0.015 / 8.0 只多拦截 1 题，开发集拦截从 16/40 到 17/40，保留原参数。脚本不会改写应用配置。
- 评测设计参考 [DeepTutor](https://github.com/HKUDS/DeepTutor) 的原文匹配思路和 [RAG Retrieval Lab](https://github.com/biloskurskyi/rag-retrieval-lab) 的固定题集对照。后续可参考 [GNO](https://github.com/gmickel/gno) 与 [Meridian](https://github.com/punit2911/meridian-multimodal-rag) 核对证据是否支持具体断言。当前版本未接入这些项目或增加运行依赖。

---

## 快速开始

### 0. 前置条件

- Python 3.10+
- [Ollama](https://ollama.com/download) 已安装并运行（`ollama serve`）
- 建议显存 ≥ 6 GB（7B-Q4 约 4.8 GB）

### 1. 准备模型

```powershell
ollama pull qwen2.5-coder:7b     # 生成模型，约 4.7 GB
ollama pull bge-m3               # 向量模型，约 600 MB
```

> **官方源不可达时**（企业网/校园网常见）：用 GGUF 离线导入，效果一致
> ```powershell
> # 以 bge-m3 为例，先从 ModelScope 下载 bge-m3-Q8_0.gguf，再：
> "FROM D:\models\bge-m3-Q8_0.gguf" | Out-File -Encoding ascii Modelfile.bge
> ollama create bge-m3 -f Modelfile.bge
> ```

### 2. 安装依赖

```powershell
git clone https://github.com/Lucifer585-justin/offline-rag-assistant.git
cd offline-rag-assistant
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. 放入文档并启动

**Windows 用户可直接双击 `start.bat`**：自动检查 Ollama、打印局域网地址、启动服务。

```powershell
# 方式 A：把 PDF 丢进 data/docs，启动时自动入库
Copy-Item "D:\课件\计算机组成原理.pdf" data\docs\
python app.py --rebuild

# 方式 B：直接启动，然后在网页左侧上传（推荐）
python app.py
```

打开 <http://127.0.0.1:5000>。手机同网段访问 `http://<本机IP>:5000`。

```powershell
# 查本机局域网 IP
Get-NetIPAddress -AddressFamily IPv4 |
  Where-Object { $_.IPAddress -notlike '127.*' -and $_.InterfaceAlias -notmatch 'VMware' }
```

### 4. 验证真的离线

```powershell
Test-NetConnection 8.8.8.8 -InformationLevel Quiet                    # False
(Invoke-WebRequest http://127.0.0.1:5000/api/health -UseBasicParsing).Content
ollama ps                                                             # 100% GPU
```

---

## 配置

全部通过环境变量覆盖，默认值见 `config.py`。

| 变量 | 默认 | 说明 |
|---|---|---|
| `OLLAMA_BASE` | `http://127.0.0.1:11434` | Ollama 地址 |
| `OLLAMA_MODEL` | `qwen2.5-coder:7b` | 生成模型 |
| `OLLAMA_EMBED_MODEL` | `bge-m3` | 向量模型（换模型必须重建库） |
| `OLLAMA_NUM_CTX` | `8192` | 上下文窗口，**与显存强相关** |
| `RESERVE_OUTPUT` | `1200` | 输出预留 token |
| `RAG_TOP_K` | `3` | 检索片段数 |
| `RAG_EVIDENCE_GATE` | `1` | 设为 0 可关闭生成前证据检查 |
| `RAG_MIN_SCORE` | `0.55` | 向量分数下限，强关键词命中可放行 |
| `RAG_MIN_MARGIN` | `0.015` | 多片段分数过于接近时判为噪声 |
| `RAG_BM25_MIN` | `8.0` | 关键词强命中的绝对门槛，可绕过向量阈值 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | 切块粒度 |
| `WEB_HOST` / `WEB_PORT` | `0.0.0.0` / `5000` | 监听地址 |
| `MAX_UPLOAD_MB` | `50` | 单文件上限 |

**阈值怎么调**：先用 `python -c "from rag_engine import RAGEngine; from config import Config; e=RAGEngine(Config.load()); print(e.search('你的问题'))"` 看真实分数分布，再定。实测相关 0.60~0.72，无关 0.30~0.39。

---

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/stats` | 知识库块数、文档数、记忆轮数、预算参数 |
| `POST` | `/api/chat` | `{"message": "..."}` → 流式纯文本；响应头带 `X-Rag` / `X-Sources` / `X-Ctx` |
| `GET` | `/api/history` | 当前会话历史 |
| `POST` | `/api/reset` | 清空当前会话记忆 |
| `POST` | `/api/upload` | `multipart/form-data`，字段名 `file` |
| `GET` | `/api/documents` | 文档列表（含块数） |
| `DELETE` | `/api/documents/<name>` | 删除文档及向量 |
| `POST` | `/api/rebuild` | 清空并重新扫描 `data/docs` |
| `GET` | `/api/source?doc=&page=&start=&end=` | 取原文片段（引用高亮用） |
| `GET` | `/api/kb/list` | 列出所有知识库 |
| `POST` | `/api/kb/create` | `{"name":"os-course"}` 新建空库 |
| `POST` | `/api/kb/switch` | `{"name":"os-course"}` 切换当前库（写 Cookie） |
| `GET` | `/api/health` | Ollama 连通性 |

`X-Ctx` 示例。`system_tokens` 已含 `context_tokens`，`total_tokens` 还包括历史及带引用要求的完整提问，均为估算值。

```json
{"question_tokens":12,"system_tokens":1286,"context_tokens":994,
 "history_tokens":214,"history_kept":3,"history_dropped":0,
 "total_tokens":1594,"budget":6992,
 "resources":{"mode":"auto","num_ctx":8192,"reason":"configured",
              "merged":1,"saved_chars":0,"estimated_saved_tokens":22}}
```

---

## 目录结构

```
offline-rag-assistant/
├── app.py                 # 路由 + 上下文组装 + 流式转发
├── rag_engine.py          # 抽取 / 清洗 / 切块 / 编码 / 检索 / 文档管理
├── memory.py              # 会话与消息（SQLite）
├── config.py              # 配置（env 驱动）
├── logger.py              # 日志（控制台 + 轮转文件）
├── templates/index.html   # 单页前端（Tailwind + marked + highlight）
├── static/vendor/         # 本地化的前端依赖，断网可用（约 0.6 MB，故意进仓库）
├── data/
│   ├── docs/              # 放你的 PDF/TXT（.gitignore 只保留示例）
│   └── db/                # knowledge.db / sessions.db（不进仓库）
├── logs/                  # app.log（不进仓库）
├── scripts/smoke_test.py  # 端到端冒烟测试（上传→检索→多轮→删除）
├── start.bat              # Windows 一键启动
├── requirements.txt
├── .env.example
└── LICENSE
```

> `static/vendor/` 里的 5 个文件被有意提交进仓库：断网环境装不了 npm，页面又必须有样式和 Markdown 渲染。
> 代价是 0.6 MB，换来"clone 下来就能离线跑"。

---

## 实测数据

测试机：Windows 11 / RTX 5060 Laptop 8 GB / 32 GB RAM / Ollama 0.40.16

| 指标 | 数值 |
|---|---|
| 生成速度 | 58.6 tok/s（7B-Q4，100% GPU） |
| 预填充 | 555 tok/s |
| 检索延迟 | 30~35 ms（7 块，含 embedding 编码实测） / 约 200 ms（1 万块估算） |
| 单轮回答（命中） | 0.6~3.3 s |
| 未命中拒答 | 0.1 s（模型未加载） |
| 显存占用 | 6.2 / 8.1 GB |
| 上下文压力测试 | 两轮 2400 字长问 → total 5710 / 6992，未溢出 |

---

## 设计取舍

1. **为什么用 SQLite + numpy 而不是 Chroma/FAISS**
   零额外依赖（`sqlite3` 是标准库）、检索逻辑三行可讲清、单文件可拷贝。一万块以内暴力检索比服务化方案更快；规模上来再换 FAISS 不迟。

2. **为什么 embedding 跑 CPU**
   8 GB 显存里 7B 占 4.8 GB，bge-m3 再抢 0.7 GB 会让 Ollama 把 7B 整体退回 CPU。bge-m3 在 CPU 上编码一句话约 100 ms，这个交换非常划算。

3. **未命中时如何处理**
   知识库就绪时，普通知识问题直接拒答。询问对话历史的问题仍可以调用模型，使用 `SYSTEM_NO_DOC` 约束。未建立可用知识库时使用纯聊天模式。

4. **为什么历史按轮次丢弃而不是摘要**
   摘要需要额外一次模型调用，延迟翻倍且可能引入新的幻觉。裁剪是可预测的、零成本的，适合演示与教学场景。长期记忆是 Roadmap 里的事。

---

## 已知限制

- 扫描版 PDF 抽不出文本，需要先 OCR（未内置）
- 单进程 Flask 开发服务器，并发 >5 时建议换 `waitress`
- 会话按 Cookie 隔离，换浏览器即新会话；未做账号体系
- 表格与公式抽取依赖 PDF 本身的文本层，复杂排版可能丢结构

## Roadmap

- [x] 混合检索（BM25 + 向量）提升专有名词召回
- [ ] 会话历史摘要，支持超长对话
- [x] 多知识库切换（每门课一个库）
- [ ] Docker 镜像 + 一键部署脚本
- [x] 评测集与自动回归（阈值调优用）

---

## License

[MIT](LICENSE) © 2026 YG

本项目仅做本地部署与教学演示，模型能力与输出内容由所选开源模型决定。
