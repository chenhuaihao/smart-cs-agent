# 项目 2 交接文档：`finreport-rag`（上市公司年报与财报附表高精度长文档 RAG 引擎）

> **给新窗口 AI 搭档的使用说明**：
> 你将接手作为我的技术搭档，独立开发我的**第二个求职项目 `finreport-rag`**（建议新建独立目录 `D:\实习项目\finreport-rag`，与第一个项目 `smart-cs-agent` 彻底物理隔离）。
> 请先完整通读本交接文档，严格遵守下方所有约束、红线和防膨胀规则。**读完后不要一次性生成全部代码，请先向我确认新仓库目录与 3 家目标上市公司年报清单，再按第 1 周计划小步推进。**

---

## 一、我的个人背景与硬性约束（不可突破）

- **求职身份与目标**：应届生，目标岗位为 **AI 应用开发工程师（深圳中小互联网 / 科技制造 / 金融科技企业）**。
- **总可用时间**：**每周 5 小时 × 3 周 = 总计仅 15 小时**。范围必须明显小于项目 1（项目 1 后端 5,660 行 + 前端 5,115 行），**宁可小而硬核，绝不贪大烂尾**。
- **API 费用预算**：**每月上限 5 元人民币**（已有 DeepSeek 与硅基流动账号，开发调试期务必先用 1 份年报的 30 页样本跑通，切忌反复全量重跑烧钱）。
- **硬件与线上部署**：**无本地 GPU**；复用现有 **2GB 内存阿里云 ECS（公网部署）**，与项目 1（`smart-cs-agent` 占 ~300MB，跑在 `:8000`）共存，本项目单容器运行在 **`:8001`**，自身运行内存必须控制在 **≤ 400MB**（两容器 + 系统总内存 < 1.3GB）。
- **核心立项目的**：精准补足项目 1 最薄弱的**复杂长文档解析、父子切片、二阶段在线重排、严格 Dev/Test 留出集防泄漏评测、校准后 LLM-as-a-Judge 及单次请求 Token 成本与分段耗时可观测**，与项目 1 形成“事务型 Agent + 数据工程型深度 RAG”黄金互补，**绝不做第二个客服变体**。

---

## 二、技术栈红线与协作纪律（必须严格遵守）

### 1. 技术栈红线
1. **后端**：Python 3.12、FastAPI、Pydantic v2、Uvicorn。
2. **数据库**：Python 标准库 `sqlite3`（WAL 模式 + 原生参数化 SQL），**禁止引入 SQLAlchemy / Tortoise 等重型 ORM**。
3. **大模型与向量/重排**：官方 `openai` SDK + `httpx` 调用在线 API（DeepSeek 对话 + 硅基流动 `BAAI/bge-m3` 向量 + 硅基流动 `BAAI/bge-reranker-v2-m3` 在线重排），**严禁引入 LangChain、LlamaIndex 重型黑盒编排框架，严禁引入 `torch` / `sentence-transformers` 等本地重型模型**。
4. **文档解析**：轻量级 `pymupdf`（`fitz`，抽正文/页码）+ `pdfplumber`（抽页内/跨页表格）+ `openpyxl` / 标准库 `csv`；**不做 OCR**（严格限定原生数字文本 PDF）。
5. **检索存储**：`jieba` + `rank-bm25` + `chromadb` 本地持久化（禁用 Chroma 默认 ONNX 模型下载）。
6. **前端**：**禁止新建 React/Vue 构建工程**；仅用 1 个极简静态单页（原生 HTML + CSS + Vanilla JS，总代码量 ≤ 300 行），由 FastAPI 直接托管，单阶段纯 Python Docker 镜像打包。

### 2. 协作与安全纪律
1. **先给方案再改代码**：每次改动涉及 2 个以上文件或结构变化前，先列简短计划等我确认再动手。
2. **禁止越权操作**：执行 `pip install`、删文件、重置数据库或发起大批量真实 API 调用（如全量建索引/跑全量评测）前，必须先征求我同意并预估费用。
3. **严禁泄露密钥**：真实 API Key 只放本地 `.env`（加入 `.gitignore`），同步维护 `.env.example`。
4. **代码规范**：按 `ingest/`、`retrieval/`、`observability/`、`routers/`、`schemas/`、`db/` 分层，单文件尽量不超过 200 行；核心函数带 Type Hints；边界处理、SQL 与异常写简明中文注释；禁止静默 `except: pass`。
5. **代码讲解机制**：每次写完核心模块后，用 3~5 句大白话说明：① 新增/改了哪几个文件；② 核心数据流怎么走；③ 如何本地验证。

---

## 三、与项目 1（`smart-cs-agent`）的边界划分与复用指南

### 1. 项目 1 已证明的能力（本项目明确「不重做」清单）
项目 1（本地路径：`D:\实习项目\smart-cs-agent`）已经实现了可恢复 SSE 事务事件流、LangGraph 状态机、HITL 审批并发防重、僵尸看门狗、React 19 控制台与工单 CRUD。
因此本项目 **严禁重复造轮子，以下功能明确不做**：
- ❌ 不做用户登录 / 注册 / RBAC 多租户权限
- ❌ 不做 LangGraph 多步 Agent 状态机、多工具路由、多轮会话记忆
- ❌ 不做 HITL 审批挂起与恢复、不做僵尸看门狗
- ❌ 不做 SSE 事务事件表与 `after_seq` 断线补发（普通同步 JSON 响应即可）
- ❌ 不做重型多标签前端控制台与后台文档上传管理系统
- ❌ 不做扫描 PDF OCR

### 2. 可直接参考/复用的项目 1 源码清单（均已核实存在）
开发时可直接阅读参考项目 1 的以下模块（注意只拷代码结构，绝不拷真实 `.env`）：
- `D:\实习项目\smart-cs-agent\app\llm\base.py` / `deepseek.py` / `factory.py`
  - **改造点**：在 `deepseek.py` 中解析并返回 `usage.prompt_tokens` 与 `usage.completion_tokens`（项目 1 此前跳过了 usage 包，本项目必须补齐以实现成本核算）。
- `D:\实习项目\smart-cs-agent\app\llm\embedding.py`
  - **改造点**：复用 `OpenAICompatibleEmbeddingProvider`（`BAAI/bge-m3` 批量 10 条/批与超时重试），补充返回 `embed_tokens`。
- `D:\实习项目\smart-cs-agent\app\agent\vector_store.py`
  - **改造点**：复用 `_DisabledDefaultEmbeddingFunction`（防 Chroma 隐式下载 ONNX）与 SHA-256 `index_manifest.json` 指纹防重复建索引思路；新增支持 Chroma `where` 元数据过滤（`company` / `fiscal_year` / `doc_type`）以及两套独立集合（`fixed_chunks` 与 `child_chunks`）。
- `D:\实习项目\smart-cs-agent\app\core\limiter.py`
  - **改造点**：必须加上 `TRUST_PROXY_HEADERS`（默认 `false`），直连公网时严禁无条件信任 `X-Forwarded-For`，同时保留单 IP 滑动窗口 + 每日配额保护。
- `D:\实习项目\smart-cs-agent\Dockerfile`
  - **改造点**：去掉 Node 前端编译阶段，直接用单阶段 `python:3.12-slim` + 阿里云 pip 镜像源 + 华为云国内基础镜像源。

---

## 四、项目 2 完整技术规格书

### 1. 语料规格与合规约束
- **精选语料规模（严防 10~20 份年报导致超时爆预算）**：
  - **3 份代表性 A 股上市公司最新完整年报 PDF**（原生数字文本版，每份约 200~300 页，合计约 650~900 页；建议从比亚迪、立讯精密、迈瑞医疗、汇川技术等大湾区科技/制造龙头中任选 3 家）；
  - **3 张同源结构化财务摘要 CSV/Excel 附表**（涵盖近 3 年营收、归母净利润、研发投入、毛利率、经营现金流等关键指标，与 PDF 正文互补验证）。
- **公开来源与合规提醒**：
  - 来源：巨潮资讯网（`cninfo.com.cn`）或深交所/上交所官网公开定期报告栏目；下载前核对网站使用条款，仅作个人学习与非商业技术研究；
  - **GitHub 仓库绝不提交大体积完整原始 PDF 二进制**，而是提交 `data/MANIFEST.md`（记录来源公告名、公开链接与 SHA-256 校验值）及极小脱敏样例用于离线单测。

### 2. 系统架构与推荐目录结构

```text
[离线入库管线]（SHA-256 指纹缓存，仅文档或切分策略变更时重跑）
  年报 PDF (3份) ──→ pdf_parser (PyMuPDF 正文+页码 / pdfplumber 表格转 MD / 页眉页脚与目录过滤) ─┐
                                                                                                 ├──→ chunker (固定滑窗基线 / 父子切分+表格原子保护)
  财务 CSV/XLSX  ──→ tabular_parser (openpyxl/csv 带列头语义化) ─────────────────────────────────┘        │
                                                                                                          ├──→ SQLite: parent_chunks (父块/完整表格/页码)
                                                                                                          ├──→ BM25 索引 (jieba)
                                                                                                          └──→ Chroma 持久化 (硅基流动 bge-m3 向量)

[在线问答与可观测管线]（同步 JSON，低内存、高透明）
  极简单页前端 (static/index.html) ──→ FastAPI (POST /api/qa + 限流)
                                         ├── 1. 元数据过滤（company / fiscal_year / doc_type）
                                         ├── 2. 一阶段混合初筛：BM25 Top-15 + Vector Top-15 → RRF Top-20
                                         ├── 3. 二阶段在线重排：硅基流动 bge-reranker-v2-m3 (Top-20 → Top-5 + 阈值门控，异常降级 RRF)
                                         ├── 4. 父块回溯映射 + 间接提示注入隔离 (<untrusted_document doc="..." page="...">)
                                         ├── 5. DeepSeek-chat 生成带 [公司名 P.页码] 溯源回答（记录真实 usage）
                                         └── 6. 落盘 SQLite query_traces → 返回回答 + 页码/表格原文 + 分段耗时与估算成本
```

推荐目录结构：
```text
finreport-rag/
├── app/
│   ├── main.py                      # FastAPI 入口、启动加载索引、托管 static/index.html
│   ├── db/
│   │   ├── database.py              # SQLite WAL 连接管理器与建表（parent_chunks / query_traces）
│   │   └── traces.py                # query_traces 写入与汇总查询（Avg/P95 分段耗时、总成本）
│   ├── ingest/
│   │   ├── pdf_parser.py            # 原生 PDF 解析（页码、页眉页脚/目录清洗、跨页表格转 MD 保留表头）
│   │   ├── tabular_parser.py        # CSV/Excel 解析为带列头语义块
│   │   ├── chunker.py               # FixedWindowChunker（基线）与 ParentChildChunker（父子+表格原子保护）
│   │   └── build_index.py           # 离线入库 CLI（SHA-256 指纹防重复调用 Embedding）
│   ├── llm/
│   │   ├── client.py                # DeepSeek 适配器（解析 prompt_tokens / completion_tokens）
│   │   └── embedding.py             # 硅基流动 BAAI/bge-m3 在线适配器（记录 embed_tokens）
│   ├── retrieval/
│   │   ├── vector_store.py          # Chroma 持久化封装（支持 where 元数据过滤）
│   │   ├── reranker.py              # BaseReranker + 硅基流动 bge-reranker-v2-m3 + 超时降级
│   │   └── pipeline.py              # 两阶段混合检索 + 父块回溯 + 间接注入围栏 + 问答编排
│   ├── core/limiter.py              # 滑动窗口限流（默认关闭 X-Forwarded-For 信任）+ 日熔断
│   ├── routers/
│   │   ├── qa.py                    # POST /api/qa、GET /api/docs（返回已入库文档清单）
│   │   └── metrics.py               # GET /api/metrics/summary（只读成本与耗时汇总）
│   └── schemas/qa.py                # Pydantic v2 请求/响应模型
├── static/
│   └── index.html                   # 极简单页审阅台（提问 + 页码/表格原文高亮 + 耗时成本条，≤300行）
├── eval/
│   ├── datasets/
│   │   ├── dev.json                 # 20 题调参集（分层抽样）
│   │   ├── test.json                # 40 题留出测试集（调参前冻结，绝不泄漏）
│   │   └── TEST_SET_LOCK.sha256     # Test 集 SHA-256 锁定文件
│   ├── run_eval.py                  # 4 组消融评测（Config A~D）+ 自动输出报告
│   ├── llm_judge.py                 # 0/1 二值 Faithfulness / Correctness 判分器
│   └── calibrate_judge.py           # 30 条人工盲评一致率与 Cohen's Kappa 计算脚本
├── tests/                           # 15~20 条全离线 pytest（解析/切分/降级/注入围栏/账本/限流）
├── data/MANIFEST.md                 # 公开年报下载清单与 SHA-256（不提交原始大 PDF）
├── Dockerfile                       # 纯 Python 单阶段轻量容器
├── docker-compose.yml               # 端口 8001:8001 + ./data 持久化挂载
└── .env.example
```

---

### 3. 严格防泄漏评测设计（本项目最核心的面试杀手锏）

1. **标准答案标注格式**（`dev.json` / `test.json`）：
   - 每题含：`id`、`split` (`dev`|`test`)、`company`、`fiscal_year`、`question_type` (`fact_text` 30% | `table_numeric` 35% | `cross_section` 20% | `unanswerable` 15%)、`query`、`gold_answer`、`gold_evidences` (`[{doc_id, page_no, section, evidence_type, key_snippet}]`)。
2. **Dev / Test 事前冻结铁律**：
   - 在写任何切分长度、BM25/向量门控与 Rerank 阈值调优代码**之前**，先完成 **20 Dev + 40 Test = 60 题** 标注，生成 `eval/TEST_SET_LOCK.sha256` 并提交 Git；
   - 调参阶段只跑 `--split dev`；最终封版在冻结的 `test.json` 上一次性跑出 4 组消融成绩并如实公布，绝不看 Test 错题回调阈值。
3. **指标精确定义（明确分母）**：
   - `Page Hit@5`：分母 = Test 可回答题总数 $N_{\text{ans}}$（约 34 题）；分子 = Top-5 至少命中 1 条正确 `(doc_id, page_no)` 且包含 `key_snippet` 的题数；
   - `MRR@5`：分母 = $N_{\text{ans}}$；分子 = $\sum 1 / \text{rank}_i$；
   - `Table Hit@5`：分母 = `table_numeric` 题数；
   - `Refusal Acc`：分母 = `unanswerable` 题数（约 6 题）；
   - `Faithfulness` & `Correctness`：分母 = $N_{\text{ans}}$，0/1 二值判分（先摘录原文证据句再判分，降低方差）。
4. **4 组核心消融矩阵**：
   - **Config A（基线）**：固定窗口 500 字（不保护表格）+ Hybrid RRF Top-5（无重排）
   - **Config B**：表格原子保护 + 父子切分 + Hybrid RRF Top-5（无重排）
   - **Config C**：固定窗口 500 字 + Hybrid Top-20 + 在线 Rerank Top-5
   - **Config D（生产默认）**：表格原子保护 + 父子切分 + Hybrid Top-20 + 在线 Rerank Top-5
5. **LLM Judge 人工校准**：
   - 分层随机抽 **30 条**生成结果由我本人盲评打 `0/1`，脚本计算**人工一致率与 Cohen's Kappa**写入 `eval/judge_calibration.md`；要求一致率 **≥ 85%** 方可用作全量评测并公开分歧样本。
6. **小样本量 README 诚实声明**：明确标注 Test 集 `N=40`（单题权重 2.5%），仅反映当前语料与题型下的趋势性差异，不主张大样本统计显著性，并附逐题归因。

---

### 4. 成本与可观测设计（SQLite `query_traces`）
每次 `/api/qa` 写入 1 行记录：`trace_id`、`created_at`、`query`、`company_filter`、`config_mode`、`bm25_ms`、`embed_ms`、`vector_ms`、`rerank_ms`、`llm_ms`、`total_ms`、`candidates_in`、`chunks_used`、`top1_rerank_score`、`rerank_degraded`、`refused`、`embed_tokens`、`prompt_tokens`、`completion_tokens`、`estimated_cost_cny`。
只提供 1 个 `GET /api/metrics/summary` 接口和页面底部极简耗时/成本条（如 `检索 120ms · 重排 180ms · 生成 1650ms | Tokens: 2,410 | 估算 ¥0.0042`），绝不上 Grafana/ELK。

---

### 5. 15 小时 3 周执行计划（5h / 周）

- **第 1 周（5h）：语料、离线解析切分与冻结标注集**
  - `1.0h`：选定 3 份原生年报 PDF + 3 张同源财务 CSV，核对来源条款，写 `data/MANIFEST.md`。
  - `2.5h`：实现 `pdf_parser.py`、`tabular_parser.py`、`chunker.py`（固定 vs 父子+表格原子保护），抽检 10 张复杂表格确认无错列丢行。
  - `1.5h`：编写 60 题标注集（20 Dev + 40 Test），锁定 `TEST_SET_LOCK.sha256` 并提交 Git。
  - **验收标准**：3 份 PDF + 3 份 CSV 零报错解析入库；10 张抽检表格 Markdown 完整；Test 集哈希已提交冻结。

- **第 2 周（5h）：两阶段检索精排、成本埋点与消融/校准**
  - `2.0h`：复用项目 1 LLM/Embedding/Chroma 模块，完成 `reranker.py`、`pipeline.py`（父块回溯 + `<untrusted_document>` 围栏）与 `query_traces` 落盘。
  - `1.5h`：仅在 20 题 Dev 集上调优参数；编写 `llm_judge.py` 并完成 30 条人工盲评校准（一致率 ≥ 85%）。
  - `1.5h`：在冻结 40 题 Test 集上一次性跑通 Config A~D 4 组消融实验（为控 5 元预算，生成+Judge 重点跑 Config A 与 Config D），产出报告。
  - **验收标准**：`judge_calibration.md` 一致率 ≥ 85%；4 组消融对比表与全分段耗时/费用记录全部由脚本自动产出。

- **第 3 周（5h）：极简前端、离线测试、单容器上线与封版**
  - `1.5h`：实现 `POST /api/qa`、`GET /api/docs`、`GET /api/metrics/summary` 与单页极简审阅台 `static/index.html`（提问 + 原文页码/表格高亮 + 耗时成本条）。
  - `1.5h`：编写 15~20 条全离线 `pytest`（表格不腰斩、父子映射一致性、Rerank 超时降级、间接提示注入围栏、Trace 落盘、限流边界）。
  - `2.0h`：纯 Python Dockerfile 部署到现有 2GB 阿里云 ECS（端口 `8001`），验证双容器总内存 < 1.3GB；撰写含实拍截图、小样本声明与「已知局限」的 `README.md`，发布 `v1.0.0`。

### 6. 进度落后时的严格砍范围顺序
1. **第 1 刀**：砍掉 CSV/Excel，仅保留 3 份含表格年报 PDF（README 如实说明）。
2. **第 2 刀**：砍掉前端聚合统计面板，仅保留单次请求耗时/Token 一行文本 + 页码原文展示。
3. **第 3 刀**：Config B/C 仅测检索指标，仅对 Config A 与 Config D 跑生成与 LLM Judge（省时间也省一半 API 费）。
4. **第 4 刀**：年报从 3 份缩至 2 份（约 500 页）。
- **死保底线（绝不可砍）**：表格保护+父子切分 vs 固定切分消融对比、事前冻结 Dev/Test 集、30 条人工校准 LLM Judge、全分段耗时与 Token 成本落盘。

---

## 五、新窗口第 1 轮启动清单（请新窗口 AI 照此开场）

请新窗口 AI 读完以上全部交接信息后，直接和我确认以下 3 件事即可开工第 1 周：
1. 确认新项目本地目录路径（建议 `D:\实习项目\finreport-rag`）并初始化 Git 仓库、`.gitignore`、`.env.example` 与基础分层目录；
2. 帮我确认最终选定的 3 家 A 股上市公司年报（原生数字文本 PDF）及配套 3 张财务指标 CSV 方案；
3. 先用其中 1 份年报的 20~30 页含表格样张调试 `pdf_parser.py` 与 `chunker.py`，确认解析无错列后再全量入库。
