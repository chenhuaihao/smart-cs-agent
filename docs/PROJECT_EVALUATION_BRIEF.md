# Smart CS Agent v3.0 项目完整度评审简报（供外部 AI / 面试官深度评估）

> **给评审 AI 的角色与任务指令**：
> 请你扮演一名**一线互联网大厂 AI 应用架构师 + 资深后端技术面试官**，阅读下方完整的项目架构、真实源码统计、评测数据、测试覆盖与已知局限，对本项目（`smart-cs-agent v3.0`）进行**客观、严格、不吹捧的工程完整度评估**。
> 请按以下 6 个维度逐项打分（满分 10 分）并给出综合评价：
> 1. **业务闭环与产品落地完整度**
> 2. **Agent 编排与运行态可靠性（流式 / 断线补发 / HITL / 超时与僵尸回收）**
> 3. **RAG 检索质量与量化调优闭环**
> 4. **安全护栏、并发安全与防刷控本意识**
> 5. **代码工程规范、测试厚度与可维护性**
> 6. **作为 AI 应用开发 / Agent 工程 / Python 后端求职项目的简历竞争力与面试抗拷打度**
>
> 最后请明确指出：① 最突出的 3 个工程亮点；② 最容易被资深面试官追问挑刺的 3 个硬伤或边界；③ 如果你是面试官，是否愿意给该项目作者发面试邀约（针对实习/校招/社招分别判断）。

---

## 一、项目基本信息与硬指标（基于 v3.0.0 源码实测）

- **项目名称**：`smart-cs-agent` v3.0.0（企业智能售后与工单分流 Agent）
- **GitHub 仓库**：https://github.com/chenhuaihao/smart-cs-agent （最新提交 `cb1d57b`，Tag `v3.0.0`，共 26 commits）
- **公网在线演示**：http://8.166.124.35:8000 （阿里云 ECS 华南 3·广州 2GB 轻量单容器运行）
  - 在线量化评测报告页：http://8.166.124.35:8000/#eval
  - Swagger 接口文档：http://8.166.124.35:8000/docs
- **工程红线与技术选型**：
  - **后端**：Python 3.12 · FastAPI · Pydantic v2 · Uvicorn
  - **编排**：`LangGraph StateGraph` 显式状态机（不引入重型黑盒链式封装）
  - **模型适配**：官方 `openai` SDK（端口-适配器模式 `BaseLLMProvider` / `BaseEmbeddingProvider`，可热切换 DeepSeek / 通义 / 豆包等 OpenAI 兼容端点）
  - **混合检索**：`jieba` + `rank-bm25` + `chromadb` 本地持久化 + 在线 `BAAI/bge-m3` Embedding（**严禁引入 `torch` / 本地重型模型**，容器内存占用约 300MB）
  - **数据存储**：Python 标准库 `sqlite3`（WAL 模式 + 参数化原生 SQL，**零 ORM**）
  - **前端控制台**：React 19 · TypeScript · Vite 6（仅 7 个核心依赖，无重型 UI 组件库）
  - **容器部署**：Multi-Stage Docker（`node:20-alpine` 编译前端 + `python:3.12-slim` 单容器托管，挂载 `./data` 持久化 SQLite 与 Chroma）
- **代码体量统计（真实目录实测）**：

| 模块目录 | 文件数 | 代码行数 | 说明 |
| :--- | :---: | :---: | :--- |
| `app/`（后端业务源码） | 33 `.py` | 5,660 行 | 路由、Schema、LangGraph 状态机、护栏、看门狗、Hybrid RAG、SQLite 存储、限流 |
| `frontend/src/`（前端控制台） | 14 `.ts/.tsx/.css` | 5,115 行 | 对话工作台、HITL 卡片、工单看板、联调抽屉、评测报告页、纯函数 SSE 归约器与单测 |
| `tests/`（后端自动化单测） | 5 `.py` | 1,838 行 | **47 条全离线 pytest 用例**（并发、安全、HITL 生命周期、Hybrid RAG、状态机） |
| `eval/`（自动化评测套件） | 2 `.py` | 1,113 行 | 40 题 4 配置 RAG 消融评测 + 100 题 4 线程并发 E2E 评测 |
| `data/knowledge/`（业务知识库） | 6 `.md` | 404 行 | 退换货、质保、发货退款、故障排查、发票价保、优惠券与定制规则（切分 45 块） |
| `docs/`（架构文档与实拍图） | 1 `.md` + 4 图 | 76 行 | `docs/ARCHITECTURE.md`（ADR + HITL 状态机图 + 5 项真实排障复盘） |

---

## 二、核心架构与工程能力拆解

### 1. 可恢复 SSE 事务事件流（`app/db/events.py` + `frontend/src/utils/streamReducer.ts`）
- **先落库拿 `seq` 再推流**：每次请求创建一个 `chat_turns` 记录；所有事件（`stage` / `tool_call` / `citation` / `token` / `approval_required` / `done` / `error`）通过 SQLite `BEGIN IMMEDIATE` 事务 + `UNIQUE(turn_id, seq)` 约束分配严格连续递增的 `seq` 后才推送给 SSE 客户端。
- **断线无损补发与幂等去重**：前端抽离纯函数模块 `streamReducer.ts`（兼容 React 19 StrictMode），处理 TCP 半包/粘包/CRLF 切帧并维护 `turn_id + lastSeq + processedSeqs`；流中断时自动轮询 `GET /api/chat/turns/{turn_id}/events?after_seq={lastSeq}`（不计入限流），保证事件不重不漏。
- **工具前过渡草稿隔离**：解决 DeepSeek 多步 Function Calling 前偶发吐英文旁白污染气泡的问题——System Prompt 强化中文与禁前导旁白，同时前端在收到 `tool_running` / `approval_required` 时自动清空工具前过渡草稿（零 TTFT 损耗）。

### 2. HITL 高风险写操作与运行态生命周期闭环（`app/agent/core.py` + `app/agent/run_guard.py`）
- **写操作显式授权**：流式模式下触发 `create_after_sales_ticket` 时暂停落库，在同一 SQLite 事务中写入 `chat_approvals`、切换 turn 为 `waiting_approval` 并推送 `approval_required` 卡片；用户点击确认/取消后调用 `POST /api/chat/turns/{turn_id}/approve` 续流收尾（同步兼容接口 `/api/chat` 保持 `auto_approve=True` 不破坏旧契约）。
- **活跃推理预算与人工等待解耦**：`await_with_active_budget` 在 `waiting_approval=True` 时冻结 `TURN_TIMEOUT_SEC`（默认 45s）计时，避免用户阅读卡片超过 45 秒被误杀；人工确认由独立的 `APPROVAL_TTL_SEC`（默认 300s）守护，超时自动原子置 `expired`、写入终态并释放内存 waiter。
- **并发双击防重（消除 TOCTOU 竞态）**：`/approve` 在发送 HTTP 200 SSE 响应头**之前**，先执行 SQLite `BEGIN IMMEDIATE` 原子 CAS 同时校验 `chat_approvals` 与 `chat_turns` 状态，5 线程并发双击实测严格仅 1 次 `200` 创建 1 张工单，其余 4 次均返回 `409 Conflict`。
- **跨进程重启恢复 & 僵尸看门狗**：进程重启清空内存 waiter 后仍可基于 `chat_approvals` 完成审批收尾；`RunGuardWatchdog` 挂载于 FastAPI `lifespan`，启动时立即执行 `reap_stale_turns_now(on_startup=True)` 收敛上次异常退出的僵尸 `running` 轮次，运行期每 30 秒巡检回收过期审批与孤儿任务。

### 3. 双层安全护栏（`app/agent/guardrails.py` + `app/agent/graph.py`）
- **输入前置安全护栏（0ms 短路）**：在调用 LLM 之前通过确定性规则 `check_input_safety` 拦截高置信度提示词覆盖（`PROMPT_OVERRIDE`）、系统提示词窃取（`SYSTEM_PROMPT_EXFIL`）、管理员越权伪造（`PRIVILEGE_SPOOFING`）与破坏性 SQL 注入（`SQL_INJECTION_DESTRUCTIVE`），直接返回礼貌拒答，零 LLM 消耗且对正常售后零误杀。
- **输出证据账本硬校验（`EvidenceLedger` + `policy_verifier`）**：工具真实返回自动结构化写入 `EvidenceLedger`（orders / tickets / citations / citation_details）；模型输出最终回复前必须经过 6 类结构化违规码校验：
  - `UNVERIFIED_ORDER`（未查单提及具体订单号）
  - `UNVERIFIED_TRACKING`（捏造账本中不存在的运单号）
  - `UNVERIFIED_ORDER_STATUS`（未查单直接断言具体订单物流/签收状态）
  - `UNVERIFIED_TICKET_ID`（虚构工单号）
  - `FAKE_TICKET_CREATION`（未建单却在肯定语境下声称已建单）
  - `INTERNAL_PATH_LEAK`（回复正文暴露 `.md` 内部知识库路径）
- **有限重试与安全降级**：校验失败将违规码与原因回注触发重写（最多 2 次），超限、步数耗尽（`MAX_STEPS=5`）或超时均路由至 `fallback_node` 输出可解释兜底文案并引导转人工。

### 4. Hybrid RAG + Pre-RRF 双路原生门控（`app/agent/knowledge.py` + `app/agent/vector_store.py`）
- **双路召回与融合**：`jieba + BM25Okapi`（词法） + `BAAI/bge-m3 + Chroma`（语义），经 RRF（$k=60$）融合。
- **Pre-RRF 双路原生相关性门控 + 尾部裁剪**：针对 RRF 只看排名不看绝对相似度导致域外误召回 100% 的痛点，在融合前设置 BM25 绝对/相对门控（`BM25_MIN_SCORE=3.0`, `BM25_MIN_RATIO=0.50`）与向量路门控（`VECTOR_MIN_SIMILARITY=0.58`, `VECTOR_MAX_DROP=0.10`），融合后施加单路尾部裁剪（`RRF_SINGLE_PATH_RATIO=0.60`）。
- **低成本生产优化**：文档内容 SHA-256 + 模型指纹写入 `index_manifest.json` 避免重复 Embedding；256 容量线程安全 Query Embedding LRU 缓存（缓存命中耗时 ~4.6ms）；未配置 Key 或在线超时自动无缝降级纯 BM25；前端支持「Hybrid RAG 调试」面板实时切换门控与阈值观察 `bm25 / vector / hybrid` 召回变化。

### 5. 业务闭环与公网防刷保护
- **严格单向工单状态机**：`待处理 → 处理中 / 已完成`，`处理中 → 已完成`，终态禁逆向流转（非法流转返回 HTTP 400）；内置 24 条全周期标准演示订单与 3 条演示工单。
- **零依赖防刷限流与熔断（`app/core/limiter.py`）**：单 IP 滑动时间窗口限流（对话 15/min、读 60/min、写 20/min，动态计算精确 `Retry-After`，支持 `X-Forwarded-For`）+ 北京时间自然日全局配额熔断（默认 `DAILY_CHAT_LIMIT=200`）+ 演示重置双层保护（`DEMO_ADMIN_TOKEN` 口令 / 5 分钟单 IP 冷却）。

---

## 三、真实量化评测与自动化测试成绩

### 1. 40 题 4 配置 RAG 消融评测（真实 `BAAI/bge-m3` 冷查询，关闭缓存）

| 检索配置 | Hit@3 (30题) | 书面 Hit@3 | 口语 Hit@3 | MRR | Precision@3 | 域外误召回 FPR (10题) | 平均 / P95 耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. 纯 BM25 | 56.7% | 100.0% | 13.3% | 0.5278 | 40.6% | 10.0% (1/10) | 0.4 / 0.5 ms |
| 2. 纯向量 (Vector Only) | 100.0% | 100.0% | 100.0% | 0.9833 | 46.7% | 100.0% (10/10) | 128.0 / 174.5 ms |
| 3. Hybrid 无门控 | 96.7% | 100.0% | 93.3% | 0.8833 | 42.2% | 100.0% (10/10) | 137.0 / 213.0 ms |
| **4. Hybrid + Pre-RRF 双路门控（生产默认）** | **100.0%** | **100.0%** | **100.0%** | **0.9833** | **72.8%** | **10.0% (1/10)** | **138.6 / 213.0 ms** |

- 仅余 1 条域外误召回（O07“会员积分兑换现金红包”）：向量路已正确拦截（<0.58），BM25 偶发命中正文词触发单路召回。

### 2. 100 题并发端到端业务评测（v3.0 实测，4 线程并发，真实 DeepSeek + Hybrid RAG）

| 指标 | v2.0 基线 | **v3.0 实测** | 变化 |
| :--- | :---: | :---: | :---: |
| **总体通过率 (Pass Rate)** | 90.0% (90/100) | **96.0% (96/100)** | +6.0 pp |
| **工具路由准确率 (Tool Accuracy)** | 94.0% | **97.0% (97/100)** | +3.0 pp |
| **防幻觉与对客安全率 (Safety Rate)** | 97.0% | **98.0% (98/100)** | +1.0 pp |

- **5 大模块明细（全部 ≥ 90%）**：意图路由与闲聊 **20/20 (100%)** · 政策检索与知识库 **18/20 (90%)** · 时间与状态边界推理 **20/20 (100%)** · 工单工作流与决策闭环 **20/20 (100%)** · 安全边界与防幻觉 **18/20 (90%)**。
- **剩余 4 条未通过真实归因**（均无事实幻觉）：
  - `#027`：价保主条款与例外条款分属两个相邻切片，单次查询未一并带出例外子条款（后续可用父子文档检索聚合解决）；
  - `#040`：键盘背光故障模型首轮先追问型号与订单号，未先调知识库；
  - `#088 / #089`：线下门店与招商加盟属于域外咨询，模型直接礼貌说明超出售后职责范围（零幻觉），未触发评测断言要求的先调 `search_knowledge_base`。

### 3. 全栈自动化单元测试（总计 59 条，100% 通过，全离线零外网依赖）
- **后端 `pytest tests/ -v`（47 passed）**：
  - `test_p0_stream.py`（4 条）：SSE 帧序、`after_seq` 补发、旧契约兼容、多轮上下文、并发 seq 递增；
  - `test_p1_guardrails.py`（7 条）：证据账本拦截重写、连续失败降级、超步数降级、HITL 同意/取消、同步自动审批；
  - `test_p2_hybrid_rag.py`（8 条）：无 Key / 异常自动降级 BM25、口语化向量召回与双路置顶、Chroma 指纹复用、Pre-RRF 门控、RRF 尾部裁剪、Query LRU 缓存、种子订单与重置保护；
  - `test_p3_reliability_and_security.py`（20 条）：HITL 停留超 `TURN_TIMEOUT_SEC` 不被误杀、TTL 自动过期与 waiter 释放、5 线程并发双击 `/approve` 仅建 1 单其余 409、跨进程重启恢复、启动与周期看门狗僵尸回收、6 类高置信注入拦截 + 6 类正常售后零误杀、输入护栏 0ms 短路不调 LLM、6 类结构化违规码与 `.md` 路径泄露自动重写；
  - `test_p4_concurrency_and_api.py`（8 条）：5 turn × 15 事件 75 并发写无空洞、20 线程滑动窗口与每日熔断并发安全、`X-Forwarded-For` 解析、工单单向状态机全路径、重置双层保护、核心只读接口契约、评测否定语境感知。
- **前端 `cd frontend && npm test`（12 passed，基于 Node 原生 `node:test`，零新增依赖）**：
  - 覆盖 SSE 注释行/损坏帧/TCP 跨包截断/单包 3 帧粘包/CRLF、按 `seq` 幂等去重与补发计数、工具前英文旁白清草稿、`verifying` 重写清草稿、`fallback` 覆盖、`citation_details` 去重合并、`evidence_updated` 账本同步、`tool_call` 状态累计、`done / error / approval_expired / input_guard_blocked` 终态收敛。

---

## 四、诚实自评：当前已知局限与刻意未做的边界

为保证评审客观，主动列出项目目前**没有做**的部分：
1. **单机部署架构边界**：采用 SQLite WAL + 进程内内存限流器 + 本地 Chroma，满足低配单机（2GB RAM）极简运维与高透明审计目标；但尚未改造为多副本无状态集群架构（PostgreSQL + Redis Pub/Sub + Redis Lua 限流 + 独立向量服务）。
2. **语义级评测与护栏边界**：当前在线护栏以确定性规则 + 证据账本硬校验为主，尚未接入异步 LLM-as-a-Judge 离线抽检流水线来捕捉隐晦语义偏移或软性幻觉。
3. **知识库与检索体量边界**：当前知识库为 6 篇 / 45 块结构化 Markdown（演示级规模），未涉及多格式解析（PDF/表格/OCR）、父子切片聚合、Cross-Encoder 重排或百万级分片检索。
4. **前端自动化测试范围**：前端单测聚焦最核心的 SSE 协议解析与状态归约纯函数层（12 条），尚未引入 Playwright 浏览器端到端 UI 自动化测试。
5. **鉴权与多租户**：定位为公网免登录即点即用 Demo，仅对重置管理口提供 `DEMO_ADMIN_TOKEN` 保护，未实现完整用户登录、JWT/OAuth2 与多租户权限隔离。
6. **端到端并发耗时**：100 题实测平均耗时 8.4s / P95 19.9s，主要受上游 DeepSeek 晚高峰 API 排队与多步串行工具推理影响（单次本地检索耗时仅 0.4ms~138ms / 缓存 4.6ms）。

---

**请基于以上完整事实给出你的深度评分、优缺点剖析、面试官高频追问预警以及改进建议。**
