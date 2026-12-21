# 00. 2026 实时多模态与全双工大模型全景综述

[← 专题总览](../README.md) · [下一篇：01 Moshi & PersonaPlex →](01_moshi_and_personaplex.md)

> **调研基准日**：2026 年 12 月 21 日（2026.12.03 首版，2026.12.21 增补 **OpenAI GPT-Live-1.2**）  
> **核心触发事件**：OpenAI 于 **2026 年 12 月 18 日** 发布原生全双工音视频模型 **GPT-Live-1.2**（及纯语音版 **GPT-Live-1.2 Quip**）；此前 Google 发布 **Gemini 4 Live** 与 **Gemini 4 Live Translate**（12 月 2 日），阿里通义发布 **Qwen-Audio-3.1-Live**（11 月 30 日）。实时交互大模型全面进入「全双工音视频 + 快慢双系统 + 主动视听感知」的第四代竞争周期。

---

## 一、 核心结论与 2026 年四大范式转折

过去两年间，“Live 模型”（实时语音及音视频交互大模型）完成了从技术演示到规模化生产的跨越。截至 2026 年底，行业呈现出四个清晰的分水岭特征：

1. **从“对讲机半双工”全面跨入“原生全双工（Full-Duplex）”**  
   早期依赖端点检测（VAD）做轮次切分的架构正在退场。2026 年下半年的旗舰新品（OpenAI GPT-Live、阿里 Qwen-Audio-3.1-Live、字节 SeedRealtime、阶跃 StepAudio 3、面壁 MiniCPM-o 4.5、NVIDIA PersonaPlex 等）普遍支持**同时听与说**，模型在连续时间轴上自主决定插话、停顿、附和（Backchanneling，如“嗯”“对”）与即时让出话语权。
2. **“快慢双系统”破解了「低延迟 vs. 高智商」的根本悖论**  
   过去原生语音模型面临两难：响应快则逻辑弱、工具调用频频出错；开启深度推理则语音陷入尴尬冷场（Dead Air）。2026 年 Q3–Q4 行业收敛出两大解法：
   - **单模型异步可调思考**（代表：Google **Gemini 4 Live** 的 `thinking_level`、阶跃 **StepAudio 3** 的“边想边说”）；
   - **前后端解耦双模型委派**（代表：OpenAI **GPT-Live**、阿里 **Qwen-Audio-3.1-Live**，轻量全双工前端保对话流畅，后台静默调度前沿推理模型或企业 Agent 干重活）。
3. **从“被动听觉对话”迈向“主动音视频感知（Proactive Omni）”**  
   以 **OpenAI GPT-Live-1.2**（原生全双工摄像头/屏幕共享，ProactiveVideoQA 52.3）、**Gemini 4 Live 的 Proactive Video**、字节 **SeedRealtime**、面壁 **MiniCPM-o 4.5** 为代表，模型不再等待用户发问，而是持续观察摄像头或屏幕流并在画面发生关键变化时主动开口提醒——这直接对应 2026–2027 年 **AI 智能眼镜与随身硬件** 的爆发窗口。
4. **商业模式分化：从纯 Token 计费演进为“按时长 + 算力分层”**  
   实时流场景中，纯音频 Token 计费难以预测成本。OpenAI GPT-Live-1.2（纯语音活跃 \$0.05/分钟、音视频活跃 \$0.07/分钟、待机 \$0.02/分钟）、阿里 Qwen-Audio-3.1-Live（按活跃连接秒计费，约 \$1.70–\$2.56/小时）、xAI Grok Voice 3.0（\$0.08/分钟）纷纷采用**时长计费**；而 Google Gemini 4 Live 与 Amazon Nova 2.5 Sonic 则凭借极低的 Token 单价（Gemini 音频输入折合约 \$0.005/分钟）主打极致性价比。

---

## 二、 什么是 Live 模型？四代技术架构演进

“Live 模型”并非单指某一种网络结构，而是围绕**亚秒级交互、自然韵律、打断控制、跨模态时序对齐与工具执行**演化出的四代技术路线：

```mermaid
flowchart TD
    G1["第一代：串行级联管线 (ASR -> LLM -> TTS，延迟 800ms-2s+)"] --> G2["第二代：半双工原生 S2S (统一音文 Token + VAD 切分)"]
    G2 --> G3["第三代：原生全双工 (并行双轨/交错流，边听边说、自然打断)"]
    G3 --> G4A["第四代路线 A：单模型异步思考 (Gemini 4 Live / StepAudio 3)"]
    G3 --> G4B["第四代路线 B：前后端解耦协同 (GPT-Live / Qwen-Audio-3.1-Live)"]
```

### 四代路线的工程取舍

| 演进阶段 | 核心机制 | 核心优势 | 核心瓶颈 | 2026 代表方案 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 优化串行级联** | 超低延迟流式 ASR + 强 LLM + 流式 TTS + 专用 Harness | 逻辑上限最高、幻觉可控、易接企业编排 | 副语言信息（情绪、停顿、笑声）在转写中损耗 | Cartesia Managed Agents、ElevenAgents、Mistral Voxtral 3、Claude Voice |
| **2. 半双工原生 S2S** | 音频直入统一模型，端到端输出语音 Token，靠 VAD 判停 | 保留情绪与音色表现力、架构简洁 | 复杂噪音易误打断；深度推理会导致冷场 | GPT-Realtime 2/2.1、Gemini 2.5/3.1 Live、Amazon Nova 2.5 Sonic、GLM-Realtime |
| **3. 原生全双工** | 双向连续音频流并行建模，取消硬性轮次切分 | 最接近真人的对话节奏、支持抢话与附和 | 纯小参数端侧/轻量全双工模型推理深度有限 | Kyutai Moshi、NVIDIA PersonaPlex-7B、SeedRealtime、MiniCPM-o 4.5 |
| **4. 快慢双系统 Live** | 全双工/超低延迟交互层 + 异步深度思考或后台模型委派 | **同时兼得亚秒级响应与复杂多步 Agent 任务能力** | 状态同步复杂、长视频流上下文与会话时长仍受限 | **Gemini 4 Live**、**GPT-Live-1.2**、**Qwen-Audio-3.1-Live**、**StepAudio 3 Realtime** |

> [!TIP]
> **一个反直觉的 2026 现实**：串行级联架构并没有被端到端 S2S 彻底淘汰。在企业客服等强流程、强合规场景中，借助 SSM（状态空间模型）TTS 与深度协同设计的 Agent Harness，**优化级联方案（如 Cartesia Managed Agents）仍在盲测榜（Speech Agent Arena）名列前茅**。

---

## 三、 焦点剖析：Google Gemini Live 演进与 Gemini 4 Live

Google 是目前在**原生音视频全模态 Live API** 生态上迭代节奏最密、软硬协同最完整的厂商。

### 1. Gemini Live 产品演进时间线（2025–2026）

```mermaid
flowchart TD
    T1["2025.04 - Gemini 2.0 Flash Live (实时双向语音起步)"] --> T2["2025.12 - Gemini 2.5 Flash Native Audio Preview"]
    T2 --> T3["2026.03 - Gemini 3.1 Flash Live (响应速度与对话优化)"]
    T3 --> T4["2026.09 - Gemini 3.8 Live (拆分普通版与深度思考版)"]
    T4 --> T5["2026.12.02 - Gemini 4 Live 与 Live Translate (统一端点 + 0.39s 首音 + 主动视频)"]
```

### 2. Gemini 4 Live（`gemini-4-live`）五大核心升级

2026 年 12 月 2 日发布的 **Gemini 4 Live** 将此前 Gemini 3.8 Live 拆分的标准对话端点与扩展思考端点合二为一，带来全面跃升：

- **首音延迟压缩至 0.39 秒**：Time-to-First-Audio（TTFA）降至 **0.39 秒**，较前代 Gemini 3.8 Live 提速超 3 倍。
- **单端点可调异步思考（`thinking_level`）**：开发者可在同一 WebSocket 连接中动态指定 `MINIMAL`、`LOW`、`MEDIUM`、`HIGH`。日常闲聊保持极速首音；面对复杂检索与工具调用时，模型会先口头即时承接用户，同时在后台并行完成多步推理。在权威语音 Agent 基准 **τ-Voice v2** 上，高思考模式得分跃升至 **79.6%**（前代 Gemini 3.8 Live 为 65.1%）。
- **Proactive Video（主动视频感知）**：支持连续音频、图像、视频、文本输入（128K 输入上下文 / 64K 最大输出）。开启 Proactive Video 后，模型可实时观察摄像头或屏幕共享画面，在场景出现关键变化时**主动开口提示**，无需用户先发问。
- **硬件级回声消除与智能眼镜落地**：内置 **Automatic Echo Reduction（自动回声消除）**，专为扬声器外放与穿戴设备防自激回声优化，同步覆盖 Gemini App、Search Live、Google Meet 及将于 2026 年 12 月 10 日面世的智能眼镜生态。
- **大规模音色生态与动态会话控制**：AI Studio / Live API 开放 **2,000+ 预设音色**与高阶合规音色复刻，新增 `send_context_update` 接口支持在不断开 WebSocket 的前提下热更新系统指令与工具集。
- **成本与工程限制**：保持与前代持平的激进定价——音频输入 **\$3.00 / 1M tokens**（约 \$0.005/分钟）、音频输出 **\$12.00 / 1M tokens**（约 \$0.018/分钟）、图像/视频输入 **\$1.00 / 1M tokens**（约 \$0.002/分钟）、文本输入 \$0.75 / 输出 \$4.50。不过当前单次会话仍有硬性时长上限：**纯音频 15 分钟，引入视频流后为 2 分钟**。

### 3. 同场专精模型：Gemini 4 Live Translate（`gemini-4-live-translate`）

针对跨语言同声传译痛点推出的专用实时语音翻译模型：
- 覆盖 **70+ 种语言（4,900+ 语言对）**，支持对话中途自由切换语种；
- 首字翻译延迟从 3 秒以上缩短至 **2 秒以内**；
- 保留原说话人的音色相似度、语调与停顿节奏，显著抑制长对话中的“音色漂移”，同样内置自动回声消除（16K 输入 / 32K 输出上下文）。

---

## 四、 市面主流 Live 模型阵营全景盘点

### （一） 海外闭源大厂阵营

#### 1. OpenAI：双轨并进——`GPT-Realtime 2.1` 与 `GPT-Live-1.2`
OpenAI 在 2026 年将实时交互体系清晰拆分为两条 API 路线，外加专用工具模型：
- **Token 计费多模态路线（`gpt-realtime-2` / `gpt-realtime-2.1`）**：2026 年 5 月发布 2.0、7 月升级 2.1（含 `-mini` 轻量版）。原生端到端处理音频、文本与图像输入，支持可配置推理深度与 SIP 电话桥接。定价偏高：旗舰 `gpt-realtime-2.1` 音频输入 **\$32 / 1M**（缓存命中 \$0.40）、音频输出 **\$64 / 1M**；`mini` 版为音频输入 \$10 / 输出 \$20。
- **全双工时长计费路线（`GPT-Live-1` → `1.1` → `GPT-Live-1.2`）**：2026 年 7 月推出初代 `GPT-Live-1`（9 月开放 API）、11 月 19 日迭代 1.1（纯语音多语种/抗噪与待机计费），并于 **2026 年 12 月 18 日** 正式发布旗舰 **`GPT-Live-1.2`** 与轻量纯语音版 **`GPT-Live-1.2 Quip`**（服务 ChatGPT Free/Go 档位，不开放 API）：
  - **原生全双工音视频 + 屏幕共享**：1.2 最大的跨越是将全双工从纯音频扩展至实时摄像头与手机屏幕共享，同一条 WebRTC 会话（`/v1/live/sessions`）内可同时听、说、看并动态开关视频流；新增 **Instant Connect** 预建连能力消除冷启动握手延迟，API 扩展至约 40 种音色 / 11 种语种。
  - **严格前后端零权限解耦**：OpenAI 文档明确规定，前端模型 **`gpt-live-1.2` 不能直接调用任何工具/API**，仅保留 **继续对话 / 结束通话 / 向后台委派（delegate）** 三类动作。开发者可在 **Responses Delegation**（OpenAI 托管后台推理模型执行搜索与工具，结果回灌语音流）与 **Client Delegation**（应用侧拦截委派事件，自由路由至自有模型、Agent 或业务状态机，完全掌控权限与风控）之间按需选择。
  - **精细节奏控制（`speech_eagerness`）**：将“模型多积极地插话/接话”暴露为 API 原生参数，替代脆弱的客户端静音阈值 VAD。
  - **按分钟时长计费（按秒结算）**：纯语音活跃 **\$0.05/分钟**，音视频活跃 **\$0.07/分钟**（仅在开启摄像头/录屏期间加收 \$0.02/分钟），WebRTC 待机 **\$0.02/分钟**；后台委派模型与工具调用按标准 Token 另行计费。音频输出内置 SynthID 水印。
  - **评测表现与延迟取舍**：官方报告在 5 项视频基准中 4 项居首/并列第一（**ProactiveVideoQA 52.3**，WEB+EGO 子集 **50.6**，高于 Gemini 4 Live 的 49.8 与 Gemini Live Duplex 1 的 37.7）；5 项语音基准中 4 项居首/并列第一（**AudioAgentBench 15 模型中排名 #1，93.5% checks passed**；$\tau$-Voice 2.0 复杂 Agent 档位达 **89.1%–93.5%**）。不过第三方实测（Artificial Analysis 及开发者 API 实测）中位首音延迟（TTFA）约 **1.27s–1.40s**，在开启深度后台委派时明显偏向以首音延迟换取复杂任务完成率。
  - **System Card 信号与 `[未公开]` 边界**：参数规模、底层音频表征（离散 Codec vs. 连续 Mel/Flow）、内部时钟步长、视觉帧率/压缩细节均 **`[未公开]`**。但 System Card 披露：`GPT-Live-1.2` 的**独立语音前端**首次在 OpenAI Preparedness Framework 生化维度触及 **“High”** 风险线（说明前端本身已具备相当高的世界知识密度）；同时官方坦承实时视觉在快速运动、小字识别、物理危险及时预警和任务完成判定上仍存在盲区，并配套离线抽帧安全审核。
- **专精实时分支**：同步提供 `GPT-Realtime-Translate`（70+ 语种输入 → 13 语种实时语音输出）与 `GPT-Realtime-Whisper`（超低延迟流式字幕/转写）。

#### 2. xAI：Grok Voice 3.0（Voice Agent API）
- **发布与定位**：2026 年 10 月 14 日升级至 **Grok Voice 3.0**，脱胎于 Grok App 语音与 Tesla 车载语音基础设施。
- **技术特点**：原生端到端 S2S，亚秒级响应；WebSocket 协议**高度兼容 OpenAI Realtime 规范**，现有客户端与 LiteLLM/Pydantic-AI 等生态迁移门槛极低；原生内置 X 平台实时检索、Web 搜索及自定义 JSON 工具调用，独立 TTS 支持笑声、耳语、停顿等表现力标签。
- **定价**：音频流 **\$0.08/分钟**（约 \$4.80/小时），服务端工具调用约 \$0.025/次，可选电话号码绑定约加 \$0.01/分钟。

#### 3. Amazon AWS：Amazon Nova 2.5 Sonic
- **发布与定位**：2026 年 10 月 5 日在 Amazon Bedrock 正式 GA，主打企业级大规模语音客服（Contact Center / IVR）、教育口语陪练与多 Agent 协作。
- **技术特点**：原生 S2S 模型，具备 **256K 超大上下文窗口**、强化的异步工具调用与多步指令遵循，深度集成 **Amazon Bedrock AgentCore** 与 AWS 安全合规体系，覆盖 7 种主流语言。
- **定价**：沿用 Nova 2 Sonic 极具攻击性的企业级费率基准（基础档约 \$0.33 / 1M 输入、\$2.75 / 1M 输出，按音文流动态核算）。

#### 4. Anthropic（Claude）与 Meta 的差异化路径
- **Anthropic（Claude）**：截至 2026 年底仍未开放原生端到端 S2S API，其 Web/移动端 Voice Mode 与开发者工具 **Claude Code `/voice`** 均采用流式转写 + 强模型（Sonnet/Opus）+ TTS 的级联方案，优先保障代码与复杂推理的准确性而非全双工聊天拟人度。
- **Meta**：在消费端（Muse AI Agent App 等）上线超低延迟打断的 **Meta AI Live Voice** 并叠加 **Muse Realtime Avatar** 实时驱动虚拟形象，主攻社交与智能穿戴体验；开源社区则围绕 Llama 生态与 `llama.cpp` 组装本地实时语音方案。

---

### （二） 国内闭源与全模态大厂阵营

国内厂商在中文语境、情绪表现力、方言适配、全双工音视频与硬件落地上进展极快，几乎与海外同步步入第四代架构：

#### 1. 阿里通义（Qwen）：双线齐发——`Qwen-Audio-3.1-Live` 与 `Qwen3.5-Omni`
- **Qwen-Audio-3.1-Live（2026 年 11 月 30 日发布）**：专为实时语音通话与 Agent 打造的托管式**全双工交错双流模型**。架构思路与 OpenAI GPT-Live 异曲同工：提供 **Client Mode**（由客户端执行工具）与 **Responses Mode**（由阿里云百炼 Model Studio 后台并发调度强推理模型或自定义 Agent，前端全双工语音保持自然互动并播报进度）。按活跃秒计费：**北京区约 \$0.000471/秒（\$1.70/小时），新加坡区 \$0.00071/秒（\$2.56/小时）**，极具商业化性价比。
- **Qwen3.5-Omni（2026 年 3 月底发布）**：原生全模态旗舰（文本/图像/音频/视频输入，流式文本/语音输出），采用混合注意力 MoE **Thinker-Talker** 架构，支持 **256K+ 长上下文**（可原生理解 10 小时以上音频或 400 秒以上 720p 音视频），提供 Plus/Flash/Light 与 **Qwen-Omni-Realtime** 低延迟 WebSocket/WebRTC（兼容 SIP 电话网关）端点。需注意 **Qwen3.5-Omni 目前为闭源托管 API**，而前代 **Qwen3-Omni** 为 Apache 2.0 开源权重。

#### 2. 字节跳动（Seed / 豆包）：豆包实时语音大模型 & `SeedRealtime`
- **产品演进**：豆包 App 在国内最早实现大规模 C 端端到端实时语音全量商用；2026 年 8 月，字节 Seed 团队推出原生音视频全双工模型 **SeedRealtime**。
- **核心亮点**：将声音、画面、时序与表达统一在同一端到端框架内，实现“边看、边听、边说”。不仅具备行业标杆级的中文情商、方言模仿、情绪承接与类同传级低延迟，还能结合持续视觉画面消解同音歧义、动态判断停顿与对话节奏。

#### 3. 阶跃星辰（StepFun）：`StepAudio 3 Realtime`
- **发布与定位**：2026 年 9 月推出 StepAudio 3 全家桶（Realtime / Gen / ASR / TTS）。
- **核心亮点**：**原生全双工对话**，精准区分用户的自然停顿、随口附和与真实打断；具备**自适应推理与“边想边说”能力**，复杂任务自动拉升思考深度而不冷场；内置 VAD、上下文感知 ASR、Web 搜索与 Function Calling。其底层的 12.5Hz RVQ 离散自回归音频建模还支撑了高质量音效、情绪精控与 3 秒音色复刻。

#### 4. 智谱 AI（Z.ai）：`GLM-Realtime` / `GLM-Realtime-Flash`
- **定位与亮点**：主打实时双向音视频流理解、屏幕共享、Function Calling 与多语言 SDK（Python/Go/TS WebSocket）。2026 年持续优化低延迟轻量档，并具备多分钟会话记忆与极具辨识度的**实时清唱能力**，在国产 AI 智能眼镜、AIPC 及陪伴硬件生态中落地广泛。

#### 5. 商汤与 MiniMax
- **商汤日日新（SenseNova）**：推出融合理解与生成的原生多模态架构 **SenseNova-U1**（Mixture-of-Transformers）及面向实时交互与定制音色的 **InteractiveOmni** 系列。
- **MiniMax**：虽非主打端到端音视频 Live 模型，但其 **Speech 2.8（HD / Turbo）** 在实时语音基础设施中极具统治力——Turbo 版首字节延迟（TTFB）**< 200ms**、24kHz 原生 PCM 流直连 LiveKit/Pipecat、支持 40+ 语种与 `(laughs)`/`(sighs)` 等细粒度情感事件，是级联型 Voice Agent 的顶级发声底座。

---

### （三） 开源、端侧全模态与垂直语音 Agent 新势力

除了巨头大厂，2026 年的开源端侧模型和垂直创业公司正从**隐私部署**与**垂直指标极限**两个方向发起猛攻：

#### 1. 开源与端侧 Live 模型四大代表
- **面壁智能 MiniCPM-o 4.5（2026 年 2 月开源）**：**9B 端侧全双工全模态标杆**（基于 Qwen3-8B + SigLip2 + Whisper-medium + CosyVoice2）。独创 **Omni-Flow 流式并发架构**，视听输入流与文语输出流并发无互锁，支持离线/本地部署、语音克隆与**主动视听提醒（Proactive Reminding）**，是手机、车载与 IoT 隐私硬件的首选开源底座。
- **NVIDIA PersonaPlex-7B（2026 年 1 月开源权重）**：7B 原生全双工 S2S 模型，核心创新是**混合提示词（Hybrid Prompts）**——用文本 Prompt 精准定义角色人设与规则，同时用音频样本克隆音色，天然支持自然插话与附和，已无缝接入 LiveKit 等实时框架。
- **Kyutai Moshi**：法国开源实验室 Kyutai 打造的开源全双工先驱（7B Helium 骨干 + Mimi 流式神经音频编解码器），以 **Inner Monologue（内心独白时间对齐文本前缀）** 机制实现 **< 200ms 延迟**，支持 PyTorch/Candle/MLX 本地运行。
- **Mistral Voxtral 3 Realtime**：凭借因果音频编码器与 **Delayed Streams Modeling（DSM）**，实现 **< 500ms 延迟**且精度媲美离线 Whisper 的原生流式 ASR，并配套 Mistral 推理模型与 Voxtral TTS 构成高性价比企业语音 Agent 全栈。

#### 2. 垂直语音原生与托管 Agent 平台（以及行业洗牌信号）
- **Phonic（Phonic-1 / 1.1）**：原生端到端 S2S 黑马，登顶 **Artificial Analysis Speech-to-Speech Index 第一名**。独门绝技是能在**用户话还没说完时就提前触发工具调用（Mid-utterance Tool Calling）**，并充分捕捉说话人的犹豫与语气变化，原生适配 LiveKit。
- **Cartesia（Managed Agents）**：依托自研状态空间模型（SSM）打造的 **Sonic TTS** 与 **Ink STT**，将语音生成与 Agent 控制框架深度协同设计，首秀即以 **1115 Elo 夺得 Artificial Analysis Speech Agent Arena 榜首**，平台基础费低至约 **\$0.03/分钟**。
- **ElevenLabs（ElevenAgents）**：从语音合成王者进化为全渠道企业语音 Agent 平台（覆盖 Web、App、Twilio/Genesys 电话网），结合 **Scribe v2 Realtime** 低延迟转写与约 200ms 打断响应，支持自选 LLM 的 Custom 模式与 Realtime 模式，已在 Klarna、德国电信等巨头规模落地。
- **Sesame（CSM）**：聚焦消费级 **“Voice Presence（声音临场感）”** 的明星创业公司（Maya/Miles 等角色），专攻副语言微表情、心理舒适度、跨端长程记忆与 MCP 工具连接，并正积极布局消费级智能眼镜硬件。
- **洗牌警示——Hume AI 退场**：曾以情感语音分析与低延迟著称的 **Hume AI** 宣布**逐步关停 EVI（Empathic Voice Interface）与 TTS API**（转向新工作流）。这释放出明确信号：当大厂全双工模型原生具备情绪感知与强推理能力后，单纯依靠“情绪识别差异化”的垂类 API 已难以为继。

---

## 五、 主流 Live 模型全景横向对比矩阵

| 模型 / 平台 | 厂商 | 最新版本时间 | 核心模态（输入 → 输出） | 双工与架构路线 | 异步思考 / 后台委派 | 延迟 / 核心指标亮点 | 开源 / 计费模式参考 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Gemini 4 Live** | Google | 2026.12.02 | 音+视+图+文 → 音+文 | 单模型统一端点 + 主动视听 | **支持**（`thinking_level` 4 档） | 首音 **0.39s**；τ-Voice v2 **79.6%**；Proactive Video；2000+ 音色 | 闭源 API；音频入 \$3 / 出 \$12 / 1M（约 \$0.005–0.018/分） |
| **Gemini 4 Live Translate** | Google | 2026.12.02 | 音频 → 翻译音频+文本 | 专精实时语音同传 | 不适用（专精同传） | 70+ 语言；首字延迟 **< 2s**；防音色漂移 + 回声消除 | 闭源 API（16K 入 / 32K 出） |
| **GPT-Live-1.2** | OpenAI | 2026.12.18 | 音+视+屏幕双向流（另含纯语音版 Quip） | **原生全双工音视频 + 前后端零工具权限解耦** | **支持**（Responses / Client Delegation） | ProactiveVideoQA **52.3**；AudioAgentBench **93.5% #1**；`speech_eagerness`；实测 TTFA ~1.27–1.40s | 闭源 API；语音 **\$0.05/分**・音视频 **\$0.07/分**・待机 **\$0.02/分** + 后台 Token |
| **GPT-Realtime 2.1** | OpenAI | 2026.07 | 音+图+文 → 音+文 | 原生端到端 S2S（含 mini） | 支持可调推理力度 | GPT-5 级推理、SIP 电话原生接入、亚 300ms 延迟 | 闭源 API；旗舰音频入 \$32 / 出 \$64 / 1M（mini \$10/\$20） |
| **Qwen-Audio-3.1-Live** | 阿里通义 | 2026.11.30 | 语音双向流 | **原生全双工交错双流** | **支持**（Responses Mode 委派） | 前端保流畅、后台跑自定义 Agent；高性价比 | 闭源托管；按秒计费 **\$1.70–\$2.56/小时** |
| **Qwen3.5-Omni** | 阿里通义 | 2026.03 | 音+视+图+文 → 音+文 | Hybrid-Attention MoE Thinker-Talker | Thinker-Talker 协同 | **256K+ 上下文**（10h 音频/400s 视频）；Realtime/SIP 接口 | 3.5 为闭源托管（前代 Qwen3-Omni 为 Apache 2.0 开源） |
| **SeedRealtime** | 字节跳动 | 2026.08 | 音+视+文 → 音+文 | **原生音视频全双工** | 端到端统一时序建模 | “边看边听边说”、中文情商/方言与对话节奏顶尖 | 闭源（字节 Seed / 豆包与火山引擎生态） |
| **StepAudio 3 Realtime** | 阶跃星辰 | 2026.09 | 语音双向（+生态全模态） | **原生全双工 + 自适应推理** | **支持**（“边想边说”） | 精准区分停顿/附和/打断；12.5Hz RVQ 语音生成生态 | 闭源 API（部分组件与技术报告开放） |
| **Grok Voice 3.0** | xAI | 2026.10.14 | 语音双向流 | 原生端到端 S2S | 内置搜索与服务端工具 | OpenAI Realtime 协议兼容；原生 X/Web 搜索；车载验证 | 闭源 API；**\$0.08/分** + \$0.025/工具任务 |
| **Amazon Nova 2.5 Sonic** | AWS | 2026.10.05 | 语音双向流 | 原生端到端 S2S | 支持异步工具调用 | **256K 上下文**；Bedrock AgentCore 企业级合规 | 闭源 Bedrock；基准约 \$0.33 入 / \$2.75 出 / 1M |
| **GLM-Realtime** | 智谱 AI | 2026 迭代 | 音+视+屏幕 → 音+文 | 端到端实时音视频交互 | 支持 Function Calling | 多语言 SDK；特色实时清唱；适配眼镜与陪伴硬件 | 闭源 API（含 Flash 轻量版） |
| **MiniCPM-o 4.5** | 面壁智能 | 2026.02 | 音+视+文 → 音+文 | **9B 端侧并发流全双工** | 本地轻量化协同 | Omni-Flow 无互锁并发；主动视觉提醒；离线隐私 | **开源权重**（Hugging Face / Ollama） |
| **PersonaPlex-7B** | NVIDIA | 2026.01 | 语音双向流 | **7B 原生全双工 S2S** | 轻量本地对话 | 混合提示词（文本人设 + 音频克隆）；适配 LiveKit | **开源权重**（可本地部署） |
| **Phonic-1 / 1.1** | Phonic | 2026 | 语音双向流 | 原生端到端 S2S | **边听边触发工具调用** | Artificial Analysis S2S Index **#1**；捕捉犹豫与语气 | 闭源 API（原生适配 LiveKit） |
| **Cartesia Managed Agents** | Cartesia | 2026 | 语音双向流 | **SSM 优化级联 + Harness** | 任意强推理 LLM 编排 | Speech Agent Arena **#1**（1115 Elo）；极低延迟 | 托管平台；平台费约 **\$0.03/分** |

---

## 六、 评测体系与实战选型指南

### 1. 2026 年评估 Live 模型的三大黄金标准

传统 WER（词错误率）与 MOS（音质主观分）已无法衡量 Live 模型的真实水平，当前业内主要看四套核心基准：
- **τ-Voice（τ-bench 2.0 / Full-Duplex-Bench）**：由 Sierra 等机构推动，在带口音、背景噪声与频繁打断的真实语音模拟环境下，考察多轮客服/零售/金融任务的 **pass@1 工具执行成功率**（Gemini 4 Live 高思考达 79.6%，GPT-Live-1.2 高后台推理档位达 89.1%–93.5%）。
- **AudioAgentBench & ProactiveVideoQA**：分别成为评估“实时语音 Agent 端到端任务完成度”（GPT-Live-1.2 以 93.5% 位列 15 模型 #1）与“主动视频流理解/开口时机”（GPT-Live-1.2 52.3 / WEB+EGO 50.6 vs. Gemini 4 Live 49.8）的新焦点。
- **Artificial Analysis Speech Agent Arena & S2S Index**：综合了盲测人类偏好（Elo）、首音延迟（TTFA）、语音推理与单位成本，清晰呈现“优化级联 vs. 原生 S2S”的真实体验差距。
- **VoiceBench**：覆盖 40+ 模型的自动化评测集，涵盖指令遵循（IFEval）、数学逻辑、安全性（AdvBench）与真实对话偏好（WildVoice）。

### 2. 场景化选型决策矩阵

| 应用场景 | 首选推荐方案 | 选型核心理由 |
| :--- | :--- | :--- |
| **AI 智能眼镜 / 实时看屏与视觉助手** | **GPT-Live-1.2**、**Gemini 4 Live**（出海/生态）、**字节 SeedRealtime / 智谱 GLM-Realtime**（国内） | 原生音视频全双工/主动视觉（ProactiveVideoQA 与 Proactive Video）+ 低摩擦动态开关视频，直击穿戴与实时看屏痛点 |
| **高复杂度的企业客服 / 电话外呼 Agent** | **GPT-Live-1.2（Client/Responses Delegation）**、**Qwen-Audio-3.1-Live**、**Cartesia Managed Agents**、**Amazon Nova 2.5 Sonic** | 前后端零权限解耦或高确定性工具调用，兼顾全双工不冷场、企业风控边界与可预测的分钟级成本 |
| **极低延迟的垂直语音工具调用** | **Phonic-1.1**、**Gemini 4 Live**（调高 `thinking_level`） | 强调边听边决策或后台异步执行工具，同时保留对话自然度 |
| **中文情感陪伴 / 社交 / 玩具与硬件** | **字节豆包/SeedRealtime**、**阶跃 StepAudio 3**、**智谱 GLM-Realtime**（出海可看 **Sesame**） | 中文韵律、情绪承接、方言、唱歌与副语言表现力断层领先 |
| **端侧离线 / 车载 / 隐私敏感硬件** | **面壁 MiniCPM-o 4.5（9B）**、**NVIDIA PersonaPlex-7B**、**Kyutai Moshi** | 权重开源可本地部署，无云端隐私泄露与弱网延迟焦虑，且支持原生全双工 |
| **跨国会议 / 实时同声传译** | **Gemini 4 Live Translate**、**GPT-Realtime-Translate** | 专精语种覆盖（70+ 语种）、首字延迟压至 2 秒内，且针对原声保留与防音色漂移做过专项优化 |
| **需最强逻辑且已有自研 TTS/ASR 栈** | **ElevenAgents (Custom)** / **Mistral Voxtral 3** + **MiniMax Speech 2.8 Turbo** + 顶级文本推理模型 | 灵活插拔任意最强推理模型（如 Claude/GPT/Gemini 文本旗舰），可控性最高 |

---

## 七、 迈向 2027：尚未解决的关键瓶颈与趋势

1. **长时视听会话的内存与成本墙**：即便强如 Gemini 4 Live，当前单次纯音频会话仍受限于 15 分钟、视频流受限于 2 分钟。如何通过**流式视觉帧压缩（Token Merging）与分层长程情景记忆**实现“全天候戴着眼镜持续在线（Always-on）”，是 2027 年的头号攻坚点。
2. **端云协同的分层 Live 架构**：未来硬件（手机、眼镜、车机）大概率走向“**端侧 7B–9B 全双工模型（如 MiniCPM-o / PersonaPlex 路线）负责 24 小时低功耗视听守望与 200ms 内即时回应 + 云端大参数思考模型负责复杂任务委派**”的混合形态。
3. **多说话人鸡尾酒会问题（Cocktail Party Problem）**：目前绝大多数 Live 模型针对“一对一单人对话”优化极佳，但在 3 人以上线下会议或家庭客厅环境中，精准的声纹分离、分辨“是否在跟我说话”以及多人轮次礼仪仍是明显短板。
4. **声音防伪与实时安全护栏**：随着 2,000+ 逼真音色与 3 秒零样本克隆普及，实时音频流中的 **SynthID 水印溯源**、低延迟实时越狱/欺诈拦截（Realtime Guardrails）将成为企业采购的硬性门槛。
