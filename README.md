# Full-Duplex Models · 全双工与实时多模态大模型专题（2024–2026）

<p align="left">
  <b>中文</b> · <a href="README_EN.md">English</a> · 核验更新至 <b>2026-12-21</b>
</p>

> **本仓库定位**  
> 本仓库不再是一个教学复现代码库，而是一套持续演进的 **全双工与实时多模态交互模型（Full-Duplex / Live Models）深度拆解专题**。  
> 每一篇均直接核对 arXiv 原论文、官方技术报告、API 契约与固定 commit 的开源推理源码，配备 **Dark / Light 双主题高精度架构图**，并严格划清 **`[已证实]`** 与 **`[未公开]`** 的事实边界。

---

## 专题目录（共 7 篇）

| 篇目 | 标题 | 核心对象 / 流派 | 交互时钟与核心机制 |
| :---: | :--- | :--- | :--- |
| **00** | **[2026 实时多模态与全双工大模型全景综述](docs/00_landscape_2026.md)** | 全景导论（截至 **2026-12-21**） | 四代架构演进、**GPT-Live-1.2**、**Gemini 4 Live**、Qwen/SeedRealtime/StepAudio、商业计费与选型矩阵 |
| **01** | **[Kyutai Moshi & NVIDIA PersonaPlex](docs/01_moshi_and_personaplex.md)** | 细粒度平行多流派 | **80 ms（12.5 Hz）** 17 路平行流、Temporal+Depth、Mimi 1+7 Split RVQ、`PAD/EPAD` 话权、Hybrid System Prompt |
| **02** | **[OpenBMB MiniCPM-o（2.6 → 4.5）& LWS](docs/02_minicpm_o_and_lws.md)** | 周期时间片 TDM 派 | **1,000 ms（1 Hz）** `<unit>` 显式切片、Omni-Flow、TAIL 音文配速、主动提醒、LWS 听-写-说三通道、端侧 INT4 11 GB |
| **03** | **[Thinking Machines（`TML-Interaction-Small`）](docs/03_thinking_machines.md)** | 高帧率微轮次 + 双模型派 | **200 ms（5 Hz）** Micro-Turns、Encoder-Free 早融合（dMel + `40×40` hMLP）、Flow Head、Interaction+Background、SGLang Streaming Sessions、商业 API 对照（含 **GPT-Live-1.2**） |
| **04** | **[NVIDIA VoiceChat-11B & Frontend-Backend](docs/04_nvidia_duplex_tools.md)** | 工业级全双工工具调用派 | **80 ms** 独立 `Function Head` + `fast-decode/inject`（`NeMo-Speech.cpp`）vs 前台 Duplex STT + LangGraph 后端对比 |
| **05** | **[Qwen 全模态实时家族（2.5 → 3.8 / Audio-3.1 / Agent）& DuplexOmni](docs/05_qwen_omni_and_duplexomni.md)** | Thinker–Talker & S1/S2 快慢脑派 | Qwen3-Omni 首帧因果 `Code2Wav`（234 ms）→ 3.5/3.8 **ARIA** + GDN + 48 kHz；**Audio-3.1-Live** 双路话权 + 开源 **Audio-Agent** 混合路由；**DuplexOmni** 480 ms S1/S2 源码审计 |
| **06** | **[异步思考、等待期口播与流式检索前沿（8 篇联拆）](docs/06_async_thinking_and_rag.md)** | 延迟隐藏四大正交机制 | LUCY、KAME、MoshiRAG、Context Spanning、Shih（ICLR 26）、SHANKS（ACL 26）、UPenn DAPO、InterRS |

> **补充流派注记**：2024–2025 年还有以 **Freeze-Omni**（[arXiv:2411.00774](https://arxiv.org/abs/2411.00774)，冻结文本 LLM + chunk 末帧 3 分类话权头）、**VITA 1.0 / 1.5**（[2408.05211](https://arxiv.org/abs/2408.05211) / [2501.01957](https://arxiv.org/abs/2501.01957)，`<1>/<2>/<3>` 状态符 + 双实例抢占）、**FlexDuo**（[2502.13472](https://arxiv.org/abs/2502.13472)，120 ms 外置 7 动作三态控制器）与 **Step-Audio 1 / 2 / R1**（[2502.11946](https://arxiv.org/abs/2502.11946) / [2507.16632](https://arxiv.org/abs/2507.16632) / [2511.15848](https://arxiv.org/abs/2511.15848)）为代表的**外置话权检测 / 多实例抢占路线**；本专题聚焦 2025–2026 年向**原生全双工与快慢双脑异步思考**演进的核心范式。

---

## 一张表看清 2024–2026 六大技术路线

| 系统 / 流派 | 交互时钟 | 音视频早融合 / 编码 | 音频输出路线 | 全双工打断方式 | 异步思考与外部工具 | 开源程度 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Moshi / PersonaPlex** | **80 ms**（平行流） | Mimi 12.5 Hz 离散码（纯音频） | 1+7 Split RVQ + Depth Transformer | 模型原生软停播（无显式清队列事件） | 原版无；需靠 MoshiRAG / KAME / Context Spanning 扩展 | 权重 + 推理全开源 |
| **MiniCPM-o 4.5 / LWS** | **1,000 ms**（TDM） | SigLIP2 + Whisper-medium 连续嵌入 | 单码本 25 Hz + CosyVoice2 流式 Flow | 1 s 片间感知 + Force Listen 显式停播（无代次防竞态） | LWS 支持边听/边说边写；全双工原生工具协议未公开 | 权重 + Demo + LWS 数据开源 |
| **Thinking Machines (`TML-Interaction-Small`)** | **200 ms**（Micro-Turn） | Encoder-Free（dMel + `40×40` hMLP） | 连续 Flow Matching Head | 200 ms 原生内生感知（停播协议未公开） | **独立 Background Model 异步流式协同** | **闭源预览**；贡献 SGLang Streaming Sessions |
| **NVIDIA VoiceChat-11B** | **80 ms**（帧同步） | 600M FastConformer + 侧路 RNN-T | 31 级 RVQ（VoiceChat-TTS 12.5 Hz） | 常规对话原生全双工；**工具执行期不可 barge-in** | 独立 `Function Head` + `fast-decode`/`fast-inject` + 预配置 ack | 权重 + `NeMo-Speech.cpp` 开源 |
| **NVIDIA Frontend-Backend** | **80 ms**（前台） | 600M Parakeet + Duplex STT | VoiceChat-TTS（显式停播符） | 常规对话全双工；工具期强制前台静音 | `<tc_bos>` 过渡 → **LangGraph 后端** → `<pf_bos>` 预填复述 | 仅论文公开 |
| **Qwen3.5/3.8-Omni & Audio-3.1-Live / Agent** | 流式分块 + 双路话权策略 | AuT 6.25 Hz + Hybrid Attn MoE（GDN 256k→1M） | **ARIA** 单轨交错 + MTP + 48 kHz 因果 `Code2Wav` | 话权模型区分停播与答复（背景误答 13%）；**语音打断 ≠ 杀后台** | 开源 `Qwen-Audio-Agent` / `Live-Harness` 混合路由（短直调 + `spawn_thinking`） | 模型云端闭源；**编排运行时与 Harness 全开源** |
| **DuplexOmni（基于 Qwen3-Omni）** | **480 ms**（S1 切片） | AuT 12.5 Hz + SigLIP2 | 16 级 RVQ + MTP + 因果 `Code2Wav` | **分路控制**：`[STOP]` 停播、`[WAIT]` 停 S2（源码缺 epoch） | **独立可插拔 S2** 流式推送短句入 `from_s2` | S1 权重 + 服务代码 + 28.7 GB 数据分片开源 |

---

## 写给架构师的 4 条跨论文硬结论

把专题里 6 条主线、近 20 篇论文与多套开源推理源码放在一起横向审计，有 4 条经得起检验的工程结论：

1. **时钟周期决定能力上限，没有免费午餐**
   - `80 ms` 平行流（Moshi / VoiceChat）拥有最低的声学延迟与最自然的重叠附和，但很难塞进高带宽视频与长篇思考/代码；
   - `1,000 ms` 周期时间片 TDM（MiniCPM-o 4.5 / LWS）最容易保留通用 VLM/LLM 智商与边说边写能力，但采集落片天然带来平均 500 ms 的反应地板；
   - **`200 ms–480 ms` 微轮次（TML / DuplexOmni）** 正成为 2026 年兼顾多模态理解与实时交互体感的主流折中点，但前提是必须改造推理引擎的 KV 驻留机制（如 SGLang Streaming Sessions）。
2. **2026 年底的工业终局共识是“快慢双脑”（Front-Desk + Back-Office）**
   - 无论闭源旗舰（**OpenAI GPT-Live-1.2** 明文禁止前端直接调工具、仅允许对话/挂断/异步委派；**TML** 启用后台后 BigBench Audio 从 `75.7 → 96.5`）、开源系统（**DuplexOmni** 移除 S2 后 BigBench Audio 从 `77.2` 暴跌至 `22.2`），还是 NVIDIA 内部对照（Frontend-Backend 235B 后端较单模型 VoiceChat-11B 在 FD-bench v3 Pass@1 上从 `33.0% → 48.0%`），全部指向同一件事：**前台只管死守毫秒级感知、话权与口语组织，复杂工具与深推理交给异步后台。**
3. **后台结果回注通道：精确数据务必用原始文本 Chunked Prefill，不要硬压成向量**
   - 对比 MoshiRAG（ARC 压缩向量加法）与 Context Spanning（原始文本 `<sos>…<eos>` 在线 Chunked Prefill），在 GSM8K 多步算术上口播正确率差距高达 **24.2 个百分点**（`67.4%` vs `43.2%`）；代价是必须严控单次 prefill 长度（`> 400–600 token` 就会撑爆 80 ms 帧预算）。
4. **“停播音频”与“取消后台任务”必须独立控制，且双方都必须带单调代次（Epoch）**
   - 逐行审计开源代码暴露出惊人一致的工程暗坑：MiniCPM-o 4.5 前端 Force Listen 缺代次会播迟到旧包；DuplexOmni 同片 `[STOP]` + `tts` 复开闸门且 `[WAIT]` 不清残留短句队列；NVIDIA `NeMo-Speech.cpp` 工具 FIFO 不核对 `call_id` 且无 `response.cancel`。**在实时系统里，任何跨协程/跨网络的音频帧与工具结果，没有 `playback_epoch` / `task_epoch` 校验就一定会出现串音与过期污染。**

---

## 目录结构

```text
full-duplex-models/
├── README.md                              # 中文专题总览（当前页）
├── README_EN.md                           # English overview & navigation
├── docs/
│   ├── 00_landscape_2026.md               # 2026 实时多模态与全双工大模型全景综述
│   ├── 01_moshi_and_personaplex.md        # 01. Kyutai Moshi & NVIDIA PersonaPlex
│   ├── 02_minicpm_o_and_lws.md            # 02. OpenBMB MiniCPM-o & LWS
│   ├── 03_thinking_machines.md            # 03. Thinking Machines & 商业 API 对照（含 GPT-Live-1.2）
│   ├── 04_nvidia_duplex_tools.md          # 04. NVIDIA 全双工工具调用双路线
│   ├── 05_qwen_omni_and_duplexomni.md     # 05. Qwen 全模态实时家族 & DuplexOmni
│   └── 06_async_thinking_and_rag.md       # 06. 异步思考、等待期口播与流式检索前沿
└── assets/                                # 21 组 Dark/Light 双主题 SVG + @2x PNG 架构图
```

## 许可协议

本项目文档与图表采用 [MIT License](LICENSE)。
