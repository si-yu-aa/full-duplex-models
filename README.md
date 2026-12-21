# Full-Duplex Models · 全双工与实时多模态大模型专题（2024–2026）

<p align="left">
  <b>中文</b> · <a href="README_EN.md">English</a> · 核验更新至 <b>2026-12-21</b>
</p>

> 全双工与实时多模态交互模型（Full-Duplex / Live Models）专题资料库。各篇基于 arXiv 原论文、官方技术报告、API 文档与固定 commit 开源推理代码整理，配套 Dark / Light 双主题架构图，并区分 `[已证实]` 与 `[未公开]` 边界。

---

## 专题目录（共 8 篇）

| 篇目 | 标题 | 核心对象 / 流派 | 交互时钟与核心机制 |
| :---: | :--- | :--- | :--- |
| **00** | **[2026 实时多模态与全双工大模型全景综述](docs/00_landscape_2026.md)** | 全景导论（截至 **2026-12-21**） | 四代架构演进、**GPT-Live-1.2**、**Gemini 4 Live**、Qwen/SeedRealtime/StepAudio、计费与基准对比 |
| **01** | **[Kyutai Moshi & NVIDIA PersonaPlex](docs/01_moshi_and_personaplex.md)** | 细粒度平行多流派 | **80 ms（12.5 Hz）** 17 路平行流、Temporal+Depth、Mimi 1+7 Split RVQ、`PAD/EPAD` 话权、Hybrid System Prompt |
| **02** | **[OpenBMB MiniCPM-o（2.6 → 4.5）& LWS](docs/02_minicpm_o_and_lws.md)** | 周期时间片 TDM 派 | **1,000 ms（1 Hz）** `<unit>` 显式切片、Omni-Flow、TAIL 音文配速、主动提醒、LWS 听-写-说三通道、端侧 INT4 11 GB |
| **03** | **[Thinking Machines（`TML-Interaction-Small`）](docs/03_thinking_machines.md)** | 高帧率微轮次 + 双模型派 | **200 ms（5 Hz）** Micro-Turns、Encoder-Free 早融合（dMel + `40×40` hMLP）、Flow Head、Interaction+Background、SGLang Streaming Sessions、商业 API 对照（含 **GPT-Live-1.2**） |
| **04** | **[NVIDIA VoiceChat-11B & Frontend-Backend](docs/04_nvidia_duplex_tools.md)** | 工业级全双工工具调用派 | **80 ms** 独立 `Function Head` + `fast-decode/inject`（`NeMo-Speech.cpp`）vs 前台 Duplex STT + LangGraph 后端对比 |
| **05** | **[Qwen 全模态实时家族（2.5 → 3.8 / Audio-3.1 / Agent）& DuplexOmni](docs/05_qwen_omni_and_duplexomni.md)** | Thinker–Talker & S1/S2 快慢脑派 | Qwen3-Omni 首帧因果 `Code2Wav`（234 ms）→ 3.5/3.8 **ARIA** + GDN + 48 kHz；**Audio-3.1-Live** 双路话权 + 开源 **Audio-Agent** 混合路由；**DuplexOmni** 480 ms S1/S2 源码审计 |
| **06** | **[异步思考、等待期口播与流式检索前沿（8 篇联拆）](docs/06_async_thinking_and_rag.md)** | 延迟隐藏四大正交机制 | LUCY、KAME、MoshiRAG、Context Spanning、Shih（ICLR 26）、SHANKS（ACL 26）、UPenn DAPO、InterRS |
| **07** | **[Duplex-Qwen3-4B 如何学会边听边说](docs/07_duplex_qwen3_4b.md)** | 文本层全双工 | **80 ms** 双通道、时机与内容分解、397 个案例、合成数据流水线与 211 帧真实样本 |

> **补充流派注记**：2024–2025 年还有以 **Freeze-Omni**（[arXiv:2411.00774](https://arxiv.org/abs/2411.00774)）、**VITA 1.0 / 1.5**（[2408.05211](https://arxiv.org/abs/2408.05211) / [2501.01957](https://arxiv.org/abs/2501.01957)）、**FlexDuo**（[2502.13472](https://arxiv.org/abs/2502.13472)）与 **Step-Audio 1 / 2 / R1**（[2502.11946](https://arxiv.org/abs/2502.11946) / [2507.16632](https://arxiv.org/abs/2507.16632) / [2511.15848](https://arxiv.org/abs/2511.15848)）为代表的外置话权检测 / 多实例抢占路线；本专题聚焦 2025–2026 年原生全双工与异步思考架构。

---

## 六大技术路线对比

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

## 目录结构

```text
full-duplex-models/
├── README.md                              # 中文专题总览
├── README_EN.md                           # English overview & navigation
├── docs/
│   ├── 00_landscape_2026.md               # 2026 实时多模态与全双工大模型全景综述
│   ├── 01_moshi_and_personaplex.md        # 01. Kyutai Moshi & NVIDIA PersonaPlex
│   ├── 02_minicpm_o_and_lws.md            # 02. OpenBMB MiniCPM-o & LWS
│   ├── 03_thinking_machines.md            # 03. Thinking Machines & 商业 API 对照（含 GPT-Live-1.2）
│   ├── 04_nvidia_duplex_tools.md          # 04. NVIDIA 全双工工具调用双路线
│   ├── 05_qwen_omni_and_duplexomni.md     # 05. Qwen 全模态实时家族 & DuplexOmni
│   ├── 06_async_thinking_and_rag.md       # 06. 异步思考、等待期口播与流式检索前沿
│   └── 07_duplex_qwen3_4b.md              # 07. Duplex-Qwen3-4B 与逐帧训练数据
└── assets/                                # 21 组 Dark/Light 双主题 SVG + @2x PNG 架构图
```

## 许可协议

[MIT License](LICENSE)
