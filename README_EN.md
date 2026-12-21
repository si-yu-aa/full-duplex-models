# Full-Duplex Models · Deep Dives into Real-Time Multimodal Interaction (2024–2026)

<p align="left">
  <a href="README.md">中文</a> · <b>English</b> · Last verified: <b>2026-12-21</b>
</p>

> A technical study repository on Full-Duplex & Real-Time Multimodal Models (Live Models). Chapters are checked against arXiv papers, official technical reports, API documentation, and pinned open-source inference code, paired with 21 dark/light architecture diagrams and explicit `[undisclosed]` boundaries.  
> *(Full chapter prose is written in Chinese.)*

---

## Chapters

| # | Chapter | Focus / Paradigm | Clock & Key Mechanisms |
| :---: | :--- | :--- | :--- |
| **00** | **[2026 Landscape Survey](docs/00_landscape_2026.md)** | Overview (through **2026-12-21**) | 4 generations of Live models, **GPT-Live-1.2**, **Gemini 4 Live**, Qwen / SeedRealtime / StepAudio, pricing & benchmarks |
| **01** | **[Kyutai Moshi & NVIDIA PersonaPlex](docs/01_moshi_and_personaplex.md)** | Fine-grained parallel streams | **80 ms (12.5 Hz)** 17 parallel streams, Temporal+Depth Transformer, Mimi 1+7 Split RVQ, `PAD/EPAD` turn-taking, Hybrid System Prompt |
| **02** | **[OpenBMB MiniCPM-o (2.6 → 4.5) & LWS](docs/02_minicpm_o_and_lws.md)** | Periodic Time-Division Multiplexing (TDM) | **1,000 ms (1 Hz)** `<unit>` slices, Omni-Flow, TAIL pacing, proactive reminding, LWS Listen-Write-Speak triplex, 11 GB edge INT4 |
| **03** | **[Thinking Machines (`TML-Interaction-Small`)](docs/03_thinking_machines.md)** | High-rate micro-turns + dual-model split | **200 ms (5 Hz)** micro-turns, encoder-free early fusion (dMel + `40×40` hMLP), Flow Head, Interaction+Background delegation, SGLang Streaming Sessions, commercial API audit (incl. **GPT-Live-1.2**) |
| **04** | **[NVIDIA VoiceChat-11B & Frontend-Backend](docs/04_nvidia_duplex_tools.md)** | Industrial full-duplex tool calling | **80 ms** `Function Head` + `fast-decode/inject` (`NeMo-Speech.cpp`) vs. Duplex STT frontend + LangGraph backend |
| **05** | **[Qwen Omni Family (2.5 → 3.8 / Audio-3.1 / Agent) & DuplexOmni](docs/05_qwen_omni_and_duplexomni.md)** | Thinker–Talker & S1/S2 fast-slow brain | Qwen3-Omni causal `Code2Wav` (234 ms) → 3.5/3.8 **ARIA** + GDN + 48 kHz; **Audio-3.1-Live** & open-source **Audio-Agent**; **DuplexOmni** 480 ms S1/S2 code audit |
| **06** | **[Async Thinking, Wait-Time Speech & Streaming RAG](docs/06_async_thinking_and_rag.md)** | 4 orthogonal latency-hiding axes (8 papers) | LUCY, KAME, MoshiRAG, Context Spanning, Shih (ICLR 26), SHANKS (ACL 26), UPenn DAPO, InterRS |
| **07** | **[Duplex-Qwen3-4B](docs/07_duplex_qwen3_4b.md)** | Text-based full-duplex dialogue | **80 ms** dual token streams, timing head, synthetic dialogue pipeline and a 211-frame case study (Chinese) |

## License

[MIT License](LICENSE)
