# Full-Duplex Models · Deep Dives into Real-Time Multimodal Interaction (2024–2026)

<p align="left">
  <a href="README.md">中文</a> · <b>English</b> · Last verified: <b>2026-12-21</b>
</p>

> **About this repository**  
> A focused, continuously updated **technical compendium on Full-Duplex & Real-Time Multimodal Models (Live Models)**.  
> Every chapter is audited directly against arXiv papers, official technical reports, API specifications, and pinned open-source inference code — paired with **21 sets of dark/light architecture diagrams** and strict separation between verified facts and `[undisclosed]` boundaries.  
> *(Full chapter prose is currently written in Chinese.)*

---

## Chapters

| # | Chapter | Focus / Paradigm | Clock & Key Mechanisms |
| :---: | :--- | :--- | :--- |
| **00** | **[2026 Landscape Survey](docs/00_landscape_2026.md)** | Panoramic overview (through **2026-12-21**) | 4 generations of Live models, **GPT-Live-1.2**, **Gemini 4 Live**, Qwen / SeedRealtime / StepAudio, pricing & selection matrix |
| **01** | **[Kyutai Moshi & NVIDIA PersonaPlex](docs/01_moshi_and_personaplex.md)** | Fine-grained parallel streams | **80 ms (12.5 Hz)** 17 parallel streams, Temporal+Depth Transformer, Mimi 1+7 Split RVQ, `PAD/EPAD` turn-taking, Hybrid System Prompt |
| **02** | **[OpenBMB MiniCPM-o (2.6 → 4.5) & LWS](docs/02_minicpm_o_and_lws.md)** | Periodic Time-Division Multiplexing (TDM) | **1,000 ms (1 Hz)** `<unit>` slices, Omni-Flow, TAIL pacing, proactive reminding, LWS Listen-Write-Speak triplex, 11 GB edge INT4 |
| **03** | **[Thinking Machines (`TML-Interaction-Small`)](docs/03_thinking_machines.md)** | High-rate micro-turns + dual-model split | **200 ms (5 Hz)** micro-turns, encoder-free early fusion (dMel + `40×40` hMLP), Flow Head, Interaction+Background delegation, SGLang Streaming Sessions, commercial API audit (incl. **GPT-Live-1.2**) |
| **04** | **[NVIDIA VoiceChat-11B & Frontend-Backend](docs/04_nvidia_duplex_tools.md)** | Industrial full-duplex tool calling | **80 ms** `Function Head` + `fast-decode/inject` (`NeMo-Speech.cpp`) vs. Duplex STT frontend + LangGraph backend |
| **05** | **[Qwen Omni Family (2.5 → 3.8 / Audio-3.1 / Agent) & DuplexOmni](docs/05_qwen_omni_and_duplexomni.md)** | Thinker–Talker & S1/S2 fast-slow brain | Qwen3-Omni causal `Code2Wav` (234 ms) → 3.5/3.8 **ARIA** + GDN + 48 kHz; **Audio-3.1-Live** & open-source **Audio-Agent**; **DuplexOmni** 480 ms S1/S2 code audit |
| **06** | **[Async Thinking, Wait-Time Speech & Streaming RAG](docs/06_async_thinking_and_rag.md)** | 4 orthogonal latency-hiding axes (8 papers) | LUCY, KAME, MoshiRAG, Context Spanning, Shih (ICLR 26), SHANKS (ACL 26), UPenn DAPO, InterRS |

---

## Four Cross-Paper Architectural Takeaways

1. **Clock granularity sets the capability frontier**: `80 ms` parallel streams achieve the tightest acoustic turn-taking but struggle with video and long reasoning; `1,000 ms` TDM preserves VLM intelligence at a 500 ms mean buffering floor; **`200–480 ms` micro-turns** emerge as the 2026 multimodal sweet spot when paired with KV-pinned serving (e.g., SGLang Streaming Sessions).
2. **Front-Desk / Back-Office decoupling is the 2026 production consensus**: From OpenAI **GPT-Live-1.2** (frontend strictly forbidden from direct tool execution) and **Thinking Machines** (`75.7 → 96.5` BigBench Audio with Background Model) to **DuplexOmni** (`22.2 → 77.2` with S2) and NVIDIA's dual-route ablation, fast millisecond perception/speech stays separate from slow asynchronous reasoning and tools.
3. **Prefer raw-text Chunked Prefill over compressed vectors for exact background facts**: Context Spanning outperforms vector-additive MoshiRAG by **+24.2 pts** on GSM8K spoken arithmetic (`67.4%` vs `43.2%`), provided per-chunk prefill stays within frame budgets.
4. **Separate audio-stop from backend-cancellation, and version both with monotonic epochs**: Source audits across MiniCPM-o 4.5, DuplexOmni, and `NeMo-Speech.cpp` reveal recurring race conditions whenever playback and async tool callbacks lack `playback_epoch` / `task_epoch` validation.

## License

[MIT License](LICENSE)
