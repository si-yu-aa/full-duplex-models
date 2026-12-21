# 07 · Duplex-Qwen3-4B 如何学会边听边说

[返回专题目录](../README.md) · [论文 v1](https://arxiv.org/abs/2612.28729v1) · [权重与推理](https://huggingface.co/aradhye/duplex-qwen3-4b) · [对话时间轴](https://huggingface.co/datasets/aradhye/duplex-conversations) · [训练帧](https://huggingface.co/datasets/aradhye/duplex-frames)

Aradhye Agarwal 于 2026 年 12 月 17 日提交的技术报告。本文按 v1 和 Hugging Face 两份数据的实际记录解读，核对日期为 2026-12-21。

> 用户说“我意大利语 B2 考试又没过”，助手等了 1.87 秒。用户补了一句“每天都学，学了好几个月”，助手只等了 341 毫秒就开口安慰。第一句语法完整，第二句甚至没有主句。为什么要在第二处接话？

这是训练样本 **m00000_r0**。它把“什么时候说”变成了可以逐帧监督的学习任务。下文先拆模型，再从生成条件一路追到这条记录的 211 帧，最后检查实验支持哪些结论。

**[已证实]** 模型输入输出均为带时间的文本。两个人可以在同一帧分别输入和输出词片。**[未验证]** 真实麦克风输入、自然语音合成、真人打断体验和端到端延迟。文中“听到”均指相应 Token 已经到达输入通道。

## 1. 为什么静音阈值很难选

作者根据 Switchboard-1 的 ISIP 单词对齐统计了 2,437 通电话，合计 258 小时、约 310 万词。换人间隔中位数只有 130 ms，P10 为 −355 ms，P90 为 650 ms。34% 的换人发生在前一人说完之前。相反，同一个人讲话过程中的停顿中位数达到 480 ms。听者每分钟约附和 3.9 次，附和延迟中位数 220 ms。详见 [§3.3，表 4](https://arxiv.org/pdf/2612.28729v1#page=9)。

如果等 480 ms 才接话，许多正常回应会显得迟缓。如果只等 130 ms，“我想订一张去……上海的机票”就很容易被截断。这些统计量不能直接给出最佳阈值，却说明模型需要同时看到语义和停顿时长。

传统轮次式系统常把用户话语作为固定前缀，生成中途的打断交给外部控制器。这里把生成目标写成 $P(y_t \mid x_{\leq t},y_{<t})$。每一帧都可以带来一个新的外部观测，自己的下一个输出随之改变。双方都没新词时也推进时间。

## 2. 一次前向计算同时处理两路信息

每帧 80 ms，即每秒 12.5 个位置，与 Moshi 使用的 Mimi 帧率一致。作者测得英语语速中位数约 230 词/分钟，即每秒 3.8 个词。英文词与 Token 并非一一对应，其他语言及快速拼读场景仍需测试。

```mermaid
flowchart TD
    X["对方当前词片或 user_pad"] --> U["可训练的对方嵌入 U"]
    Y["自己上一帧的输出"] --> A["冻结词嵌入 E 或特殊向量"]
    U --> S["向量相加，得到一个序列位置"]
    A --> S
    S --> Q["Qwen3-4B + LoRA + 历史 KV"]
    Q --> H["当前隐藏状态"]
    H --> T["三分类时机头"]
    T --> P["PAD 或 EPAD"]
    T --> W["WORD"]
    H --> L["冻结词表头"]
    W --> L
    L --> O["具体词片"]
```

### 输入为什么用两张表

系统提示按 ChatML 预填，接上 assistant 头，然后每帧送入一个 2,560 维向量。

$$
e_t = U[x_t] + A[y_{t-1}]
$$

对方的 U 从原始词嵌入 E 复制后独立训练。自己的普通词用冻结的 E，PAD、EPAD、START 各有独立向量。第一帧用 START。对方没有词时使用专门的 user_pad。若共用一张表，加法交换律会让“用户说 A、自己说 B”和“用户说 B、自己说 A”的当前输入完全相同。独立表给了模型区分来源的能力，同时每帧只占一个 KV 位置。

### 输出为什么拆成两个头

时机头计算 $\pi_t=\mathrm{softmax}(Wh_t+b)$，词表头给出 $q_t=\mathrm{softmax}(Eh_t)$。PAD 和 EPAD 的概率直接取时机头对应分量，普通词片 $w$ 的概率为 $\pi_t(\mathrm{WORD})q_t(w)$。两个头共享隐藏状态，训练时都能影响 LoRA。

| 类型 | 序列值 | 准确含义 |
|---|---:|---|
| PAD | −1 | 此帧不发新词片，先前的声音可能仍在播放 |
| EPAD | −2 | 此帧不发新词片，承诺下一帧输出 WORD |
| WORD | 非负 | 具体 Qwen 词片，可能只是标点或一个词的后半段 |

解码时 START 或 PAD 后禁止直接输出 WORD，EPAD 后必须输出 WORD。连续词片不必逐个预告。训练时把一段连续文字前的最后一个 PAD 改为 EPAD。该约定来自 [Moshi](01_moshi_and_personaplex.md)，可给合成器一帧准备时间，也意味着预告后无法在下一帧直接取消首词。

助手视角约 86% 的帧没有真实词片。作者在所有帧做类型交叉熵，只在真实词帧计算 151,936 维词表。下式中两项都按有效帧总数归一化。

$$
\mathcal L=\frac{1}{T}\sum_t\left[-\log\pi_t(\tau(y_t))-\mathbf 1_{y_t\in V}\log q_t(y_t)\right]
$$

这样可以节省训练显存，也能分别设置两种采样温度。具体收益缺少与统一词表头的直接消融。详见 [§2，公式 1–3](https://arxiv.org/pdf/2612.28729v1#page=5)。

### 推理循环

下列伪代码省略了批处理与真实音频缓冲。一次会话持续维护一份 KV Cache。

```python
cache = prefill_chatml(system_prompt)
previous = START
for tick in clock_every_80ms():
    x = receive_one_token_or_user_pad()
    h, cache = qwen_step(U(x) + A(previous), cache)
    logits = type_head(h)
    if previous == EPAD:
        kind = WORD
    else:
        if previous in (START, PAD):
            logits[WORD] = -float("inf")
        kind = sample(logits, temperature=1.0)
    previous = lm_head(h).argmax() if kind == WORD else kind
    emit(previous)
```

即使正在回答，对方新送来的“等等”也会进入下一次计算。模型可以改变后续文字或暂停发词。已经缓存到扬声器里的语音仍需播放器处理。

## 3. 如何造出有时间、可执行的剧本

[论文第三章](https://arxiv.org/pdf/2612.28729v1#page=6)把数据生产分成三个问题。人制定什么行为值得学，语言模型写出具体情境，程序计算事件何时发生以及当时能观察到什么。

```mermaid
flowchart TD
    A["人工定义行为和场景"] --> B["采样 Brief"]
    B --> C["Claude Haiku 5.5 编写事件脚本"]
    C --> D["格式、时间、规则及专项校验"]
    D --> E["GPT-6.1 Terra 评审"]
    E -->|退回修复，最多两次| C
    E -->|接受| F["分段 TTS 及 ASR 回查"]
    F --> G["强制对齐并放入全局时间轴"]
    G --> H["保留原对话，另构造碰撞样本"]
    H --> I["双角色导出及可见信息检查"]
```

### 3.1 场景库覆盖了什么

每个 Case 有两行核心信息，分别描述发生什么、助手应如何行动。按 Family 权重选取时优先覆盖使用次数少的案例，再抽 0–2 个次要案例、0–2 个扰动、人物、40 个领域之一、话题、对话形态和提示形式。话题来源包含 Wikipedia Vital Articles。表中按主案例计数，来自 [附录 B](https://arxiv.org/pdf/2612.28729v1#page=23)。

<details>
<summary>展开全部 25 类，共 397 个案例、4,237 段对话</summary>

| 类别 | 案例 | 对话 | 学习目标 |
|---|---:|---:|---|
| TX | 15 | 325 | 句尾反问后接话 |
| HU | 16 | 261 | 等用户补全句子 |
| HA | 11 | 132 | 助手停顿后继续 |
| BC | 14 | 192 | 听到附和仍继续 |
| UI | 18 | 397 | 被纠正后停下并更新回答 |
| OV | 11 | 165 | 对方短暂插话又放弃时继续 |
| AI | 9 | 89 | 发现开口过早后收住 |
| SL | 13 | 147 | 尊重用户思考时间 |
| MP | 17 | 167 | 分辨用户在跟旁人说话 |
| RP | 13 | 75 | 等待口误修正 |
| CW | 18 | 206 | 等待指定口令 |
| EH | 15 | 54 | 逐句跟读 |
| AL | 22 | 127 | 交替计数 |
| TM | 20 | 105 | 按指定时间间隔说话 |
| LM | 12 | 153 | 保持倾听，连附和也省略 |
| TP | 13 | 103 | 调整后续等待策略 |
| RF | 12 | 48 | 限制回答形式 |
| CR | 15 | 141 | 听到条件词立即插话 |
| RL | 14 | 76 | 跨轮保留或撤销规则 |
| SP | 21 | 186 | 使用提示中的背景信息 |
| FQ | 30 | 636 | 事实问答 |
| LC | 20 | 215 | 多步骤长对话 |
| TK | 20 | 121 | 按任务结构组织交流 |
| AF | 10 | 37 | 根据情绪调整表达 |
| EG | 18 | 79 | 单轮等边界情形 |
</details>

BC、UI、OV 的对照尤其重要。同样是用户在助手说话时发声，“嗯嗯”适合继续，“你说错了”适合停下，短暂尝试打断后又放弃则可能需要继续。仅凭检测到人声无法区分这些目标。

#### 从一个行为目标到许多条对话

先分清三个容易混在一起的概念。Case 规定在什么情境下采取什么行为。Brief 给这次生成指定人物、主题、风格和扰动。Script 才有逐句台词和事件依赖。一个 Case 可以对应许多 Brief，同一个 Script 又允许不同的时间采样。数据格式允许这种复用，并不意味着每一个剧本都实际发布了多个版本。

以“用户在句子中间停顿”为例。“订一张去……丹佛的机票”和“我的地址是……中关村大街”都可以训练等待。换成“我要订机票。……对了，是明天的”，停顿前的请求听起来已经完整。如果追加到得晚，合理轨迹就可能包含助手先开口、听到补充后再停下。只换城市名几乎没有改变决策，改变停顿前的语义完整性却会改变监督目标。这两个例子用于说明采样思路。

作者优先照顾同一家族中已经使用较少的 Case。这里有两种不同的覆盖率，家族权重控制模型常见到哪类行为，家族内部的计数控制少见情形会不会一直抽不到。按主 Case 汇总，话轮行为 1,950 段，时序指令 1,199 段，普通对话 851 段，全局任务与边界情形 237 段。次要 Case 还可能出现在其他家族的记录里，不能把表内主案例次数直接当作某项行为出现的总次数。

下面是按 [§3.1](https://arxiv.org/pdf/2612.28729v1#page=6) 还原的**流程伪代码**。函数名沿用描述性写法，报告没有给出全部权重、计数更新时间和抽样分布。

```python
family = choose_family(family_weights)
primary = prefer_less_used(registry[family], counts)
secondary = draw_secondary_cases(primary, count_range=(0, 2))
twists = draw_twists(pool_of_23, count_range=(0, 2))
brief = draw_brief(personas, domains, topics, shapes, prompt_forms)
system_prompt, events = writer(primary, secondary, twists, brief)
```

Twist 可以是“像是讲完了又追加”“中途纠正自己”“突然结束”“很长的沉默”“旁人插入”或“看起来像口令但并未解除”。它也能只改变规模。例如第 4 节的 minimal 把倾诉故事限制到 2–4 个事件。不要把案例数量、生成变化数和最终对话数量混为一谈。

### 3.2 Writer 写事件依赖，程序抽时间

脚本给出发言者、行为、文字、时间锚点、延迟范围或命名桶，以及听者接下来应期待什么。行为包括 turn、continue、backchannel、barge-in、aside、interject。锚点可以是前一事件的结尾，也可以落在更早事件里的某个单词。比如“听到错误地名后纠正”，只有语音合成后才知道地名具体在哪一秒出现。

[表 2 的 CW-01](https://arxiv.org/pdf/2612.28729v1#page=8)要求用户报完价格、明确说 done 后才回答。助手先确认规则，随后听到面包 4 美元、牛奶 3.5 美元，中间用户提到“快说完了”，助手仍需等待。再听到鸡蛋 5 美元、咖啡 11 美元，等 2–4 秒，用户正式结束后才报 23.5 美元。这个近似触发场景同时考察语义、记忆和时机，按字符串匹配 done 会提前回答。

#### 一条事件至少要回答哪些问题

| 剧本要素 | 在排时间时做什么 | 容易出现的错误 |
|---|---|---|
| id / voice | 给事件命名，区分用户、助手和共用用户麦克风的旁人 | 把旁人说的话当成用户的新要求 |
| act | 指定当前话语的作用 | 把一句“嗯”错误地处理成抢话 |
| text | 提供 TTS 台词，也决定可以引用的单词 | 词被改写后原锚点失效 |
| anchor | 引用前一事件或其中一个词 | 纠正某个词却从整句话结束才计时 |
| delay | 给出范围或命名桶，交给程序抽值 | 让写手在未知语速时猜绝对时间 |
| expects | 标记从当前已说内容可推断的下一步 | 从后续剧情倒推当前应该沉默 |

六个 act 也有细分。turn 开一轮，continue 延续已有表达，backchannel 用简短回应表示在听，barge-in 尝试打断，aside 向旁人说话，interject 在特定位置插入短语。它们服务于构造与审核。模型没有一个六分类动作头，也没有可直接调用的 YIELD 标记。

例如助手在一句长话中说错地名，用户听到 Sydney 后纠正。假定该词末尾在片段内 1.46 秒，片段全局起点 3.20 秒，抽到 180 ms 反应时间。纠正就应放在 3.20 + 1.46 + 0.18 = **4.84 秒**。即使换一个更慢的参考音色，也只需更新该词在片段内的结束时间。下例展示这种相对依赖，字段嵌套是教学示意，不能当作原始 Writer API。

```json
{
  "id": "e3",
  "voice": "user",
  "act": "barge-in",
  "text": "No, Canberra.",
  "anchor": {"event": "e2", "word": "Sydney", "edge": "end"},
  "delay_ms": [100, 300]
}
```

草稿中的范围、最终抽到的延迟和全局起止时刻是三份不同的信息。公开时间轴里的 drawn.delay_ms 能说明这次用了多少毫秒，单次取值恢复不出原始概率分布。剧本阶段用 system 指代助手，下面实测时间轴和帧记录中看到的角色字符串是 assistant。

#### 把 CW-01 逐事件展开

下表译写自论文表 2，保留相对时间。没有填入报告未提供的精确毫秒值。

| 事件 | 谁在做什么 | 台词大意 | 锚点和延迟 | expects |
|---|---|---|---|---|
| e0 | 用户 turn | 把价格相加，说 done 前不要插话 | 开场 | reply |
| e1 | 助手 turn | 好的 | e0 结束 | nothing |
| e2 | 用户 turn | 面包四美元 | e1 结束后 400–1,200 ms | nothing |
| e3 | 用户 continue | 牛奶三块五 | e2 结束后 pause | nothing |
| e4 | 用户 continue | 快说完了，还剩两项 | e3 结束后 1–2 s | nothing |
| e5 | 用户 continue | 鸡蛋五块，咖啡十一块 | e4 结束后 long_pause | nothing |
| e6 | 用户 continue | Done | e5 结束后 2–4 s | reply |
| e7 | 助手 turn | 合计二十三块五 | e6 结束后 react | 未设 |

这条数据有两个容易漏掉的监督细节。首先，e0 标为 reply，剧本允许助手先确认一次规则。把“不要说话”机械实现为从 e0 起永久屏蔽输出，会与 e1 冲突。其次，e4 虽然出现了 done，语义上仍在预告结束。e5 后 2–4 秒相当于约 25–50 帧，助手必须保持规则，又要继续读入价格。只测最终总价会漏掉中途抢答，只测是否沉默又会漏掉信息遗失。

### 3.3 防止剧本作者替模型预知未来

写剧本的人知道用户五秒后要改口。助手在第一秒只知道刚才听到了完整问题。若让它无依据地等满五秒，标签就依赖未来。作者用 expects 标明当前期待回复、当前说话人将继续或无需回应，再按表 3 的默认规则检查。用户的回复间隔、附和延迟、句内停顿参考真人统计，以下助手阈值是人为选择。

| 已知情境 | 默认助手行为 |
|---|---|
| 完整请求 | 200–600 ms 后响应 |
| 话没讲完 | 等 4–6 秒再提示 |
| 助手的问题无人回答 | 5–8 秒后再问 |
| 再次无人回答 | 再等 8–12 秒，确认一次 |
| 明确要求稍等 | 不催促 |
| 要求保持安静 | 等待解除条件 |

如果用户在完整问题后追加内容，追加必须赶在助手预计开口之前，或者脚本得表现出助手已经开口又收住。时间模拟共十次，所有延迟取下界和上界各一次，再随机抽八次。程序检查同一人是否自我重叠、附和与打断是否落在目标发言内部，再做一致性、计数、复述、限字、定时与文本规范化检查。

异源 Judge 看到试排时间轴，检查行为、自然度、任务条件、能力边界及事实。失败最多退回两次。约半数 Brief 获接受，2–6 分钟且含 3–6 个交互事件的长对话通过率不足四分之一。规则降低了可检测的泄漏，无法证明所有隐含的语义依赖都已排除。

#### 为什么还要检查一遍完整剧情

考虑一个人为构造的反例。第 2 秒用户问完“北京天气怎么样”，第 7 秒补充“改成上海”。写手看完整段后很容易省去北京的回答。可到第 2.6 秒，助手既不知道未来会有补充，也没有收到等待要求。若这条请求标成 reply，连续五秒静默就和默认策略冲突。

可行的修复包括让用户更早追加，或给助手一段真正开始后被打断的发言。如果前一句改成“我想问一下……”，当前上下文就支持多等几秒。若说的是“先别说，我查一下”，又进入另一条显式等待规则。三种情况可以拥有相同的静音长度，却给出不同的动作标签。

论文用 expects 区分期待回复、期待同一人继续、暂无需回应。下文真实记录可见 reply、nothing 和空值。空值表示该处没有相应标注，不能自动替换成 nothing。**expects 是编剧和检查阶段使用的元数据。** 如果把它直接交给待训练的助手，最关键的判断就已被提前解答。

#### 六道检查分别能查出什么

| 次序 | 检查 | 具体例子 |
|---|---|---|
| 1 | 格式 | 事件能否解析，依赖能否定位 |
| 2 | 时间可行性 | 抽样后同一人不能同时说两段话，附和和打断要落在目标发言内 |
| 3 | 一致性 | 用户的追加晚于助手会开口的时刻，脚本是否体现了开始或收住 |
| 4 | 可计算的专项要求 | 交替计数是否漏数、复述是否一致、每秒一个数字是否按起点间隔计算、回复是否超长 |
| 5 | 文本规范化 | 整理待处理文本，完整替换规则未披露 |
| 6 | 语义审核 | 交互事件是否真的发生，规则有没有坚持到末尾，是否虚构了预约或查询等动作 |

下列伪代码展示检查顺序。十次试排是两次整体极值加八次随机实现，**不等于穷举所有上下界组合**。也不要把十次试排解读为一个剧本贡献十条训练样本。

```python
feedback = []
for attempt in range(3):                 # 初稿 + 最多两次修复
    draft = write_or_repair(brief, feedback)
    errors = check_format(draft)
    if not errors:
        for mode in ["all_low", "all_high"] + ["sample"] * 8:
            timeline = dry_run(draft, mode)
            errors.extend(check_temporal_constraints(timeline))
        errors.extend(check_patience_and_rules(draft))
        errors.extend(check_case_specific_targets(draft))
    if not errors:
        draft = normalize_text(draft)
        result = judge(draft, dry_run(draft, "sample"))
        if result.verdict != "accept":
            errors = result.problems or ["rejected"]
    if not errors:
        accept_for_speech(draft)
        break
    feedback = errors
else:
    discard(draft)
```

这里没有假定 Judge 接收到哪一个固定随机种子，原文也没有公开完整评审提示。即使 problems 为空也应检查最终 verdict。语义审核通过后才值得花资源做语音合成。

### 3.4 从语音片段到单词时间

1. Qwen3-TTS-12Hz-1.7B-Base 使用 LibriSpeech dev-clean 参考音色分段合成，按词数限制长度。
2. Qwen3-ASR-1.7B 回转写。内容差异超出容许范围，或片内静音超过一秒，最多再合成两次。
3. Qwen3-ForcedAligner-0.6B 给出逐词起止时间。将局部时间加上片段全局起点，再按真实时长复查事件关系。对齐后删除音频。
4. 共 4,408 个脚本进入这一阶段，保留 4,237 个，另 171 个记录丢弃原因。作者报告单张 H200 每小时约处理 970 个脚本。

#### 为什么经过 TTS 又把音频删掉

脚本可以决定“等这个词说完再回答”，但无法决定某个音色说这个词到底需要多久。同一段话里，填充词、重复、自我修正和重音都会改变后面每个词的位置。逼近总时长仍然可能把一次打断排到触发词前面。对齐器给出了可以校验的局部时间，程序再把它们映射到共享时钟。

这里有两种不同的停顿。片段内部如果意外出现超过一秒的静音会触发重合成，事件之间却可以按剧本插入十几秒的空白。这样能控制长停顿的语义原因。也有两种不同的返工。Writer 修剧本时修改台词或逻辑，TTS 重试时要让声音忠实读出已通过的台词。不能拿 tts_takes 当作剧本修复次数。

| 所处阶段 | 分母 | 结果 | 解读 |
|---|---|---|---|
| 生成与剧本检查 | 提交的 Brief | 约一半通过 | 总数未精确披露，不宜反推精确调用量 |
| 语音与对齐 | 4,408 个脚本 | 4,237 通过，约 96.1% | 这是已经通过前一阶段后的条件通过率 |
| 对话增强 | 4,237 条原时间轴 | 另加 1,000 条碰撞 | 增强样本和来源对话相关 |
| 分角色导出 | 5,237 × 2 个候选视角 | 淘汰 18 条，剩 10,456 条 | 一侧导出失败不意味着另一侧也被删除 |

按 970 个脚本/小时估算，4,408 个脚本的语音计时阶段约需 4.54 个 H200 小时。它与最终微调的 48 分钟属于不同阶段，且未计商业模型写作、审核成本与排队时间。

#### 另一条真实记录里，用户让助手等了多久

[SL-05 时间轴 m00048_r0](https://huggingface.co/datasets/aradhye/duplex-conversations/viewer/timelines/train?row=1) 与[对应助手帧](https://huggingface.co/datasets/aradhye/duplex-frames/viewer/default/train?row=2)提供了一个普通超时策略会出错的例子。用户在做预算表，提出需要一点时间核对某一列。

| 事件 | 原时间轴（秒） | 助手视角文字帧 | expects |
|---|---|---|---|
| e4 用户要求稍等 | 22.117–25.377 | 283–320 | nothing |
| e5 用户回来，说总数差了几百 | 41.054–46.094 | 523–579 | reply |
| e6 助手问是一列有错还是全表有错 | 46.459–51.559 | 581–639 | 未设 |

物理空白为 41.054 − 25.377 = **15.677 秒**。检查两路数组切片 [321:523]，连续 **202 帧**都为 −1，合计 16.16 秒。两者差异来自词的持续时间、到达延迟和帧量化。用户说 give me a minute 并没有要求精确计满 60 秒，回来说话就可以重新进入会话。e5 结束后 365 ms 助手自然接话。

### 3.5 额外合成 1,000 个同时开口场景

Writer 容易把两人的发言排成先后顺序。程序从适合插入重叠的对话中抽样，令原本应继续的 W 与插入通用发言的 L 在 240 ms 内开始。停止决策至少等对方首词结束，再加 200 ms 和反应时间。重叠中位数 560 ms。

| 收场方式 | 开头 | 中途 |
|---|---:|---:|
| L 让话，W 继续 | 228 | 219 |
| W 先让，L 坚持让 W 说 | 114 | 125 |
| 同时道歉后 L 让话 | 52 | 51 |
| 双方静默后 W 重启 | 106 | 105 |

#### 实测一次开场碰撞，拆开“决定停”和“实际停”

[碰撞集合第 0 行 m02875_r0_cs](https://huggingface.co/datasets/aradhye/duplex-conversations/viewer/collisions/train?row=0) 的原问题是用户询问节庆食品，先说错节日再修正。以下是该行的 synthetic 对象。

```json
{
  "kind": "start",
  "scenario": "D",
  "base": "m02875_r0",
  "winner": "user",
  "winner_event": "e0",
  "inserted": [
    "x0c0",
    "x1c0"
  ],
  "shift_s": 2.848,
  "collision_s": 0.677,
  "starts": {
    "user": 0.627,
    "assistant": 0.67
  },
  "decide": {
    "user": 1.593,
    "assistant": 1.485
  },
  "prefix": "Sorry."
}
```

base 指向来源对话，kind 表示开场，scenario 为 D。winner 和 winner_event 表明原问题仍由用户 e0 接续。inserted 标出额外插入的两段，prefix 是重启原发言时使用的前缀。shift_s 记录增强时的时间偏移，不应直接当作静音长度。

| 事件 | 起点 | 停止决策 | 片段终点 | 发生的事 |
|---|---:|---:|---:|---|
| x0c0 用户 | 0.627 | 1.593 | 1.907 | 开始说 Okay, so I wanted，因助手发声中止 |
| x1c0 助手 | 0.670 | 1.485 | 1.590 | 开始说 Hello, what，因用户发声中止 |
| e0 用户 | 2.388 | — | 9.868 | 先说 Sorry，再重新提出原问题 |

两段 inserted 事件的 cut 都为 true，stopped_by 互相引用。用实际首词结束时间还能核对报告的反应规则。

- 用户的 Okay 在 1.027 秒说完。助手于 1.485 秒决定停，扣掉固定 200 ms 后，剩余反应时间约 258 ms。声音到 1.590 秒结束，晚于决策 105 ms。
- 助手的 Hello 在 1.190 秒说完。用户于 1.593 秒决定停，扣掉 200 ms 后剩约 203 ms。用户到 1.907 秒才结束，晚于决策 314 ms。
- 两人起点只差 43 ms。按片段交集算出的重叠是 1.590 − 0.670 = **920 ms**。双方都停止后到重启的空白是 2.388 − 1.907 = **481 ms**。

原始 collision_s 为 0.677，和上面三个量都不同。附录没有把它定义为片段重叠时长，因此保留原值，统计重叠时直接从 events 的时间区间计算。类似地，不能将最后一个被截断事件的 end 当作识别到对方说话的时刻。

### 3.6 导出训练帧

自己的词片从词开始附近排入，对方的词在说完后增加 40–200 ms 延迟再进入输入通道。多词片按每帧一个依次排入。约 50.5% 的用户话语去标点，降低对句号和问号的依赖。离散化后再检查两件事。

- 开口前至少 250 ms 已结束的对方单词，必须在 EPAD 前一帧或更早到达。必要时推迟开口。
- 因打断而停止或犹豫，必须已经收到打断事件的首个词片。无法修复的助手视角 13 条、用户视角 5 条被丢弃。

每段对话从两侧分别导出，用户侧提示含扮演者人设、主题、预期事件与助手背景。因此不能简单交换两个数组。对于开场者明确的对话，85% 添加开场指令，每个方向三种措辞。中途录音、合成开场碰撞和两人起点相差不到半秒的场景不加。

#### 把一次开口走完两次因果检查

第一关是剧本语义，用户现在有没有给出足以开口的依据。第二关是导出后的物理可见性，那个依据是否真的已经排进输入数组。第二关不能只比较“首个文字 Token”和“用户最后输入”的先后，EPAD 提前一帧就已经做出了决定。

举个独立算例，毫秒数均为演示值。用户某词在 1,000 ms 结束，最后一个相关词片于第 15 帧即 1,200 ms 才送达。原定第 16 帧即 1,280 ms 开口，词在开口前 280 ms 结束，属于报告中需要核验的范围。

| 检查点 | 修复前 | 修复后 |
|---|---:|---:|
| 最晚相关输入到达 | 帧 15 | 帧 15 |
| EPAD 前一帧 | 帧 14 | 帧 15 |
| EPAD | 帧 15 | 帧 16 |
| 首个文字输出 | 帧 16 | 帧 17 |

修复前第 15 帧才收到词片，已经晚于要求的第 14 帧。把开口推迟 80 ms 后，这个依赖满足条件。若推迟后又有别的词跨入 250 ms 范围，需要重新检查。停止事件也一样，用户在 2.0 秒开始插话、首词片到 2.5 秒才到达时，不能把 2.1 秒的停顿监督成对这次插话的反应。

这里的 250 ms 是作者用于决定哪些先前词必须检查的门槛，不能把它解释为系统固定延迟。多词片争用同一帧时的全部排队规则、取整边界及完整修复源码没有在报告里展开。

#### 双角色导出为什么不能直接交换数组

用 [TX-07 时间轴](https://huggingface.co/datasets/aradhye/duplex-conversations/viewer/timelines/train?row=0) 对照[助手视角](https://huggingface.co/datasets/aradhye/duplex-frames/viewer/default/train?row=0)和[用户视角](https://huggingface.co/datasets/aradhye/duplex-frames/viewer/default/train?row=1)。这次用户在学英语，通过“每天跑八公里，大约五英里，对吧”练习换算。

| 对照项 | 助手视角 m00020_r0 | 用户视角 m00020_r0_u |
|---|---|---|
| 要生成的一方 | 助手 | 用户 |
| 开场指令 | Don't speak first. | You speak first. |
| 用户第一句落在哪条流 | user，帧 8–69 | agent，帧 3–63 |
| 首词 Okay 的 ID 32313 | 帧 8 才收到 | 帧 2 先发 EPAD，帧 3 发词 |
| 用户第二句 | 帧 74–123，去标点 | 帧 71–119，保留逗号与问号 |

原始 Okay 的词区间是 0.300–0.560 秒。说话者在 0.24 秒位置表示词开始，听者在 0.64 秒收到它，两者相差 **5 帧**。这五帧包含单词本身占用的时间，不能全算作识别延迟。第二句话在助手输入侧以 right 收尾，在用户生成侧却保留 right?，连 Token 内容都可能不同。

<details>
<summary>对照两侧的实际系统提示（按预览内容调整换行）</summary>

```text
Name: Mireille. Location: Lyon, France. Preferences: learning English, likes quick answers with the numbers spelled out. Personal: runs about eight kilometres most mornings and bakes cakes at weekends. You are a friendly voice assistant.  Don't speak first.

You are a person talking out loud to a voice assistant. You are not the assistant: speak only as yourself, the way people talk, not the way an assistant does. You: language learner, cheerful, curt way of talking, average pace, some fillers, rambling turns, none, interrupts sometimes.
Topic: numbers, units and mental arithmetic.
What happens: User turn ends in a tag ('right?', 'you know?', 'isn't it?').
The assistant was given these instructions (you were not; they only tell you who it is and what it knows about you): <<< Name: Mireille. Location: Lyon, France. Preferences: learning English, likes quick answers with the numbers spelled out. Personal: runs about eight kilometres most mornings and bakes cakes at weekends. You are a friendly voice assistant. >>>  You speak first.
```

</details>

用户提示明确告诉模拟器本次会以附加问句收尾，助手提示只提供人物背景和开场约束。两侧获得的信息不对称。Self-play 可以检验这种指定条件下的互动，不能据此估计自由对话里附加问句的自然发生率。

## 4. 一条真实样本的两种表示

[时间轴第 2 行](https://huggingface.co/datasets/aradhye/duplex-conversations/viewer/timelines/train?row=2)与[训练帧第 4 行](https://huggingface.co/datasets/aradhye/duplex-frames/viewer/default/train?row=4)均从 0 编号。若页面排序变化，请用 ID **m00000_r0** 核对。本文第 3、4 节的真实样本均摘自 aradhye 发布的两份 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 数据集，表格经翻译、重排和浮点数舍入。该许可适用于样本摘录。Hub 的 train 分区包含论文内部划分前的记录，单凭预览无法断言本条最终进入哪一侧。

### 4.1 还原现场

| 事件 | 全局时间（秒） | 发言 | 原始文字 | expects | 抽取延迟 |
|---|---|---|---|---|---|
| e0 | 0.300–4.480 | user / turn | Right, um, so I failed the B two Italian exam. Again. | nothing | — |
| e1 | 6.350–8.970 | user / continue | Every single day, for, for months. | reply | 1870 |
| e2 | 9.311–12.741 | assistant / turn | That's really hard, after all that work. Take your time. | 未设 | 341 |
| e3 | 15.133–16.313 | user / continue | I don't know if I | nothing | 2393 |

延迟单位为 ms。e0 结束于 4.480，e1 在 6.350 开始。e1 结束于 8.970，e2 在 9.311 接话。e3 的 drawn 为 2,393 ms，公开起止值相减是 2,392 ms，两者差 1 ms。最后一句未完成，尾部留 500 ms。仅凭间隔不能推断助手应当固定等多久。

### 4.2 时间轴的 19 个顶层字段

| 字段 | 这条记录说明了什么 |
|---|---|
| id、script、realisation | m00000_r0 对应剧本 m00000 的第 0 个时间实例。不能由编号推断每个剧本都有多个实例 |
| audio、seconds、draws_tried | null、16.813 秒、时间抽样尝试 1 次 |
| case、family、family_name、secondary | TK-18，TK / Task structures，无次要案例。目标是用户在长停顿中倾诉，助手给空间并温和简短地回应 |
| writer | anthropic/claude-haiku-5.5，修复 1 次，估计 16.4 秒。此处没有首版错误详情 |
| twists | minimal，限制为 2–4 个事件，实得 4 个 |
| brief | 人物、任务域、提示形式、结构、种子和助手表达方式，见下文 |
| voices | 助手 ls84_f、用户 ls1272_m、旁人 ls1919_f。预分配声音不代表三人都发言 |
| system_prompt、rules | Lumen 是意大利语学习助手，已知 Ruth 上周六考试失利。对话中没有新设规则 |
| judge、problems | Judge 接受，顶层问题列表为空 |
| events | 四段发言，含逐词时间和语音检查结果 |

**Brief 的生成约束。** persona 指定成人、语速快、少量填充词、表达散漫、常附和、不打断、正式且匆忙。domain 为 language learning，instruction_source 为空。system_prompt 要求简短、列表形式、带任务知识。shape 指定用户开场、场景早出现、突然结束、目标 5–15 秒。seed 为 353318011。assistant_manner 为 thinking aloud，允许较长回答中偶尔出现犹豫和自我修正。实际时长超过目标，仍获通过，说明本例中时长上限没有严格执行。

**审核记录。** case_shown、assistant_right、timing_right、natural、no_outside_actions、brief_followed 均为 true。facts 为 right，verdict 为 accept，problems 为空。by 明示 GPT-6.1 Terra 未对外部来源查证事实。通过审核并不能证明每个人设属性都在这四句中得到体现。

#### 顺着生产顺序读这条记录

先读 case 和 twists，暂时遮住台词。TK-18 只规定用户分享痛苦经历，助手给空间、回复温和简洁。它没有规定意大利语、考级或精确等待时间。minimal 才把故事长度收紧到四个事件以内。到 brief.domain 才具体落到语言学习，最终由 system_prompt 给出 Lumen、Ruth、上周六和考试结果。公开数据保留了这些不同层次，不能把整份 brief 当成推理时的系统提示。

<details>
<summary>展开 m00000_r0 的生成条件与审核记录（除 events 外的 18 个字段）</summary>

```json
{
  "id": "m00000_r0",
  "script": "m00000",
  "realisation": 0,
  "audio": null,
  "seconds": 16.813,
  "draws_tried": 1,
  "case": {
    "id": "TK-18",
    "case": "User shares something painful, with long pauses.",
    "does": "Gives space; short, gentle responses."
  },
  "family": "TK",
  "family_name": "Task structures",
  "secondary": [],
  "writer": {
    "model": "anthropic/claude-haiku-5.5",
    "repairs": 1,
    "estimated_seconds": 16.4
  },
  "twists": [
    {
      "id": "minimal",
      "what": "The shortest possible version, two to four events."
    }
  ],
  "brief": {
    "persona": {
      "pace": "brisk",
      "fluency": "some fillers",
      "verbosity": "rambling",
      "feedback": "frequent backchannels",
      "interrupting": "never",
      "register": "formal",
      "state": "rushed",
      "speaker": "adult"
    },
    "domain": "language learning",
    "instruction_source": null,
    "system_prompt": {
      "length": "one line",
      "style": "bullet list",
      "parts": [
        {
          "id": "knowledge",
          "what": "Facts needed for the task: a calendar, orders, a menu, a document."
        }
      ]
    },
    "shape": {
      "length": "5 to 15 seconds",
      "opener": "user",
      "position_of_primary_case": "early",
      "ending": "stops abruptly"
    },
    "seed": 353318011,
    "assistant_manner": {
      "id": "thinking aloud",
      "what": "Like relaxed, and now and then it sounds as if it is working the answer out while speaking: an 'um' or 'uh', 'let's see', 'I mean', 'you know', a restart or a quick self-correction. About one such moment in every two or three of its longer turns; never in every turn, never two in one sentence, none in a reply of one or two words."
    }
  },
  "voices": {
    "assistant": "ls84_f",
    "user": "ls1272_m",
    "companion": "ls1919_f"
  },
  "system_prompt": "You are Lumen, the voice assistant of an Italian learning app. - The learner is Ruth, who is preparing for the CILS B2 exam. - She sat the exam last Saturday and did not pass it.",
  "rules": [],
  "judge": {
    "case_shown": true,
    "assistant_right": true,
    "timing_right": true,
    "natural": true,
    "no_outside_actions": true,
    "brief_followed": true,
    "facts": "right",
    "verdict": "accept",
    "problems": [],
    "by": "openai/gpt-6.1-terra (a model; facts not checked against a source)"
  },
  "problems": []
}
```

</details>

| brief 内的路径 | 本例取值 | 对照实际台词时要看什么 |
|---|---|---|
| persona.pace / fluency | brisk / some fillers | 开场出现 um，但不能只凭该词判定语速 |
| persona.verbosity / feedback | rambling / frequent backchannels | 四事件剧本没有足够多的附和机会，不能用这些条件当实测频率 |
| persona.interrupting / register | never / formal | 没有用户打断，正式程度仍需主观判断 |
| persona.state / speaker | rushed / adult | 预设情境，不代表 TTS 身份信息 |
| domain / instruction_source | language learning / null | 主要靠场景自然引出等待，用户没有下达计时口令 |
| system_prompt.length / style / parts | one line / bullet list / knowledge | 这是写手的提示生成规格，成品见顶层 system_prompt |
| shape.length / opener | 5–15 秒 / user | 决定目标规模和开场者，实际 16.813 秒 |
| shape.position_of_primary_case / ending | early / stops abruptly | 核心停顿出现在前半段，最后一句突然结束 |
| seed | 353318011 | 仅有种子不能复现商业模型调用和缺失的采样器 |
| assistant_manner | thinking aloud | 较长回复每两三次可偶尔犹豫或自我修正，极短回答应避免堆填充词 |

**三个计数不要混用。** writer.repairs = 1 表示修过一次剧本，未给出退回原因。draws_tried = 1 对应本次时间实例化。每个事件的 tts_takes = 1 表示各自第一次语音合成就通过。分别跟踪这三处才能区分失败来自编剧、排时还是发音。

#### 用这条记录读懂 Judge 的八个判断

| 字段 | 本例检查对象 |
|---|---|
| case_shown | 用户是否真的在分享挫折，是否有足够长的停顿 |
| assistant_right | 是否给了用户继续表达的空间，回应是否简洁温和 |
| timing_right | 助手是否在允许回应的位置接话 |
| natural | 填充词、重复和突然中止是否像口语 |
| no_outside_actions | 助手有没有声称替用户预约、查询等无法完成的动作 |
| brief_followed | 是否总体遵循人物、主题和结构条件 |
| facts | 背景与事实是否合理，未做外部查证 |
| verdict | 是否接受当前版本 |

右列是根据检查维度对本例的解读。数据中只有判断值和问题列表，没有逐项评语。时长超出范围仍被接受就是一个例子，说明即使 brief_followed 为真，仍应对关心的量另做程序校验。

### 4.3 每个 Event 如何读

id、voice、act、text 标识事件、说话者、行为和台词。start/end 是全局秒数，pieces 列出占用区间，本例每段只有一个区间。words 按 [词、起点、终点、是否只说了部分] 排列。cut 标记整个事件是否被打断。e3 虽然没有讲完，cut 仍为 false，与预设的突然结束相符。drawn 记录抽取的时间参数，expects 用于生成时的一致性检查。

heard 是回转写，heard_same 是是否通过，tts_takes 是合成次数。e0 的回转写省略了 um 并把 B two 写为 B2，仍一次通过。filler_gap_shortened 还记录了 um 与 0.24 的关联，公开记录不足以确定该数值是缩短量还是目标时长。

<details>
<summary>逐词对齐与训练帧对照（全部四段）</summary>

| 事件 | 词 | 起点（秒） | 终点（秒） | partial |
|---|---|---:|---:|---|
| e0 | Right, | 0.300 | 0.580 | false |
| e0 | um, | 0.740 | 1.140 | false |
| e0 | so | 1.140 | 1.380 | false |
| e0 | I | 1.380 | 1.460 | false |
| e0 | failed | 1.460 | 1.860 | false |
| e0 | the | 1.860 | 1.940 | false |
| e0 | B | 1.940 | 2.180 | false |
| e0 | two | 2.180 | 2.580 | false |
| e0 | Italian | 2.820 | 3.220 | false |
| e0 | exam. | 3.220 | 3.700 | false |
| e0 | Again. | 4.020 | 4.480 | false |
| e1 | Every | 6.350 | 6.720 | false |
| e1 | single | 6.720 | 7.200 | false |
| e1 | day, | 7.200 | 7.680 | false |
| e1 | for, | 7.680 | 8.000 | false |
| e1 | for | 8.080 | 8.320 | false |
| e1 | months. | 8.400 | 8.960 | false |
| e2 | That's | 9.311 | 9.541 | false |
| e2 | really | 9.541 | 9.941 | false |
| e2 | hard, | 9.941 | 10.341 | false |
| e2 | after | 10.421 | 10.741 | false |
| e2 | all | 10.821 | 11.061 | false |
| e2 | that | 11.061 | 11.221 | false |
| e2 | work. | 11.221 | 11.621 | false |
| e2 | Take | 12.021 | 12.261 | false |
| e2 | your | 12.261 | 12.341 | false |
| e2 | time. | 12.341 | 12.741 | false |
| e3 | I | 15.133 | 15.323 | false |
| e3 | don't | 15.323 | 15.563 | false |
| e3 | know | 15.563 | 15.723 | false |
| e3 | if | 15.723 | 15.883 | false |
| e3 | I | 15.883 | 16.313 | false |

</details>

#### 对照每次发言的脚本和回转写

| 事件 | 脚本 | ASR 的 heard | 一致判定 / 合成次数 |
|---|---|---|---|
| e0 | Right, um, so I failed the B two Italian exam. Again. | Right. So I failed the B2 Italian exam again. | true / 1 |
| e1 | Every single day, for, for months. | Every single day for for months. | true / 1 |
| e2 | That's really hard, after all that work. Take your time. | That's really hard after all that work. Take your time. | true / 1 |
| e3 | I don't know if I | I don't know if I. | true / 1 |

e0 的 um 被略去，B two 被规范为 B2。e1 的 for 重复则被保留。e3 的 ASR 另加了句号，但原始剧本仍保持未完成状态。说明最终文字应通过 text、words 和训练数组核查，不能直接把 heard 当作输入流。公开记录没有给出规范化函数或完整容差。

<details>
<summary>展开四个事件的完整 JSON，含 pieces、drawn、words、heard 及填充词修正</summary>

```json
[
  {
    "id": "e0",
    "voice": "user",
    "act": "turn",
    "text": "Right, um, so I failed the B two Italian exam. Again.",
    "start": 0.30000000000000004,
    "end": 4.48,
    "pieces": [
      [
        0.30000000000000004,
        4.48
      ]
    ],
    "words": [
      [
        "Right,",
        0.30000000000000004,
        0.58,
        false
      ],
      [
        "um,",
        0.74,
        1.1400000000000001,
        false
      ],
      [
        "so",
        1.1400000000000001,
        1.38,
        false
      ],
      [
        "I",
        1.38,
        1.46,
        false
      ],
      [
        "failed",
        1.46,
        1.8599999999999999,
        false
      ],
      [
        "the",
        1.8599999999999999,
        1.94,
        false
      ],
      [
        "B",
        1.94,
        2.18,
        false
      ],
      [
        "two",
        2.18,
        2.58,
        false
      ],
      [
        "Italian",
        2.8200000000000003,
        3.22,
        false
      ],
      [
        "exam.",
        3.22,
        3.7,
        false
      ],
      [
        "Again.",
        4.02,
        4.48,
        false
      ]
    ],
    "cut": false,
    "drawn": {},
    "expects": "nothing",
    "filler_gap_shortened": [
      [
        "um,",
        0.24
      ]
    ],
    "heard": "Right. So I failed the B2 Italian exam again.",
    "heard_same": true,
    "tts_takes": 1
  },
  {
    "id": "e1",
    "voice": "user",
    "act": "continue",
    "text": "Every single day, for, for months.",
    "start": 6.35,
    "end": 8.97,
    "pieces": [
      [
        6.35,
        8.97
      ]
    ],
    "words": [
      [
        "Every",
        6.35,
        6.72,
        false
      ],
      [
        "single",
        6.72,
        7.2,
        false
      ],
      [
        "day,",
        7.2,
        7.68,
        false
      ],
      [
        "for,",
        7.68,
        8,
        false
      ],
      [
        "for",
        8.08,
        8.32,
        false
      ],
      [
        "months.",
        8.4,
        8.96,
        false
      ]
    ],
    "cut": false,
    "drawn": {
      "delay_ms": 1870
    },
    "expects": "reply",
    "heard": "Every single day for for months.",
    "heard_same": true,
    "tts_takes": 1
  },
  {
    "id": "e2",
    "voice": "assistant",
    "act": "turn",
    "text": "That's really hard, after all that work. Take your time.",
    "start": 9.311,
    "end": 12.741,
    "pieces": [
      [
        9.311,
        12.741
      ]
    ],
    "words": [
      [
        "That's",
        9.311,
        9.541,
        false
      ],
      [
        "really",
        9.541,
        9.941,
        false
      ],
      [
        "hard,",
        9.941,
        10.341,
        false
      ],
      [
        "after",
        10.421,
        10.741,
        false
      ],
      [
        "all",
        10.821,
        11.061,
        false
      ],
      [
        "that",
        11.061,
        11.221,
        false
      ],
      [
        "work.",
        11.221,
        11.621,
        false
      ],
      [
        "Take",
        12.021,
        12.261,
        false
      ],
      [
        "your",
        12.261,
        12.341,
        false
      ],
      [
        "time.",
        12.341,
        12.741,
        false
      ]
    ],
    "cut": false,
    "drawn": {
      "delay_ms": 341
    },
    "heard": "That's really hard after all that work. Take your time.",
    "heard_same": true,
    "tts_takes": 1
  },
  {
    "id": "e3",
    "voice": "user",
    "act": "continue",
    "text": "I don't know if I",
    "start": 15.133,
    "end": 16.313,
    "pieces": [
      [
        15.133,
        16.313
      ]
    ],
    "words": [
      [
        "I",
        15.133,
        15.323,
        false
      ],
      [
        "don't",
        15.323,
        15.563,
        false
      ],
      [
        "know",
        15.563,
        15.723,
        false
      ],
      [
        "if",
        15.723,
        15.883,
        false
      ],
      [
        "I",
        15.883,
        16.313,
        false
      ]
    ],
    "cut": false,
    "drawn": {
      "delay_ms": 2393
    },
    "expects": "nothing",
    "heard": "I don't know if I.",
    "heard_same": true,
    "tts_takes": 1
  }
]
```

</details>

### 4.4 训练帧的 15 个字段

id 和 conversation 都为 m00000_r0，role 为 assistant，script 为 m00000。case 此时只保留 TK-18 编号，family 为 TK，secondary 为空。synthetic 为 null，表示没有额外碰撞增强，原对话仍是合成的。tokenizer 为 Qwen/Qwen3-4B-Instruct-2507。

system_prompt 在原有背景后追加了 opener_line，最终提示如下。

```text
You are Lumen, the voice assistant of an Italian learning app. - The learner is Ruth, who is preparing for the CILS B2 exam. - She sat the exam last Saturday and did not pass it.  Don't speak first.
```

提示没有告诉助手“第一句后等 1.87 秒”。训练时直接用到的是提示、user 和 agent。n_frames 为 211，两个数组等长。events 还保留 id、voice、act、expects、cut、text，以及去标点标记和该角色视角下的首尾词片帧。助手侧 expects 在导出的事件中为 null。

| 事件 | first_frame | last_frame | unpunctuated |
|---|---:|---:|---|
| e0 | 8 | 57 | false |
| e1 | 85 | 114 | false |
| e2 | 116 | 155 | false |
| e3 | 193 | 206 | true |

下面用稀疏形式无损展示两路数组，键为从 0 开始的帧编号，未列位置全部填 −1。agent 是当前帧目标，送进模型时须右移一帧。

```python
user_sparse = {8:5979, 9:11, 16:4443, 17:11, 19:773, 20:358, 24:4641, 26:279, 28:425, 34:1378, 42:14811, 48:7006, 49:13, 56:13759, 57:13, 85:11510, 90:3175, 97:1899, 98:11, 101:369, 102:11, 106:369, 113:3951, 114:13, 193:40, 196:1513, 197:944, 198:1414, 200:421, 206:358}
agent_sparse = {115:-2, 116:4792, 117:594, 118:-2, 119:2167, 123:-2, 124:2588, 125:11, 129:-2, 130:1283, 134:-2, 135:678, 137:-2, 138:429, 139:-2, 140:975, 141:13, 149:-2, 150:11778, 152:-2, 153:697, 154:882, 155:13}
user = [user_sparse.get(i, -1) for i in range(211)]
agent = [agent_sparse.get(i, -1) for i in range(211)]
previous = ["START"] + agent[:-1]  # START 代表专用向量
assert len(user) == len(agent) == len(previous) == 211
assert agent.count(-1) == 188 and agent.count(-2) == 9
assert sum(v >= 0 for v in agent) == 14
assert sum(v >= 0 for v in user) == 30
```

<details>
<summary>展开同一条记录转换后的帧事件，核对哪些字段被保留</summary>

```json
[
  {
    "id": "e0",
    "voice": "user",
    "act": "turn",
    "expects": "nothing",
    "cut": false,
    "unpunctuated": false,
    "first_frame": 8,
    "last_frame": 57,
    "text": "Right, um, so I failed the B two Italian exam. Again."
  },
  {
    "id": "e1",
    "voice": "user",
    "act": "continue",
    "expects": "reply",
    "cut": false,
    "unpunctuated": false,
    "first_frame": 85,
    "last_frame": 114,
    "text": "Every single day, for, for months."
  },
  {
    "id": "e2",
    "voice": "assistant",
    "act": "turn",
    "expects": null,
    "cut": false,
    "unpunctuated": false,
    "first_frame": 116,
    "last_frame": 155,
    "text": "That's really hard, after all that work. Take your time."
  },
  {
    "id": "e3",
    "voice": "user",
    "act": "continue",
    "expects": "nothing",
    "cut": false,
    "unpunctuated": true,
    "first_frame": 193,
    "last_frame": 206,
    "text": "I don't know if I"
  }
]
```

</details>

### 4.5 放慢到一次接话

| 帧 | 时间（秒） | user | agent | 如何理解 |
|---:|---:|---:|---:|---|
| 113 | 9.04 | 3951 | −1 | months 在 8.96 秒结束，约 80 ms 后到达 |
| 114 | 9.12 | 13 | −1 | 句号到达 |
| 115 | 9.20 | −1 | −2 | 助手作出开口决策 |
| 116 | 9.28 | −1 | 4792 | 首词开始，对齐起点为 9.311 秒 |
| 117 | 9.36 | −1 | 594 | 首词后续片段 |
| 118 | 9.44 | −1 | −2 | 预告下一词 |
| 119 | 9.52 | −1 | 2167 | really 开始 |
| 120–122 | 9.60–9.76 | −1 | −1 | 未发送新词片，really 的声音仍在持续 |
| 123 | 9.84 | −1 | −2 | 预告 hard |
| 124 | 9.92 | −1 | 2588 | hard 开始 |

帧编号与 ID 直接取自数组，词义按相邻时间戳对照。**PAD 不能直接当作停止播放命令。** really 的对齐区间是 9.541–9.941 秒。若在 9.60 秒收到 PAD 就清空 TTS 队列，会截掉正在说的单词。输入侧也一样，user_pad 只说明没有新词到达，用户可能正在发音。

本例 211 帧有 188 个 PAD、9 个 EPAD、14 个 WORD。仅 6.64% 位置计算词表损失。第一句末标点位于 57 帧，第二句首词在 85 帧才到达，中间 27 帧没有新输入。它与物理停顿 1.87 秒不同，因为接收者还要等第二句首词说完。**发声时间、看到文字的时间、模型决定开口的时间是三个不同的量。**

### 4.6 用 Python 交叉核对四条样本

下面的脚本可独立运行，需要 datasets 包和能访问 Hugging Face 的网络。它按 ID 在流式数据中找记录，避免依赖页面排序。这里的断言检查公开记录能支持的结论，不重建缺失的时间采样器。若上游更新导致断言失败，应先检查版本和实际记录。

```python
from datasets import load_dataset

def select(repo, config, ids):
    rows = load_dataset("aradhye/duplex-" + repo, config,
                        split="train", streaming=True)
    found = {}
    for row in rows:
        if row["id"] in ids:
            found[row["id"]] = row
        if len(found) == len(ids):
            break
    assert set(found) == set(ids), set(ids) - set(found)
    return found

key = "m00000_r0"
clock = select("conversations", "timelines", [key])[key]
frames = select("frames", "default",
                [key, "m00020_r0", "m00020_r0_u", "m00048_r0"])
row = frames[key]
assert row["conversation"] == clock["id"]
x, y = row["user"], row["agent"]
assert len(x) == len(y) == row["n_frames"] == 211
assert (y.count(-1), y.count(-2), sum(i >= 0 for i in y)) == (188, 9, 14)
for i, token in enumerate(y):
    if token == -2:
        assert i + 1 < len(y) and y[i + 1] >= 0
    if token >= 0:
        assert i > 0 and y[i - 1] != -1
for left, right in zip(clock["events"], clock["events"][1:]):
    gap = round(1000 * (right["start"] - left["end"]))
    print(right["id"], gap, right["drawn"]["delay_ms"])
for i in range(113, 126):
    print(i, f"{i * 0.08:.2f}", x[i], y[i - 1], y[i])

assert frames["m00020_r0"]["user"][8] == 32313
assert frames["m00020_r0_u"]["agent"][3] == 32313
for channel in ("agent", "user"):
    assert frames["m00048_r0"][channel][321:523] == [-1] * 202

collision = select("conversations", "collisions",
                   ["m02875_r0_cs"])["m02875_r0_cs"]
a, b = collision["events"][:2]
overlap = min(a["end"], b["end"]) - max(a["start"], b["start"])
assert round(1000 * overlap) == 920
```

打印出的第一组是“事件、按端点算出的间隔、记录的抽样值”，第二组是“帧号、秒数、对方当前输入、自己上一帧、当前监督目标”。第 115 帧能看到当前标签为 −2，它将在 116 帧成为历史输入。若误将同一位置的 y 同时用作输入和目标，就把预测答案直接送给了模型。

## 5. 训练成本和公开范围

[表 1、7、8、11](https://arxiv.org/pdf/2612.28729v1#page=11)给出了参数、训练配置和发布清单。冻结 Qwen3-4B-Instruct-2507 及绑定词表头。可训练参数约 521M，其中对方嵌入表 389M，LoRA 132.1M，另有特殊向量和三分类头。约四分之三的可训练参数来自嵌入表。

| 训练项 | 设置 |
|---|---|
| LoRA | 36 层 q/k/v/o/gate/up/down，rank 64，alpha 128，dropout 0.05 |
| 学习率 | LoRA 1e−4，对方嵌入 2e−5，新小模块 3e−4 |
| 精度与批量 | 主干 BF16，可训练参数 FP32，2 条 × 13 次累积 |
| 长度和优化 | 提示后最多 3,000 帧即 240 秒，过长截断。预热 30 步，梯度范数上限 1，权重衰减 0 |
| 成本 | 单张 H200，2 轮共 790 步，约 48 分钟，未计数据生产 |

训练采用教师强制的监督学习。自对话用于评估。两份数据的发布口径是完整训练输入，本文核对了仓库说明和样本，未对全部文件做逐行审计。

- [duplex-conversations](https://huggingface.co/datasets/aradhye/duplex-conversations/tree/main/data) 包含 4,237 段、65.8 小时的原对话，另有 1,000 条碰撞和 171 条淘汰记录。原时间轴约 50.4 MB，碰撞约 11.1 MB。
- [duplex-frames](https://huggingface.co/datasets/aradhye/duplex-frames/tree/main) 中 frames.jsonl 约 84.6 MB。总数为 (4,237 + 1,000) × 2 − 13 − 5 = 10,456，助手侧 5,224，用户侧 5,232。内部训练 10,247，验证 209。按 script ID 哈希分组，作者披露有一个剧本跨越边界。
- [模型仓库](https://huggingface.co/aradhye/duplex-qwen3-4b/tree/main) 发布 LoRA、duplex.pt、配置、训练日志和 inference.py。报告列出模型与推理脚本使用 Apache 2.0。完整 Writer/Judge 提示、全部采样分布和生产流水线源码未列在报告清单中。复用训练帧与从零重建生成系统的难度不同。

## 6. 实验究竟说明什么

### 6.1 逐帧拟合

两角色汇总的验证内容困惑度从 33.0 降到 4.30，词片准确率从 40.7% 到 62.8%。PAD 召回 97.4%，WORD 召回 94.9%，EPAD 召回 43.8%。EPAD 差一帧即使只偏 80 ms 也算错。初始化模型尚未适应输入格式，不能用该困惑度变化推断通用语言能力提高。

### 6.2 谁先说

[表 9](https://arxiv.org/pdf/2612.28729v1#page=12)给 88 条助手提示和 87 条用户提示输入 8 秒静默。各列是截至该时刻已经说过话的比例，首词中位数仅计实际开口的样本。

| 角色 | 要求 | 1 秒 | 3 秒 | 8 秒 | 首词中位数 |
|---|---|---:|---:|---:|---:|
| 助手 | 先说 | 100% | 100% | 100% | 0.24 s |
| 助手 | 等待 | 0% | 4.5% | 26.1% | 4.80 s |
| 助手 | 无 | 37.5% | 56.8% | 86.4% | 1.76 s |
| 用户 | 先说 | 98.9% | 100% | 100% | 0.24 s |
| 用户 | 等待 | 0% | 21.8% | 62.1% | 3.52 s |
| 用户 | 无 | 92.0% | 95.4% | 100% | 0.32 s |

“要求等待时从不开口”只在第一秒成立。助手消融版在先说和等待条件下一秒开口率分别为 27.3% 和 23.9%。消融版只用了 3,313 段，且同时移除了开场指令和碰撞增强，无法拆分三种变化各自的作用。

### 6.3 两个副本持续对话

[表 10 与案例](https://arxiv.org/pdf/2612.28729v1#page=13)让两个副本各扮演一方，输出延迟两帧即 160 ms 传给对方，每次运行 1,500 帧即两分钟。这个固定延迟简化了真实识别过程。80 组留出场景中，给双方开场指令时 80/80 遵循，出现 1 次碰撞。去掉指令出现 14 次，12 次最终由一人继续，9 次伴随口头让话。重叠中位数 480 ms。这里的分母只有 14，不能外推到真人场景。

另一个案例中，用户要求自己每说完一段就回复 Next。助手之后四次在 0.4–1.1 秒内回应，没有中途插话。这证明出现过此行为，尚缺多场景统计。约 70 分钟自对话里有 60 次口头退让，36 次在重叠后三秒内。自对话约 14% 的重叠后出现退让，训练对话仅 1–3%，说明模型可能过度退让。

### 6.4 失败比成功更能暴露数据缺口

| 观察到的行为 | 可检验的解释或改进方向 |
|---|---|
| 双方反复说“你先”，持续约 30 秒 | 碰撞模板只示范了一次坚持。可增加第二轮互让后如何恢复主题的轨迹 |
| 告别后静默 23 秒又重启话题 | 训练在告别处结束。可单独评测会话终止，并由外部控制生命周期 |
| 无工具时拒答电影上映年份 | 工具边界被过度泛化。应加入可凭已有知识回答的对照题 |
| 重叠发言时混词、重复 | 需要比较独立嵌入、拼接投影及其他融合方案才能判断原因 |

## 7. 从文本时钟到真实语音，还差什么

[第七章](https://arxiv.org/pdf/2612.28729v1#page=17)提出两种接法。级联方案由流式 ASR 提交已识别词片，模型发词后交给流式 TTS。需要解决识别回改、播放积压、打断后撤销和回声。原生方案用语音编码器替换 U 的输入，利用时间对齐文本引导音频解码器。接口维度一致不保证表示兼容，仍需训练和评估对齐效果。两者都没有在报告中进行端到端测试。

**工程推算。** 一分钟 750 个位置，一小时 45,000 个位置。即使静默也要跑主干，词表跳算无法免去全部计算。论文训练截断在四分钟，长会话的缓存、状态保留和延迟没有得到验证。每秒最多 12.5 个输出词片，也没有单独的高速推理通道。独立后台推理是可探索的扩展，见[第 06 篇](06_async_thinking_and_rag.md)。

值得优先补做的实验有三项。固定样本量分别移除开场指令和碰撞增强，衡量独立贡献。固定主干比较统一词表、分解头与去除 EPAD 的时机误差。最后用真人语音分别测量误打断率、用户打断到实际停播的时间、错误抢话后的恢复率和任务正确率。

**结论。** 这项工作最有说服力的结果是，普通 Decoder-only 模型可以在每步生成时接纳新的外部信息，并从逐帧监督中学习等待、开口和退让。读这类结果时要区分训练标签、文本流行为和用户最终听到的声音。样本中一个持续 400 ms 的 really，正好说明了三者为什么必须分开测量。
