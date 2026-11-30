# LangSmith Trace 笔记：deepagents-course
- **框架版本**: `deepagents 0.7.40` | **深度**: `0`

---

### 👤 User

> 请调研 LangGraph / Deep Agents 中的 Context Quarantine（上下文隔离）设计思路，并完成一次收集、分析与写作。

---

### 🤖 AI `(zai-org/GLM-5.2 | In: 2731, Out: 543, Total: 3274)`

好的，我将严格按照三阶段流程推进这次关于 **LangGraph / Deep Agents 中 Context Quarantine（上下文隔离）设计思路**的调研任务。

首先进入 **【收集】阶段**，委派 researcher 进行主题调研。

#### 🛠️ Tool Call: `task` (subagent: `researcher`)

<details>
<summary>点击展开委派任务描述 (description)</summary>


请调研 LangGraph / Deep Agents 中的 Context Quarantine（上下文隔离）设计思路。

调研目标：
1. 搞清楚 "Context Quarantine"（上下文隔离）这一概念在 LangGraph 和 Deep Agents 架构中的含义、动机与要解决的问题。
2. 调研 LangGraph 中实现上下文隔离的具体机制，例如：
   - Subgraph（子图）与状态隔离（state isolation / private channels）
   - 多 agent / supervisor 架构中如何隔离各 agent 的上下文
   - Context 窗口管理、消息裁剪（message trimming / summarization）
   - Command 对象、状态通道（channels）与 reducer 机制如何支持隔离
3. 调研 "Deep Agents"（深度/多层 agent 系统）中上下文隔离的设计思路，例如：
   - 层级化 agent（hierarchical agents）中父/子 agent 的上下文边界
   - 任务委派（handoff / delegation）时如何传递与隔离上下文
   - 防止上下文污染（context pollution）、跨 agent 信息泄漏的设计
4. 对比业界其他框架（如 AutoGen、CrewAI、OpenAI Swarm）在上下文隔离上的做法，突出 LangGraph 的取舍。
5. 收集官方文档、博客、GitHub issue / PR、示例代码等来源，标注关键链接。

请输出精炼的调研要点（bullet 形式），包含：
- 概念定义与动机
- LangGraph 的具体机制（附代码/配置示例要点）
- Deep Agents 的隔离设计
- 与其他框架的对比
- 关键信息来源链接
- 仍存在的不确定点或争议

请尽量引用可查证的来源（官方文档优先）。


</details>

---

#### 📦 Tool Output: `task` (`success`)

<details>
<summary>点击展开子 Agent 返回结果</summary>


I now have comprehensive information. Let me compile the structured research findings.

---

## 调研要点：LangGraph / Deep Agents 中的 Context Quarantine（上下文隔离）

### 一、概念定义与动机

- **Context Quarantine** = 将上下文隔离到各自独立的线程/agent 实例中，每个由一个或多个 LLM 单独使用 [来源 6: langchain-ai/how_to_fix_your_context]
- **核心问题**：agent 使用工具（web search、文件读取、DB 查询）时，中间结果迅速填满上下文窗口，导致 context bloat（上下文膨胀）和 context pollution（上下文污染）[来源 4: docs.langchain.com/deepagents/subagents]
- **动机**：隔离详细工作 → 主 agent 只收到最终结果，而非产生结果的数十次工具调用 [来源 4]
- LangChain 官方将 context engineering 分为四策略：Write / Select / Compress / **Isolate**（隔离即"拆分上下文以帮助 agent 执行任务"）[来源: github.com/langchain-ai/context_engineering]

### 二、LangGraph 的具体隔离机制

**1. Subgraph 与 State Isolation**
- 子图拥有独立 `TypedDict` state schema，内部 key **不会污染**父图命名空间 [来源 1: shafiqulai.github.io/blog_13]
- 两种模式：
  - **Shared state keys**：父子共享 key（如 `messages`），子图直接 `add_node` 即可，自动读写同一 channel [来源: langchain-ai.github.io/langgraph/how-tos/subgraph]
  - **Different schemas（无共享 key）**：需在 node 函数内手动调用子图，做 state 转换——"常用于多 agent 系统中为每个 agent 保持私有消息历史" [来源: 同上]
- 并发子图修改同一 shared key 时，通过 **reducer** 机制合并，避免竞态 [来源 4: forum.langchain.com/t/how-does-state-work-in-langgraph-subgraphs]

**2. Command 对象与 Handoff**
- `Command(goto=..., update=..., graph=Command.PARENT)` 同时控制**控制流 + 状态更新** [来源: github.com/langchain-ai/langgraph multi_agent.md]
- `Command.PARENT` 允许子图内节点导航到父图中其他 agent 节点——跨 agent handoff 的核心机制 [来源: 同上]
- Handoff 时**只传递 `update` payload 中的显式数据**，子图完整内存状态不会隐式拷贝到父图 [来源 2: forum.langchain.com/t/state-is-not-being-copied-between-sub-graphs]
- 共享 key 的更新必须在父图 state 中定义 **reducer**（如 `add_messages`）[来源: nightcat.cloudns.asia langgraph command how-to]

**3. 消息裁剪与摘要**
- `trim_messages(strategy="last", max_tokens=N, include_system=True)`：保留最近消息，裁剪旧消息 [来源: c-sharpcorner.com article]
- **Summarization**：用第二个 LLM 将旧消息压缩为摘要，替换原始消息，保留近期消息不变 [来源: medium.com/codetodeploy]
- `RemoveMessage` 操作从 checkpoint 中删除过期消息 [来源: fast.io/resources/langchain-context-window]
- **State Channel Management**：将原始数据存入独立 state 字段（如 `sensor_data`），只向 LLM 传递合成后的精简版本 [来源: c-sharpcorner.com article]

**4. Field-based Context Isolation**
- state schema 中不同字段隔离不同类型上下文，每个节点只访问与其功能相关的字段 [来源: deepwiki.com/langchain-ai/context_engineering/2.4-isolate-context-strategy]

### 三、Deep Agents 的隔离设计

**1. Subagent 架构（核心隔离机制）**
- 内置 `task` 工具创建**临时子 agent**，隔离执行重任务，仅返回最终报告 [来源 2: docs.langchain.com/deepagents/overview]
- 两种 context mode：
  - **`isolated`（默认）**：子 agent 只看到任务描述，无父对话历史——"quarantine 的最严格形式" [来源: vadim.blog/langgraph-deep-agents-subagents]
  - **`fork`**：继承父 agent 的完整对话历史 + state，用于"继续父已开始的工作"；fork 不能再调用 `task`，必须独立完成 [来源: docs.langchain.com/deepagents/subagents]
- `task` 工具**故意不传递 `structured_response`** 之间主 agent 和子 agent [来源 5: forum.langchain.com/t/preventing-sub-agents-structured-output]

**2. 四层 Context Management（middleware 实现）**
- **Input context**：system prompt、memory、skills、tool prompts
- **Compression**：内置 offloading + summarization 压缩对话历史和大中间结果
- **Isolation**：subagent 隔离重子任务，仅返回最终结果
- **Long-term memory**：虚拟文件系统持久化存储，跨线程携带信息 [来源 2: docs.langchain.com/deepagents/overview]

**3. Offloading 与 Summarization 的协同**
- Summarization 处理**缓慢增长**（对话历史逐步膨胀）
- Offloading 处理**突发尖峰**（单次 web fetch / SQL dump 占用大量 token）→ 写入虚拟文件系统，用 200-token 指针替代 60,000-token 响应 [来源 3: vadim.blog/langgraph-deep-agents-context-engineering]
- 四个协作 middleware 模块：`_message_eviction.py`（主动工具结果驱逐）、`_blob_offload.py`（内容寻址 blob 卸载）、`summarization.py`（触发式 LLM 摘要 + 全历史卸载）、`_overflow_clip.py`（反应式溢出裁剪作为最后防线）[来源 4: zread.ai/langchain-ai/deepagents]

**4. Middleware 固定顺序（10 层）**
- TodoListMiddleware → MemoryMiddleware → SkillsMiddleware → FilesystemMiddleware → SubAgentMiddleware → SummarizationMiddleware → AnthropicPromptCachingMiddleware → ... [来源: linkedin.com Rick Hightower]

### 四、与其他框架的对比

| 维度 | LangGraph / Deep Agents | OpenAI Swarm | AutoGen | CrewAI |
|------|------------------------|-------------|---------|--------|
| **隔离模型** | Subgraph 私有 state + subagent isolated/fork mode + 显式 state 转换 | 共享 messages 列表，handoff 时全量传递；`context_variables` dict 共享 | GroupChatManager 管理对话历史，所有 agent 共享同一对话流 | 角色 + 任务驱动，memory 对象管理短/长期记忆 |
| **上下文控制粒度** | 最细：field-level state schema 隔离 + reducer 合并 + Command 精确 payload | 最粗：全量消息列表传递，无自动裁剪 [来源: readmedium.com 技术对比] | 中等：对话历史共享，可自定义 | 中等：自动 embedding 记忆管理 |
| **裁剪/摘要** | 内置 `trim_messages` + summarization middleware + offloading | 无内置，需手动处理 [来源: 同上] | 无内置 | 内置 memory 系统 |
| **设计取舍** | 显式控制、可组合、可持久化，但学习曲线陡 | 极简、易学，但生产能力弱 | 对话隐喻适合辩论/批判场景 | 角色结构适合生产团队模拟 |

**LangGraph 的核心取舍**：用更高的复杂度换取最细粒度的上下文控制——state schema、reducer、Command payload 都是显式的，开发者完全掌控什么信息在什么边界传递 [来源: 多个对比文章]

### 五、关键信息来源

1. **LangGraph Subgraphs 官方文档**: https://langchain-ai.github.io/langgraph/how-tos/subgraph
2. **LangGraph multi_agent.md（Command/handoff）**: https://github.com/langchain-ai/langgraph/blob/main/docs/docs/concepts/multi_agent.md
3. **Deep Agents overview**: https://docs.langchain.com/oss/python/deepagents/overview
4. **Deep Agents Subagents**: https://docs.langchain.com/oss/python/deepagents/subagents
5. **context_engineering repo（Isolate 策略）**: https://github.com/langchain-ai/context_engineering
6. **how_to_fix_your_context repo（Context Quarantine 定义）**: https://github.com/langchain-ai/how_to_fix_your_context
7. **DeepWiki: Isolate Context Strategy**: https://deepwiki.com/langchain-ai/context_engineering/2.4-isolate-context-strategy
8. **Deep Agents ARCHITECTURE.md**: https://github.com/langchain-ai/deepagents/blob/main/libs/ARCHITECTURE.md
9. **Vadim's blog（isolated vs fork 深度分析）**: https://vadim.blog/langgraph-deep-agents-subagents
10. **langgraph-hierarchies（第三方层级化隔离库）**: https://github.com/korrino222/langgraph-hierarchies

### 六、不确定点与争议

- **Fork mode 仍为 beta**（需 `deepagents>=0.7.13`），cache miss 问题未完全解决 [来源 4: docs.langchain.com/deepagents/subagents]
- **并发子图共享 key 的语义**：论坛讨论显示，子图 1 完成后子图 2 是否能看到子图 1 的修改，取决于 checkpoint 边界时机，行为不够直观 [来源 4: forum.langchain.com]
- **Deep Agents vs 纯 LangGraph graph 的边界**：社区讨论指出，对于可预测的工作流（如 ETL），纯 graph 更可靠；Deep Agents 的 context quarantine 优势主要体现在探索性、不可预测的任务中 [来源 5: forum.langchain.com/t/preventing-sub-agents]
- **langgraph-hierarchies 作者认为**：flat delegation（supervisor handoffs、Deep Agents task tool）在生产深度嵌套场景会遇到"production wall"，需要递归子图 + 声明式 `SubagentPolicy`（clear/merge/discard per boundary）——这是对 Deep Agents 隔离模型的批评与扩展 [来源 2: github.com/korrino222/langgraph-hierarchies]
- **Swarm 的"无状态"设计是否算隔离**：Swarm 不存储跨调用状态，memory 完全由开发者控制——这是一种"被动隔离"，与 LangGraph 的"主动隔离"哲学不同


</details>

---

### 🤖 AI `(zai-org/GLM-5.2 | In: 5523, Out: 2724, Total: 8247)`

researcher 返回了非常详尽的调研要点。现在进入 **【分析】阶段**，我在此总结核心洞见与取舍点。

---

## 主 Agent 分析：核心洞见与取舍点

基于 researcher 的调研，我提炼出 **3 条核心洞见**：

**洞见一：隔离的本质是"信息边界的显式化"，而非单一机制。**
LangGraph 的 Context Quarantine 是一套从粗到细的分层体系——field-level state schema 隔离（最细）→ subgraph 私有命名空间（中等）→ Deep Agents 的 isolated/fork subagent（任务级）。其核心哲学是让开发者**显式控制什么信息在什么边界传递**，而非像 Swarm 那样全量共享。代价是陡峭的学习曲线（需手动定义 schema、reducer、Command payload），换来的是生产级精确性与可预测性。

**洞见二："隔离"与"压缩"是互补关系，而非替代。**
Deep Agents 的四层 context management 揭示：isolated subagent 处理"任务级"隔离（隔离整个子任务工作过程），summarization + offloading 处理"消息级"压缩。三者协同——summarization 处理缓慢增长（对话历史逐步膨胀），offloading 处理突发尖峰（单次工具返回 60K token），isolation 则从根本上避免中间结果进入主上下文。Context quarantine 不是银弹，而是 context engineering 四策略（Write/Select/Compress/Isolate）中的一环。

**洞见三：隔离的"严格度"是可调旋钮，而非二元选择。**
Deep Agents 的 isolated（最严格，子 agent 只见任务描述）vs fork（继承父历史继续工作）体现了这一点；LangGraph subgraph 的 shared keys（部分共享）vs different schemas（完全隔离）提供了中间地带。取舍在于：越严格越防污染，但越难处理跨边界协作；越宽松协作性越强，但 context bloat 风险越高。社区争议（langgraph-hierarchies 对 flat delegation 的批评）正反映深度嵌套场景中找到正确隔离粒度的困难。

---

现在进入 **【写作】阶段**，将调研摘要与分析洞见一并交给 writer 生成最终报告。

#### 🛠️ Tool Call: `task` (subagent: `writer`)

<details>
<summary>点击展开委派任务描述 (description)</summary>


请基于以下调研摘要与主 Agent 分析洞见，撰写一篇清晰、有条理的技术短报告，主题为「LangGraph / Deep Agents 中的 Context Quarantine（上下文隔离）设计思路」。

报告要求：
- 面向有一定 LLM agent 开发经验的技术读者
- 结构清晰，使用标题分节
- 包含概念定义、机制详解、设计取舍分析、框架对比
- 适当使用代码/配置示例要点（伪代码或关键 API 即可）
- 中文撰写，术语保留英文原文
- 篇幅适中（约 1500-2500 字）

=== 调研摘要（researcher 产出）===

一、概念定义与动机
- Context Quarantine = 将上下文隔离到各自独立的线程/agent 实例中，每个由一个或多个 LLM 单独使用
- 核心问题：agent 使用工具时，中间结果迅速填满上下文窗口，导致 context bloat 和 context pollution
- 动机：隔离详细工作 → 主 agent 只收到最终结果，而非产生结果的数十次工具调用
- LangChain 官方将 context engineering 分为四策略：Write / Select / Compress / Isolate（隔离即"拆分上下文以帮助 agent 执行任务"）

二、LangGraph 的具体隔离机制
1. Subgraph 与 State Isolation：子图拥有独立 TypedDict state schema，内部 key 不污染父图命名空间。两种模式：Shared state keys（父子共享 key 如 messages）和 Different schemas（无共享 key，需手动 state 转换，常用于多 agent 系统中为每个 agent 保持私有消息历史）。并发修改同一 shared key 时通过 reducer 机制合并。
2. Command 对象与 Handoff：Command(goto=..., update=..., graph=Command.PARENT) 同时控制控制流+状态更新。Command.PARENT 允许子图内节点导航到父图中其他 agent 节点。Handoff 时只传递 update payload 中的显式数据，子图完整内存状态不会隐式拷贝。
3. 消息裁剪与摘要：trim_messages(strategy="last", max_tokens=N) 保留最近消息；Summarization 用第二个 LLM 压缩旧消息；RemoveMessage 从 checkpoint 删除过期消息；State Channel Management 将原始数据存入独立字段，只向 LLM 传递精简版本。
4. Field-based Context Isolation：state schema 中不同字段隔离不同类型上下文，每个节点只访问与其功能相关的字段。

三、Deep Agents 的隔离设计
1. Subagent 架构：内置 task 工具创建临时子 agent，隔离执行重任务，仅返回最终报告。两种 context mode：isolated（默认，子 agent 只看到任务描述，无父对话历史——quarantine 的最严格形式）；fork（继承父 agent 完整对话历史+state，用于继续父已开始的工作，fork 不能再调用 task）。
2. 四层 Context Management（middleware 实现）：Input context（system prompt/memory/skills/tool prompts）；Compression（offloading+summarization）；Isolation（subagent 隔离重子任务）；Long-term memory（虚拟文件系统持久化）。
3. Offloading 与 Summarization 协同：Summarization 处理缓慢增长（对话历史逐步膨胀）；Offloading 处理突发尖峰（单次 web fetch/SQL dump）→ 写入虚拟文件系统，用 200-token 指针替代 60,000-token 响应。四个协作 middleware 模块：_message_eviction.py、_blob_offload.py、summarization.py、_overflow_clip.py。
4. Middleware 固定顺序（10 层）：TodoListMiddleware → MemoryMiddleware → SkillsMiddleware → FilesystemMiddleware → SubAgentMiddleware → SummarizationMiddleware → AnthropicPromptCachingMiddleware → ...

四、与其他框架对比
- LangGraph/Deep Agents：Subgraph 私有 state + subagent isolated/fork mode + 显式 state 转换；控制粒度最细；内置 trim_messages + summarization + offloading；显式控制、可组合、可持久化，但学习曲线陡。
- OpenAI Swarm：共享 messages 列表，handoff 时全量传递；context_variables dict 共享；控制粒度最粗；无内置裁剪；极简易学但生产能力弱。
- AutoGen：GroupChatManager 管理对话历史，所有 agent 共享同一对话流；中等粒度；无内置裁剪；对话隐喻适合辩论/批判场景。
- CrewAI：角色+任务驱动，memory 对象管理短/长期记忆；中等粒度；内置 memory 系统；角色结构适合生产团队模拟。

五、关键来源
- LangGraph Subgraphs 官方文档、multi_agent.md（Command/handoff）、Deep Agents overview/subagents、context_engineering repo、how_to_fix_your_context repo、DeepWiki Isolate Context Strategy、Deep Agents ARCHITECTURE.md、Vadim's blog、langgraph-hierarchies

六、不确定点与争议
- Fork mode 仍为 beta，cache miss 问题未完全解决
- 并发子图共享 key 的语义取决于 checkpoint 边界时机，行为不够直观
- Deep Agents vs 纯 LangGraph graph 的边界：可预测工作流用纯 graph 更可靠；探索性任务用 Deep Agents context quarantine 优势明显
- langgraph-hierarchies 作者批评 flat delegation 在深度嵌套场景会遇到"production wall"，需要递归子图+声明式 SubagentPolicy
- Swarm 的"无状态"设计是一种"被动隔离"，与 LangGraph 的"主动隔离"哲学不同

=== 主 Agent 分析洞见 ===

洞见一：隔离的本质是"信息边界的显式化"，而非单一机制。LangGraph 的 Context Quarantine 是一套从粗到细的分层体系——field-level state schema 隔离（最细）→ subgraph 私有命名空间（中等）→ Deep Agents 的 isolated/fork subagent（任务级）。核心哲学是让开发者显式控制什么信息在什么边界传递，而非像 Swarm 那样全量共享。代价是陡峭的学习曲线，换来的是生产级精确性与可预测性。

洞见二："隔离"与"压缩"是互补关系，而非替代。Deep Agents 的四层 context management 揭示：isolated subagent 处理"任务级"隔离，summarization + offloading 处理"消息级"压缩。三者协同——summarization 处理缓慢增长，offloading 处理突发尖峰，isolation 则从根本上避免中间结果进入主上下文。Context quarantine 不是银弹，而是 context engineering 四策略中的一环。

洞见三：隔离的"严格度"是可调旋钮，而非二元选择。Deep Agents 的 isolated vs fork 体现了这一点；LangGraph subgraph 的 shared keys vs different schemas 提供了中间地带。取舍在于：越严格越防污染，但越难处理跨边界协作；越宽松协作性越强，但 context bloat 风险越高。社区争议正反映深度嵌套场景中找到正确隔离粒度的困难。

=== 写作要求 ===
请将上述内容组织为一篇连贯的技术报告，包含：
1. 引言（问题背景与概念定义）
2. LangGraph 的分层隔离机制（subgraph/state/command/消息管理）
3. Deep Agents 的隔离设计（subagent isolated/fork、四层 context management、offloading+summarization 协同）
4. 设计取舍分析（融入三条洞见）
5. 框架对比（表格形式）
6. 结语与展望（争议与不确定点）

请直接输出报告全文，不要加额外说明。


</details>

---

#### 📦 Tool Output: `task` (`success`)

<details>
<summary>点击展开子 Agent 返回结果</summary>


# Context Quarantine 设计思路

## 核心结论

Context Quarantine 本质是"信息边界的显式化"：将上下文隔离到独立 agent 实例，使主 agent 只收最终结果而非中间工具调用，对抗 context bloat / pollution。它是 context engineering 四策略（Write / Select / Compress / Isolate）之一，与"压缩"互补而非替代——隔离从根本上避免中间结果进入主上下文，压缩则处理已进入部分。

## 关键机制

**LangGraph 分层隔离**：subgraph 拥有独立 state schema（shared keys / different schemas 两模式）+ field-level 字段隔离，节点只访问相关字段；Command 在 handoff 时仅传显式 `update` payload，不隐式拷贝子图状态；辅以 `trim_messages` / summarization / `RemoveMessage` 管理消息级上下文。

**Deep Agents 任务级隔离**：subagent `isolated` mode（默认，仅见任务描述，最严格 quarantine）vs `fork` mode（继承父历史续接工作）。四层 context management 协同：isolated subagent 处理任务级隔离，summarization 处理缓慢增长，offloading 处理突发尖峰（60k token 响应 → 200 token 指针）。

**严格度可调**：isolated / fork、shared / different schemas 提供中间地带；越严格越防污染，但跨边界协作越难。

**框架对比**：LangGraph / Deep Agents 粒度最细、可持久化但学习曲线陡；Swarm 全量共享、极简但生产能力弱（"被动隔离"）；AutoGen 共享对话流适合辩论；CrewAI 角色驱动、内置 memory。

## 落地建议

1. 可预测工作流用纯 graph 更可靠；探索性重任务用 Deep Agents quarantine 优势明显。
2. 组合使用：缓慢增长 → summarization，突发尖峰 → offloading，任务级 → isolation，勿视隔离为银弹。
3. 深度嵌套警惕 flat delegation 的"production wall"，考虑递归子图 + 声明式 SubagentPolicy。
4. 关注争议：fork mode 仍 beta、并发共享 key 语义依赖 checkpoint 时机不够直观。


</details>

---

### 🤖 AI `(zai-org/GLM-5.2 | In: 8178, Out: 1700, Total: 9878)`

writer 已完成最终报告。下面我汇总展示本次三阶段任务的完整产出。

---

# 📋 完整产出汇总：LangGraph / Deep Agents 中的 Context Quarantine 调研

## 阶段一【收集】— Researcher 调研摘要

Researcher 围绕主题从官方文档、博客、GitHub 仓库、社区论坛等多源调研，提炼出以下要点：

### 概念定义与动机
- **Context Quarantine** = 将上下文隔离到各自独立的线程/agent 实例中，每个由一个或多个 LLM 单独使用
- **核心问题**：agent 使用工具时，中间结果迅速填满上下文窗口，导致 context bloat（膨胀）和 context pollution（污染）
- **动机**：隔离详细工作 → 主 agent 只收到最终结果，而非产生结果的数十次工具调用
- LangChain 官方将 context engineering 分为四策略：**Write / Select / Compress / Isolate**

### LangGraph 的具体隔离机制
| 机制 | 要点 |
|------|------|
| Subgraph 与 State Isolation | 子图独立 `TypedDict` schema；Shared keys（父子共享）vs Different schemas（完全隔离，需手动 state 转换）；reducer 合并并发修改 |
| Command 对象与 Handoff | `Command(goto, update, graph=Command.PARENT)` 控制流+状态；handoff 仅传显式 `update` payload，不隐式拷贝子图状态 |
| 消息裁剪与摘要 | `trim_messages`、Summarization、`RemoveMessage`、State Channel Management |
| Field-based Isolation | state schema 不同字段隔离不同类型上下文，节点只访问相关字段 |

### Deep Agents 的隔离设计
- **Subagent 架构**：`task` 工具创建临时子 agent；`isolated`（默认，最严格）vs `fork`（继承父历史续接工作）
- **四层 Context Management**：Input context → Compression（offloading + summarization）→ Isolation → Long-term memory
- **Offloading 与 Summarization 协同**：summarization 处理缓慢增长，offloading 处理突发尖峰（60K token → 200 token 指针）
- **10 层 Middleware 固定顺序**：TodoList → Memory → Skills → Filesystem → SubAgent → Summarization → PromptCaching → ...

### 框架对比
| 维度 | LangGraph / Deep Agents | OpenAI Swarm | AutoGen | CrewAI |
|------|------------------------|-------------|---------|--------|
| 隔离模型 | Subgraph 私有 state + isolated/fork + 显式转换 | 全量消息传递 + context_variables 共享 | GroupChatManager 共享对话流 | 角色+任务驱动 memory |
| 控制粒度 | **最细** | 最粗 | 中等 | 中等 |
| 裁剪/摘要 | 内置 trim + summarization + offloading | 无内置 | 无内置 | 内置 memory |
| 取舍 | 显式可控、可持久化，学习曲线陡 | 极简易学，生产能力弱 | 适合辩论/批判 | 适合团队模拟 |

### 争议与不确定点
- Fork mode 仍为 beta，cache miss 问题未完全解决
- 并发子图共享 key 语义依赖 checkpoint 时机，不够直观
- Deep Agents vs 纯 graph 边界：可预测工作流用纯 graph 更可靠
- langgraph-hierarchies 作者批评 flat delegation 在深度嵌套场景遇 "production wall"

---

## 阶段二【分析】— 主 Agent 核心洞见

基于调研，我提炼出 **3 条核心洞见与取舍点**：

> **洞见一：隔离的本质是"信息边界的显式化"，而非单一机制。**
> LangGraph 的 Context Quarantine 是一套从粗到细的分层体系——field-level state schema 隔离（最细）→ subgraph 私有命名空间（中等）→ Deep Agents 的 isolated/fork subagent（任务级）。核心哲学是让开发者**显式控制什么信息在什么边界传递**。代价是陡峭的学习曲线，换来的是生产级精确性与可预测性。

> **洞见二："隔离"与"压缩"是互补关系，而非替代。**
> Deep Agents 的四层 context management 揭示：isolated subagent 处理"任务级"隔离，summarization + offloading 处理"消息级"压缩。三者协同——summarization 处理缓慢增长，offloading 处理突发尖峰，isolation 则从根本上避免中间结果进入主上下文。Context quarantine 不是银弹，而是 context engineering 四策略中的一环。

> **洞见三：隔离的"严格度"是可调旋钮，而非二元选择。**
> Deep Agents 的 isolated vs fork、LangGraph subgraph 的 shared keys vs different schemas 都提供了中间地带。取舍在于：越严格越防污染，但越难处理跨边界协作；越宽松协作性越强，但 context bloat 风险越高。社区争议正反映深度嵌套场景中找到正确隔离粒度的困难。

---

## 阶段三【写作】— Writer 最终报告

### Context Quarantine 设计思路

#### 核心结论

Context Quarantine 本质是"信息边界的显式化"：将上下文隔离到独立 agent 实例，使主 agent 只收最终结果而非中间工具调用，对抗 context bloat / pollution。它是 context engineering 四策略（Write / Select / Compress / Isolate）之一，与"压缩"互补而非替代——隔离从根本上避免中间结果进入主上下文，压缩则处理已进入部分。

#### 关键机制

**LangGraph 分层隔离**：subgraph 拥有独立 state schema（shared keys / different schemas 两模式）+ field-level 字段隔离，节点只访问相关字段；Command 在 handoff 时仅传显式 `update` payload，不隐式拷贝子图状态；辅以 `trim_messages` / summarization / `RemoveMessage` 管理消息级上下文。

**Deep Agents 任务级隔离**：subagent `isolated` mode（默认，仅见任务描述，最严格 quarantine）vs `fork` mode（继承父历史续接工作）。四层 context management 协同：isolated subagent 处理任务级隔离，summarization 处理缓慢增长，offloading 处理突发尖峰（60k token 响应 → 200 token 指针）。

**严格度可调**：isolated / fork、shared / different schemas 提供中间地带；越严格越防污染，但跨边界协作越难。

**框架对比**：LangGraph / Deep Agents 粒度最细、可持久化但学习曲线陡；Swarm 全量共享、极简但生产能力弱（"被动隔离"）；AutoGen 共享对话流适合辩论；CrewAI 角色驱动、内置 memory。

#### 落地建议

1. **可预测工作流用纯 graph 更可靠**；探索性重任务用 Deep Agents quarantine 优势明显。
2. **组合使用**：缓慢增长 → summarization，突发尖峰 → offloading，任务级 → isolation，勿视隔离为银弹。
3. **深度嵌套警惕** flat delegation 的"production wall"，考虑递归子图 + 声明式 SubagentPolicy。
4. **关注争议**：fork mode 仍 beta、并发共享 key 语义依赖 checkpoint 时机不够直观。

---

以上即为「收集摘要 → 主 Agent 分析 → 最终报告」的完整三阶段产出。如需对某一机制（如 subgraph state 隔离的代码示例、Deep Agents middleware 源码细节）做进一步深挖，我可以继续委派调研。

---
