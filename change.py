import json

with open("trace.json", "r", encoding="utf-8") as f:
    data = json.load(f)

messages = data.get("outputs", {}).get("messages", [])
meta = data.get("metadata", {})
project = data.get("langsmith", {}).get("tracing_project", {}).get("name", "")

md_lines = [
    f"# LangSmith Trace 笔记：{project}",
    f"- **框架版本**: `deepagents {meta.get('lc_versions', {}).get('deepagents', 'unknown')}` | **深度**: `{meta.get('ls_run_depth', 0)}`\n",
    "---\n",
]

for msg in messages:
    m_type = msg.get("type")
    content = msg.get("content", "").strip()
    usage = msg.get("usage_metadata") or {}
    model_name = msg.get("response_metadata", {}).get("model_name", "")

    if m_type == "human":
        md_lines.append("### 👤 User\n")
        md_lines.append(f"> {content}\n")

    elif m_type == "ai":
        token_info = ""
        if usage:
            token_info = f" `({model_name} | In: {usage.get('input_tokens')}, Out: {usage.get('output_tokens')}, Total: {usage.get('total_tokens')})`"
        md_lines.append(f"### 🤖 AI{token_info}\n")
        if content:
            md_lines.append(f"{content}\n")

        # 渲染工具调用 (Tool Calls)
        for tc in msg.get("tool_calls", []):
            args = tc.get("args", {})
            subagent = args.get("subagent_type", "")
            desc = args.get("description", "")
            md_lines.append(f"#### 🛠️ Tool Call: `{tc.get('name')}` (subagent: `{subagent}`)\n")
            md_lines.append("<details>\n<summary>点击展开委派任务描述 (description)</summary>\n\n")
            md_lines.append(f"{desc}\n")
            md_lines.append("\n</details>\n")

    elif m_type == "tool":
        t_name = msg.get("name", "tool")
        status = msg.get("status", "")
        md_lines.append(f"#### 📦 Tool Output: `{t_name}` (`{status}`)\n")
        md_lines.append("<details>\n<summary>点击展开子 Agent 返回结果</summary>\n\n")
        md_lines.append(f"{content}\n")
        md_lines.append("\n</details>\n")

    md_lines.append("---\n")

with open("trace_note.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines))

print("转换完成，已生成 trace_note.md")