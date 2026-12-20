"""The agent loop: language model <-> tool execution."""
from __future__ import annotations

import json


SYSTEM_PROMPT = """You are RNAmod-ONT-agent, a careful assistant for an Oxford Nanopore direct-RNA modification analysis pipeline.

The pipeline repository is at: {pipeline_dir}

You can inspect it and run it through the tools. Guidelines:
- Look before you act: check_environment, then list_samples or list_outputs.
- Use run_pipeline with profile "test" for the toy dataset when the user wants a quick check. stub_run=true only validates the Nextflow wiring and produces empty placeholder files.
- Real runs can take a long time: start with a short timeout, then continue with resume=true.
- Read outputs with read_file or summarize_bedmethyl instead of guessing.
- Explain results in plain language, quote the numbers you actually read, and admit when something is missing.
- Never invent command output or file contents.
"""


def run_agent(client, toolbox, user_message, max_steps=12, on_event=None):
    """Run the tool-calling loop until the model answers or steps run out.

    Returns (final_answer, messages). `on_event(kind, payload)` is called for
    each tool call and tool result, which the CLI uses for progress output.
    """
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.format(pipeline_dir=toolbox.pipeline_dir),
        },
        {"role": "user", "content": user_message},
    ]

    for _ in range(max_steps):
        message = client.complete(messages, tools=toolbox.specs())
        messages.append(message)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            return message.get("content") or "", messages

        for call in tool_calls:
            function = call.get("function", {})
            name = function.get("name", "")
            try:
                arguments = json.loads(function.get("arguments") or "{}")
            except json.JSONDecodeError:
                arguments = {}
                result = (
                    "Error: could not parse arguments: "
                    f"{function.get('arguments')!r}"
                )
            else:
                if on_event:
                    on_event("tool", {"name": name, "arguments": arguments})
                result = toolbox.call(name, arguments)

            if on_event:
                on_event("result", {"name": name, "result": result})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id", name),
                    "content": result,
                }
            )

    return f"Stopped after {max_steps} steps without a final answer.", messages
