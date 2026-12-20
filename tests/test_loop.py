"""Tests for the agent loop, using scripted fake models (no API needed)."""
import unittest

from rnamod_agent.loop import run_agent


class ScriptedClient:
    """Returns pre-written assistant messages, one per call."""

    def __init__(self, messages):
        self.messages = list(messages)
        self.calls = []

    def complete(self, messages, tools=None):
        self.calls.append(list(messages))
        return self.messages.pop(0)


class FakeToolbox:
    pipeline_dir = "/tmp/pipeline"

    def specs(self):
        return []

    def call(self, name, arguments):
        return f"tool {name} says {arguments['value']}"


class LoopTest(unittest.TestCase):
    def test_executes_tool_then_answers(self):
        client = ScriptedClient(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "echo",
                                "arguments": '{"value": 42}',
                            },
                        }
                    ],
                },
                {"role": "assistant", "content": "The answer is 42."},
            ]
        )
        events = []
        answer, messages = run_agent(
            client,
            FakeToolbox(),
            "what is the answer?",
            on_event=lambda kind, payload: events.append((kind, payload)),
        )

        self.assertEqual(answer, "The answer is 42.")
        tool_messages = [message for message in messages if message["role"] == "tool"]
        self.assertEqual(tool_messages[0]["content"], "tool echo says 42")
        self.assertEqual(tool_messages[0]["tool_call_id"], "call_1")
        self.assertIn(
            ("tool", {"name": "echo", "arguments": {"value": 42}}), events
        )
        # The tool result must be visible to the model on the next call.
        second_call = client.calls[1]
        self.assertTrue(
            any(message["role"] == "tool" for message in second_call)
        )

    def test_malformed_arguments_are_reported_to_the_model(self):
        client = ScriptedClient(
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "echo", "arguments": "not json"},
                        }
                    ],
                },
                {"role": "assistant", "content": "done"},
            ]
        )
        answer, messages = run_agent(client, FakeToolbox(), "go")
        self.assertEqual(answer, "done")
        tool_message = [m for m in messages if m["role"] == "tool"][0]
        self.assertIn("could not parse arguments", tool_message["content"])

    def test_stops_after_max_steps(self):
        class EndlessClient:
            def complete(self, messages, tools=None):
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "echo", "arguments": '{"value": 1}'},
                        }
                    ],
                }

        answer, _ = run_agent(EndlessClient(), FakeToolbox(), "go", max_steps=2)
        self.assertIn("Stopped after 2 steps", answer)


if __name__ == "__main__":
    unittest.main()
