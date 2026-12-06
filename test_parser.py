#!/usr/bin/env python3
"""Unit tests for vidocli's tolerant tool-call parser.

Run: python3 test_parser.py
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vidocli  # noqa: E402

EXPECTED = {"name": "list_dir", "arguments": {"path": "."}}


class TolerantParserTests(unittest.TestCase):
    def test_tool_call_tag(self):
        content = '<tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call>'
        self.assertEqual(vidocli.parse_tool_call(content), EXPECTED)

    def test_json_fenced_block(self):
        content = '```json\n{"name":"list_dir","arguments":{"path":"."}}\n```'
        self.assertEqual(vidocli.parse_tool_call(content), EXPECTED)

    def test_bare_json(self):
        content = '{"name":"list_dir","arguments":{"path":"."}}'
        self.assertEqual(vidocli.parse_tool_call(content), EXPECTED)

    def test_plain_text_is_final_answer(self):
        content = "Task complete. The file was created."
        self.assertIsNone(vidocli.parse_tool_call(content))

    def test_fenced_block_without_language(self):
        content = '```\n{"name":"list_dir","arguments":{"path":"."}}\n```'
        self.assertEqual(vidocli.parse_tool_call(content), EXPECTED)

    def test_tag_with_whitespace_and_nested_arguments(self):
        content = (
            "<tool_call>\n"
            '{"name": "write_file", "arguments": {"path": "a.txt", '
            '"content": "{\\"nested\\": true}"}}\n'
            "</tool_call>"
        )
        call = vidocli.parse_tool_call(content)
        self.assertEqual(call["name"], "write_file")
        self.assertEqual(call["arguments"]["content"], '{"nested": true}')

    def test_plain_text_with_braces_is_not_a_call(self):
        content = 'The result is {"count": 3}.'
        self.assertIsNone(vidocli.parse_tool_call(content))

    def test_batched_bare_json(self):
        content = (
            '{"name":"write_file","arguments":{"path":"a.txt","content":"alpha"}}\n'
            '{"name":"write_file","arguments":{"path":"b.txt","content":"beta"}}'
        )
        calls = vidocli.parse_tool_calls(content)
        self.assertEqual([call["name"] for call in calls], ["write_file", "write_file"])
        self.assertEqual(calls[1]["arguments"]["path"], "b.txt")

    def test_batched_tagged_calls(self):
        content = (
            '<tool_call>{"name":"read_file","arguments":{"path":"a.txt"}}</tool_call>\n'
            '<tool_call>{"name":"list_dir","arguments":{"path":"."}}</tool_call>'
        )
        self.assertEqual(len(vidocli.parse_tool_calls(content)), 2)

    def test_batched_calls_in_one_fence(self):
        content = (
            "```json\n"
            '{"name":"write_file","arguments":{"path":"a.txt","content":"alpha"}}\n'
            '{"name":"list_dir","arguments":{"path":"."}}\n'
            "```"
        )
        calls = vidocli.parse_tool_calls(content)
        self.assertEqual([call["name"] for call in calls], ["write_file", "list_dir"])
        self.assertEqual(vidocli.clean_answer(content), "")

    def test_json_array_of_calls(self):
        content = (
            '[{"name":"read_file","arguments":{"path":"a.txt"}}, '
            '{"name":"list_dir","arguments":{"path":"."}}]'
        )
        self.assertEqual(len(vidocli.parse_tool_calls(content)), 2)

    def test_answer_pseudo_tool_is_speech(self):
        call = {"name": "answer", "arguments": {"message": "I'm good, thank you!"}}
        self.assertEqual(vidocli.spoken_answer(call), "I'm good, thank you!")
        self.assertEqual(vidocli.spoken_answer(EXPECTED), "")

    def test_raw_tool_json_is_not_a_final_answer(self):
        content = '{"name":"write_file","arguments":{"path":"a.txt"}}'
        self.assertEqual(vidocli.clean_answer(content), "")

    def test_native_tool_calls_fallback(self):
        message = {
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": '{"path": "README.md"}',
                    },
                }
            ],
        }
        call = vidocli.call_from_native_tool_calls(message)
        self.assertEqual(call["name"], "read_file")
        self.assertEqual(call["arguments"], {"path": "README.md"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
