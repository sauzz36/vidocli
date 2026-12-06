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
