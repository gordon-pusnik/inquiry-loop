from contextlib import chdir, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import Mock, mock_open, patch

from inquiry_loop import agent


class ToolTests(unittest.TestCase):
    def test_missing_directory_is_not_created_as_placeholder_file(self):
        from inquiry_loop.web.workspace import workspace_tools

        def call(i, name, **args):
            return ([{"id": str(i), "function": {"name": name, "arguments": json.dumps(args)}}], "")

        for web in (False, True):
            with self.subTest(web=web), tempfile.TemporaryDirectory() as tmp, chdir(tmp):
                tools = workspace_tools(Path(tmp)) if web else None
                model = Mock()
                model.respond.side_effect = [
                    call(1, "list_dir", path="sample/testing"),
                    call(2, "list_dir", path="."),
                    call(3, "write_file", path="./sample/testing", content="# Testing directory"),
                    call(4, "run_shell", command="mkdir -p sample/testing"),
                    call(5, "write_file", path="sample/testing/test_manager.py", content="pass"),
                    ([], "Done")]
                context = agent.RunContext()
                agent.run_agent("Add tests", model, tools=tools, context=context, verbose=False)
                self.assertEqual(Path("sample/testing/test_manager.py").read_text(), "pass")
                self.assertFalse(Path("-p").exists())
                self.assertIn("mkdir -p sample/testing", str(context.messages))
                self.assertIn("was requested as a directory", str(context.messages))

    def test_parent_file_error_cannot_be_reported_as_success(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            Path("testing").write_text("preserve")
            model = Mock()
            args = json.dumps({"path": "testing/test_manager.py", "content": "pass"})
            model.respond.side_effect = [
                *[([{"id": str(i), "function": {"name": "write_file", "arguments": args}}], "")
                  for i in range(3)], ([], "Tests created.")]
            context = agent.RunContext()
            answer = agent.run_agent("Add tests", model, context=context, verbose=False)
            self.assertEqual(context.status, agent.RunStatus.TOOL_ERROR_LIMIT)
            self.assertIn("A parent path is a file", answer)
            self.assertEqual(model.respond.call_count, 3)
            self.assertEqual(Path("testing").read_text(), "preserve")

    def test_shell_syntax_is_literal(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = Path(directory) / "marker"
            result = agent.run_shell(f"echo allowed; touch {marker}")
            self.assertFalse(marker.exists())
            self.assertIn("; touch", result["stdout"])
            result = agent.run_shell(f"echo $(touch {marker}) > {marker}")
            self.assertFalse(marker.exists())
            self.assertIn("$(touch", result["stdout"])

    def test_command_validation_and_quoted_arguments(self):
        for command in ("", "   ", "python --version", "echo '"):
            with self.subTest(command=command):
                self.assertIn("error", agent.run_shell(command))
        self.assertEqual(agent.run_shell('echo "hello world"')["stdout"], "hello world\n")

    @unittest.skipUnless(shutil.which("git"), "requires Git")
    def test_agent_can_run_git_through_shell_tool(self):
        model = Mock()
        model.respond.side_effect = [
            ([{"id": "git", "function": {"name": "run_shell", "arguments": '{"command":"git --version"}'}}], ""),
            ([], "Git is available."),
        ]
        answer = agent.run_agent("Check the Git version", model, verbose=False)
        self.assertEqual(answer, "Git is available.")
        observation = json.loads(model.respond.call_args.args[0][-1]["content"])
        self.assertEqual(observation["exit_code"], 0)
        self.assertTrue(observation["stdout"].startswith("git version "))
        self.assertFalse(observation["timed_out"])

    def test_read_preview_is_bounded(self):
        opened = mock_open(read_data="x" * 4001)
        with patch("builtins.open", opened):
            result = agent.read_file("large.txt")
        opened().read.assert_called_once_with(4001)
        self.assertEqual(result["content"], "x" * 4000)
        self.assertTrue(result["truncated"])

    def test_read_exact_limit_is_not_truncated(self):
        with patch("builtins.open", mock_open(read_data="x" * 4000)):
            self.assertFalse(agent.read_file("exact.txt")["truncated"])

    def test_verbose_write_shows_only_path_and_preserves_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "output.txt"
            content = "First line\nSecond line\n"
            arguments = json.dumps({"path": str(path), "content": content})
            model = Mock()
            model.respond.side_effect = [
                ([{"id": "write", "function": {"name": "write_file", "arguments": arguments}}], ""),
                ([], "Done."),
            ]
            output = io.StringIO()

            with redirect_stdout(output):
                answer = agent.run_agent("Write a file", model)

            self.assertEqual(answer, "Done.")
            expected_args = {"path": str(path)}
            self.assertEqual(output.getvalue(), f"[step 1] write_file({expected_args})\n")
            self.assertEqual(path.read_text(encoding="utf-8"), content)
            transcript = model.respond.call_args.args[0]
            self.assertEqual(transcript[-2]["tool_calls"][0]["function"]["arguments"], arguments)

    def test_utf8_byte_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unicode.txt"
            result = agent.write_file(str(path), "é🙂\n")
            self.assertEqual(result["bytes_written"], len(path.read_bytes()))
            self.assertEqual(path.read_text(), "é🙂\n")

    def test_write_file_replaces_unique_excerpt_and_preserves_line_endings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft.txt"
            original = b"Heading\r\nOld\r\nText\r\nFooter\r\n"
            path.write_bytes(original)
            result = agent.write_file(str(path), "New\nLines", old_text="Old\nText")
            self.assertEqual(path.read_bytes(), b"Heading\r\nNew\r\nLines\r\nFooter\r\n")
            self.assertEqual(result["bytes_written"], len(path.read_bytes()))

    def test_failed_edits_preserve_final_explanation_and_error_status(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "core.py"
            path.write_text("3 → 3.0")
            def operation(index, name, **args):
                return ([{"id": str(index), "function": {"name": name,
                         "arguments": json.dumps(dict(path=str(path), **args))}}], "")
            model = Mock()
            model.respond.side_effect = [
                operation(0, "read_file"),
                *(operation(i, "write_file", old_text="3", content="3") for i in range(1, 4)),
                ([], "Edit failed.")]
            context = agent.RunContext()
            writer = Mock(wraps=agent.write_file)
            result = agent.run_agent("Fix it", model, context=context, verbose=False,
                                     tools={**agent.TOOLS, "write_file": writer})
            writer.assert_called_once()
            retry = model.respond.call_args_list[2].args[0]
            self.assertIn("Rejected unchanged", retry[0]["content"])
            self.assertFalse(any(m.get("tool_call_id") == "1" for m in retry))
            self.assertTrue(any(m.get("tool_call_id") == "1" for m in context.messages))
            self.assertEqual(context.status, agent.RunStatus.TOOL_ERROR_LIMIT)
            self.assertEqual(result, "Edit failed.")
            self.assertIn("3 → 3.0", next(m["content"] for m in context.messages if m["role"] == "tool"))
            self.assertEqual(path.read_text(), "3 → 3.0")

    def test_full_write_checks_disk_without_touching_identical_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_math.py"
            for value in ("", "é\n"):
                agent.write_file(path, value)
                before = path.stat().st_mtime_ns
                with self.assertRaises(agent.UnchangedFileError):
                    agent.write_file(path, value)
                self.assertEqual(path.stat().st_mtime_ns, before)
                path.write_text("external change")
                agent.write_file(path, value)
                self.assertEqual(path.read_text(), value)

    def test_full_write_loop_stops_after_tests_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test_math.py"
            def action(index, name, **args):
                return ([{"id":str(index), "function":{"name":name, "arguments":json.dumps(args)}}], "")
            def save(i):
                return action(i, "write_file", path=str(path), content="test case")
            model = Mock()
            model.respond.side_effect = [save(1), action(2, "run_workspace", program="python3", args=["test_math.py"]),
                                         save(3), save(4), save(5), ([], "Tests passed.")]
            context = agent.RunContext()
            runner = Mock(return_value={"exit_code":0, "stderr":"Ran 2 tests. OK"})
            result = agent.run_agent("Test", model, max_steps=50, context=context, verbose=False,
                                     tools={**agent.TOOLS, "run_workspace":runner})
            self.assertEqual(result, "Tests passed.")
            self.assertEqual(context.status, agent.RunStatus.TOOL_ERROR_LIMIT)
            self.assertEqual(model.respond.call_count, 6)
            self.assertIn("last workspace command exited successfully", model.respond.call_args_list[3].args[0][0]["content"])
            self.assertEqual(path.read_text(), "test case")
            runner.assert_called_once()

    def test_repeated_command_guard_resets_after_edit(self):
        model = Mock()
        command = ([{"id":"test", "function":{"name":"run_workspace",
                    "arguments":json.dumps({"program":"python3","args":["demo.py"]})}}], "")
        edit = ([{"id":"edit", "function":{"name":"write_file",
                 "arguments":json.dumps({"path":"demo.py","content":"changed"})}}], "")
        model.respond.side_effect = [command, command, command, edit, command, ([], "Done")]
        runner = Mock(return_value={"exit_code":0, "stdout":"ok"})
        tools = {"run_workspace":runner, "write_file":Mock(return_value={"path":"demo.py","bytes_written":7})}
        context = agent.RunContext()
        agent.run_agent("Test", model, tools=tools, context=context, verbose=False)
        self.assertEqual(runner.call_count, 3)
        self.assertIn("Blocked repeated operation", str(context.messages))

    def test_targeted_edit_rejects_unchanged_or_escaped_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "core.py"
            source = 'print(f"3 is 3.0 → {3 is 3.0}")  # False — identity\n'
            path.write_text(source)
            escaped = json.dumps(source)[1:-1]
            for old in (source, escaped):
                with self.assertRaisesRegex(ValueError, "identical"):
                    agent.write_file(path, old, old_text=old)
            with self.assertRaisesRegex(ValueError, "not found"):
                agent.write_file(path, "other", old_text=escaped)
            self.assertEqual(path.read_text(), source)
            agent.write_file(path, "{a is b}", old_text="{3 is 3.0}")
            self.assertEqual(path.read_text(), source.replace("{3 is 3.0}", "{a is b}"))

    def test_write_file_rejects_missing_or_repeated_excerpt_without_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft.txt"
            original = b"before before\n"
            path.write_bytes(original)
            for excerpt in ("", "missing", "before"):
                with self.subTest(excerpt=excerpt), self.assertRaises(ValueError):
                    agent.write_file(str(path), "after", old_text=excerpt)
                self.assertEqual(path.read_bytes(), original)

    @unittest.skipUnless(os.name == "posix", "uses /dev/zero")
    def test_infinite_output_is_stopped(self):
        result = agent.run_shell("cat /dev/zero")
        self.assertLessEqual(len(result["stdout"]), 4000)
        self.assertTrue(result["output_limit_exceeded"])

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires named pipes")
    def test_blocked_command_times_out(self):
        with tempfile.TemporaryDirectory() as directory:
            fifo = Path(directory) / "fifo"
            os.mkfifo(fifo)
            with patch.object(agent, "SHELL_TIMEOUT", 0.1):
                result = agent.run_shell(f"cat {fifo}")
            self.assertTrue(result["timed_out"])

    def test_stub_flow(self):
        result = agent.run_agent("List files", agent.StubModel(), verbose=False)
        self.assertTrue(result.startswith("Done."))

    def test_read_file_image_valid_png(self):
        """Test reading a valid PNG image."""
        with tempfile.TemporaryDirectory() as directory:
            # Create a minimal valid PNG (1x1 red pixel)
            png_data = (
                b'\x89PNG\r\n\x1a\n'  # PNG signature
                b'\x00\x00\x00\rIHDR'  # IHDR chunk
                b'\x00\x00\x00\x01'  # width: 1
                b'\x00\x00\x00\x01'  # height: 1
                b'\x08\x02'  # bit depth: 8, color type: 2 (RGB)
                b'\x00\x00\x00'  # compression, filter, interlace
                b'\x90wS\xde'  # CRC
                b'\x00\x00\x00\x0cIDATx'  # IDAT chunk
                b'\x98cca\xf0?\x80\x00\x00\x06\n\x00\x09'  # compressed data
                b'\xed\xa2\xf9?'  # CRC
                b'\x00\x00\x00\x00IEND'  # IEND chunk
                b'\xaeB`\x82'  # CRC
            )
            
            path = Path(directory) / "test.png"
            path.write_bytes(png_data)
            
            result = agent.read_file_image(str(path))
            
            self.assertEqual(result["format"], "png")
            self.assertEqual(result["mime_type"], "image/png")
            self.assertIn("data_base64", result)
            self.assertGreater(result["size_bytes"], 0)
            
            # Verify base64 is valid
            import base64
            decoded = base64.b64decode(result["data_base64"])
            self.assertEqual(decoded, png_data)

    def test_read_file_image_with_resizing(self):
        """Test image resizing when PIL is available."""
        try:
            from PIL import Image
            
            with tempfile.TemporaryDirectory() as directory:
                # Create a large test image (2000x1000)
                img = Image.new('RGB', (2000, 1000), color='red')
                path = Path(directory) / "large.jpg"
                img.save(path, format='JPEG')
                
                result = agent.read_file_image(str(path), max_dimension=500)
                
                self.assertEqual(result["format"], "jpeg")
                # After resizing, max dimension should be <= 500
                self.assertLessEqual(max(result["width"], result["height"]), 500)
                
        except ImportError:
            # PIL not available, skip this test
            pass

    def test_read_file_image_unsupported_format(self):
        """Test that unsupported formats are rejected."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.txt"
            path.write_text("not an image")
            
            with self.assertRaises(ValueError) as ctx:
                agent.read_file_image(str(path))
            
            self.assertIn("Unsupported image format", str(ctx.exception))

    def test_read_file_image_file_not_found(self):
        """Test error handling for missing files."""
        with self.assertRaises(ValueError) as ctx:
            agent.read_file_image("/nonexistent/path/image.png")
        
        self.assertIn("not found", str(ctx.exception))

    def test_read_file_image_too_large(self):
        """Test that oversized images are rejected."""
        with tempfile.TemporaryDirectory() as directory:
            # Create a file larger than 10 MB
            path = Path(directory) / "large.png"
            path.write_bytes(b'\x89PNG\r\n\x1a\n' + b'\x00' * (11 * 1024 * 1024))
            
            with self.assertRaises(ValueError) as ctx:
                agent.read_file_image(str(path))
            
            self.assertIn("exceeds 10 MB", str(ctx.exception))

    def test_read_file_image_invalid_max_dimension(self):
        """Test validation of max_dimension parameter."""
        with tempfile.TemporaryDirectory() as directory:
            png_data = b'\x89PNG\r\n\x1a\n' + b'\x00' * 100
            path = Path(directory) / "test.png"
            path.write_bytes(png_data)
            
            for invalid in (0, 63, 4097, -1):
                with self.subTest(max_dimension=invalid), self.assertRaises(ValueError):
                    agent.read_file_image(str(path), max_dimension=invalid)

    def test_read_file_image_with_resizing(self):
        """Test image resizing when PIL is available."""
        try:
            from PIL import Image
            
            with tempfile.TemporaryDirectory() as directory:
                # Create a large test image (2000x1000)
                img = Image.new('RGB', (2000, 1000), color='red')
                path = Path(directory) / "large.jpg"
                img.save(path, format='JPEG')
                
                result = agent.read_file_image(str(path), max_dimension=500)
                
                self.assertEqual(result["format"], "jpeg")
                # After resizing, max dimension should be <= 500
                self.assertLessEqual(max(result["width"], result["height"]), 500)
                
        except ImportError:
            # PIL not available, skip this test
            pass

    def test_multimodal_message_formatting_with_vision_model(self):
        """Test that image results are formatted as multimodal content for vision models."""
        with tempfile.TemporaryDirectory() as directory:
            # Create a simple test image
            png_data = (
                b'\x89PNG\r\n\x1a\n'
                b'\x00\x00\x00\rIHDR'
                b'\x00\x00\x00\x01'
                b'\x00\x00\x00\x01'
                b'\x08\x02'
                b'\x00\x00\x00'
                b'\x90wS\xde'
                b'\x00\x00\x00\x0cIDATx'
                b'\x98cca\xf0?\x80\x00\x00\x06\n\x00\x09'
                b'\xed\xa2\xf9?'
                b'\x00\x00\x00\x00IEND'
                b'\xaeB`\x82'
            )
            path = Path(directory) / "test.png"
            path.write_bytes(png_data)
            
            # Create a vision-capable model class
            class VisionModel:
                supports_vision = True
                def __init__(self):
                    self.call_count = 0
                    self.call_messages = []
                
                def respond(self, messages, **kwargs):
                    self.call_messages.append(messages)
                    self.call_count += 1
                    
                    if self.call_count == 1:
                        # First call: request image tool
                        return ([{"id": "img1", "function": {
                            "name": "read_file_image", 
                            "arguments": json.dumps({"path": str(path)})
                        }}], "")
                    else:
                        # Second call: provide final answer
                        return ([], "Done analyzing the image")
            
            model = VisionModel()
            
            result = agent.run_agent("Analyze this image", model, verbose=False)
            
            # Check that we have at least 2 calls
            self.assertGreaterEqual(len(model.call_messages), 2)
            second_call_messages = model.call_messages[1]
            
            # Find the tool message
            tool_message = None
            for msg in second_call_messages:
                if msg.get("role") == "tool":
                    tool_message = msg
                    break
            
            self.assertIsNotNone(tool_message)
            # Content should be a list (multimodal), not a string
            self.assertIsInstance(tool_message["content"], list)
            
            # Should have text and image_url parts
            content_types = [part["type"] for part in tool_message["content"]]
            self.assertIn("text", content_types)
            self.assertIn("image_url", content_types)

    def test_multimodal_message_formatting_without_vision_model(self):
        """Test that image results fall back to metadata-only for non-vision models."""
        with tempfile.TemporaryDirectory() as directory:
            # Create a simple test image
            png_data = (
                b'\x89PNG\r\n\x1a\n'
                b'\x00\x00\x00\rIHDR'
                b'\x00\x00\x00\x01'
                b'\x00\x00\x00\x01'
                b'\x08\x02'
                b'\x00\x00\x00'
                b'\x90wS\xde'
                b'\x00\x00\x00\x0cIDATx'
                b'\x98cca\xf0?\x80\x00\x00\x06\n\x00\x09'
                b'\xed\xa2\xf9?'
                b'\x00\x00\x00\x00IEND'
                b'\xaeB`\x82'
            )
            path = Path(directory) / "test.png"
            path.write_bytes(png_data)
            
            # Create a non-vision model class
            class NonVisionModel:
                supports_vision = False
                def __init__(self):
                    self.call_count = 0
                    self.call_messages = []
                
                def respond(self, messages, **kwargs):
                    self.call_messages.append(messages)
                    self.call_count += 1
                    
                    if self.call_count == 1:
                        # First call: request image tool
                        return ([{"id": "img1", "function": {
                            "name": "read_file_image", 
                            "arguments": json.dumps({"path": str(path)})
                        }}], "")
                    else:
                        # Second call: provide final answer
                        return ([], "Done (but couldn't see the image)")
            
            model = NonVisionModel()
            
            result = agent.run_agent("Analyze this image", model, verbose=False)
            
            # Check that we have at least 2 calls
            self.assertGreaterEqual(len(model.call_messages), 2)
            second_call_messages = model.call_messages[1]
            
            # Find the tool message
            tool_message = None
            for msg in second_call_messages:
                if msg.get("role") == "tool":
                    tool_message = msg
                    break
            
            self.assertIsNotNone(tool_message)
            # Content should be a string (JSON), not a list
            self.assertIsInstance(tool_message["content"], str)
            
            # Parse the JSON and check for fallback note
            observation = json.loads(tool_message["content"])
            self.assertIn("note", observation)
            self.assertIn("does not support vision", observation["note"])

    def test_llama_vision_detection_mock(self):
        """Test that llama.cpp backend detects vision capability from server metadata."""
        # This test verifies the detection logic structure without requiring a real server
        from inquiry_loop.backends.llama_eng import LlamaModel
        
        # Create a mock client that simulates server responses
        class MockResponse:
            def __init__(self, data, success=True):
                self._data = data
                self.is_success = success
            
            def json(self):
                return self._data
        
        class MockClient:
            def __init__(self, vision_supported):
                self.vision_supported = vision_supported
            
            def get(self, endpoint, timeout=None):
                if endpoint == "/props":
                    if self.vision_supported:
                        return MockResponse({"modalities": {"vision": True}})
                    else:
                        return MockResponse({"modalities": {"vision": False}})
                elif endpoint == "/v1/models":
                    capabilities = {"multimodal": True} if self.vision_supported else {}
                    return MockResponse({"data": [{"id": "test-model", "capabilities": capabilities}]})
                return MockResponse({}, success=False)
        
        # Test with vision support
        model = LlamaModel.__new__(LlamaModel)
        model._alias = "test-model"
        model._client = MockClient(vision_supported=True)
        model._detect_vision_capability()
        self.assertTrue(model.supports_vision)
        
        # Test without vision support
        model._client = MockClient(vision_supported=False)
        model._detect_vision_capability()
        self.assertFalse(model.supports_vision)

    def test_mlx_supports_vision_is_false(self):
        """Test that MLX backend explicitly sets supports_vision to False."""
        from inquiry_loop.backends.mlx_eng import MLXModel
        
        # Check the class attribute directly (doesn't require instantiating)
        self.assertFalse(MLXModel.supports_vision)


if __name__ == "__main__":
    unittest.main()
