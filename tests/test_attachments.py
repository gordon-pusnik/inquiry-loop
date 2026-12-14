"""CLI attachment integration with real images and SQLite but no provider calls."""
from base64 import b64decode
from contextlib import closing, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageGrab

from inquiry_loop import attachments, cli
from inquiry_loop.response_types import ModelResponse
from inquiry_loop.session_store import SessionStore


class AttachmentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / 'my screenshot.png'
        Image.new('RGB', (64, 32), 'red').save(self.path)
        self.db = str(self.root / 'trace.sqlite')
        self.model = SimpleNamespace(model='fixture', supports_vision=True, close=Mock(),
                                     respond=Mock(return_value=ModelResponse([], 'Answer')))
        self.enterContext(patch('inquiry_loop.cli.create_model', return_value=self.model))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))

    def interactive(self, *commands, args=('--no-trace',)):
        with patch('builtins.input', side_effect=[*commands, '/quit']):
            self.assertEqual(cli.main(['-i', *args]), 0)

    def users(self, index=-1):
        messages = self.model.respond.call_args_list[index].args[0]
        return [m['content'] for m in messages if m['role'] == 'user']

    def check_image(self, content, text):
        self.assertEqual(content[0], {'type': 'text', 'text': text})
        self.assertEqual(content[1]['type'], 'image_url')
        url = content[1]['image_url']['url']
        self.assertTrue(url.startswith('data:image/png;base64,'))
        with Image.open(BytesIO(b64decode(url.split(',')[1]))) as picture:
            self.assertEqual(picture.getpixel((0, 0))[:3], (255, 0, 0))
        return url

    def test_one_shot_code_with_and_without_tracing(self):
        for flags in (['--no-trace'], ['--db', self.db]):
            with self.subTest(flags=flags):
                self.assertEqual(cli.main([*flags, '--image', str(self.path), 'Describe']), 0)
                self.check_image(self.users()[0], 'Describe')
        self.assertNotIn('base64,', self.output.getvalue())

    def test_chat_startup_resume_and_replay(self):
        self.interactive('/chat', 'First', args=['--db', self.db, '--image', str(self.path)])
        url = self.check_image(self.users()[0], 'First')
        with closing(SessionStore(self.db)) as store:
            sid = store.list_sessions()[0]['id']
            history = json.loads(store.get_session(sid)['history_json'])
            self.assertEqual(history[0]['image'], url)
        args = ['--db', self.db, '--resume', sid]
        self.assertEqual(cli.main([*args, '--image', str(self.path), 'Second']), 0)
        self.assertFalse(self.model.respond.call_args.kwargs['allow_tools'])
        self.check_image(self.users()[0], 'First')
        self.check_image(self.users()[1], 'Second')
        self.assertEqual(cli.main([*args, 'Third']), 0)
        self.assertEqual(self.users()[-1], 'Third')

    def test_escaped_path_status_and_single_use(self):
        escaped = str(self.path).replace(' ', '\\ ')
        self.interactive('/attach ' + escaped, '/attach', '/status', '/chat', 'First', '/attach', 'Next')
        self.check_image(self.users(0)[0], 'First')
        self.assertEqual(self.users(), ['Next'])
        self.assertIn('Pending image:', self.output.getvalue())
        self.assertIn('64 × 32', self.output.getvalue())
        self.assertIn('No pending image.', self.output.getvalue())

    def test_detach_failed_replacement_and_resets(self):
        attach = f'/attach "{self.path}"'
        for action in ('/detach', '/attach missing.png', '/new', '/research off', '/model openai'):
            with self.subTest(action=action):
                self.interactive(attach, action, '/code', 'Text')
                self.assertEqual(self.users(), ['Text'])
        self.assertIn('Not a regular image file', self.output.getvalue())

    def test_mac_clipboard_and_empty_clipboard(self):
        with (patch('inquiry_loop.attachments.sys.platform', 'darwin'),
              patch.object(ImageGrab, 'grabclipboard', side_effect=[Image.new('RGB', (12, 12), 'red'), None])):
            self.interactive('/paste', 'Describe', '/paste', 'Text')
        self.check_image(self.users(0)[0], 'Describe')
        self.assertEqual(self.users(), ['Text'])
        self.assertIn('Copy an image', self.output.getvalue())

    def test_clipboard_unavailable(self):
        with patch('inquiry_loop.attachments.sys.platform', 'linux'):
            self.interactive('/paste')
        self.assertIn('requires macOS', self.output.getvalue())
        self.model.respond.assert_not_called()

    def test_research_and_text_only_models_reject_before_file_read(self):
        with patch('inquiry_loop.cli.file_image') as read:
            self.interactive('/research off', '/attach image.png')
            self.model.supports_vision = False
            self.interactive('/attach image.png')
            with self.assertRaises(SystemExit):
                cli.main(['--no-trace', '--image', 'image.png', 'Describe'])
            read.assert_not_called()
        self.assertIn('not Research', self.output.getvalue())
        self.assertIn('vision-capable', self.output.getvalue())
        self.model.respond.assert_not_called()

    def test_invalid_image_flags(self):
        for args in ([], ['--research', 'Question'], ['--stub', 'Task'], ['--image', 'other.png', 'Task']):
            with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                cli.main(['--image', str(self.path), *args])
            self.assertEqual(error.exception.code, 2)

    def test_image_limits_and_formats(self):
        for fmt in attachments.FORMATS:
            with self.subTest(fmt=fmt):
                stream = BytesIO()
                Image.new('RGB', (4096, 128)).save(stream, format=fmt)
                result = attachments.prepare_image(stream.getvalue(), 'Example')
                self.assertEqual((result.width, result.height), (2048, 64))
                self.assertEqual(result.format, fmt)
        with self.assertRaises(ValueError):
            attachments.prepare_image(b'not an image', 'bad.png')
        with patch.object(attachments, 'MAX_IMAGE_BYTES', 10), self.assertRaises(attachments.ImageTooLarge):
            attachments.file_image(self.path)
