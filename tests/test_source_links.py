from io import BytesIO
import socket
import time
import unittest
from unittest.mock import Mock, patch

from inquiry_loop.providers import source_links


class SourceLinkTests(unittest.TestCase):
    def test_excludes_only_definitive_failures_and_checks_redirects(self):
        base = "https://example.org"
        responses = {
            base + "/missing": (404, None),
            base + "/gone": (410, None),
            base + "/blocked": (403, None),
            base + "/limited": (429, None),
            base + "/server": (503, None),
            base + "/live": (200, None),
            base + "/moved": (302, "/missing"),
            base + "/timeout": (None, None),
        }

        with patch.object(source_links, "_http_status", side_effect=lambda url, _: responses[url]):
            excluded = source_links.excluded_source_links(list(responses))
        self.assertEqual(excluded, {
            base + "/missing": "HTTP 404", base + "/gone": "HTTP 410", base + "/moved": "HTTP 404",
        })

    def test_private_dns_redirect_is_not_contacted(self):
        public = (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 80))
        private = (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 80))
        stream = Mock()
        stream.makefile.return_value = BytesIO(b"HTTP/1.1 302 Found\r\nLocation: http://localhost/\r\n\r\n")
        with (patch.object(source_links.socket, "getaddrinfo", side_effect=[[public], [private]]),
              patch.object(source_links.socket, "create_connection", return_value=stream) as connect):
            result = source_links._exclusion("http://example.org/source", time.monotonic() + 3)
        self.assertEqual(result, "non_public_url")
        connect.assert_called_once()
        self.assertEqual(connect.call_args.args[0], ("93.184.216.34", 80))
        self.assertIn(b"Host: example.org\r\n", stream.sendall.call_args.args[0])

    def test_malformed_redirect_keeps_the_result_inconclusive(self):
        with patch.object(source_links, "_http_status", return_value=(302, "https://[")):
            self.assertIsNone(source_links._exclusion("https://example.org", time.monotonic() + 3))
