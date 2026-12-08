"""Bounded public URL checks for research citations."""

from concurrent.futures import ThreadPoolExecutor, wait
from http.client import HTTPConnection, HTTPException
import ipaddress
from functools import lru_cache
import os
import socket
import ssl
import time
from urllib.parse import urljoin, urlsplit

import certifi


_TIMEOUT = 3.0
_REDIRECTS = {301, 302, 303, 307, 308}
_PROBES = ThreadPoolExecutor(max_workers=8, thread_name_prefix="research-source")


class InvalidSource(ValueError):
    """A URL cannot be used as a public research citation."""


def _public_addresses(host, port):
    records = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    addresses = []
    for _, _, _, _, record in records:
        address = ipaddress.ip_address(record[0])
        public_ip = getattr(address, "ipv4_mapped", None) or address
        if not public_ip.is_global or public_ip.is_multicast or "%" in str(address):
            raise InvalidSource("non_public_url")
        if address not in addresses:
            addresses.append(address)
    return addresses


@lru_cache(maxsize=4)
def _tls_context(cafile):
    return ssl.create_default_context(cafile=cafile)


def _http_status(url, deadline):
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError:
        raise InvalidSource("invalid_url") from None
    default_port = {"https": 443, "http": 80}.get(parsed.scheme)
    if (not default_port or not parsed.hostname or parsed.username is not None
            or port not in {None, default_port}
            or any(char.isspace() or char in "<>\\" or not char.isprintable() for char in url)):
        raise InvalidSource("invalid_url")
    host = parsed.hostname.encode("idna").decode("ascii")
    addresses = _public_addresses(host, default_port)
    path = parsed._replace(scheme="", netloc="", path=parsed.path or "/", fragment="").geturl()
    for address in addresses[:4]:
        timeout = min(1.5, deadline - time.monotonic())
        if timeout <= 0:
            break
        connection = HTTPConnection(host, default_port, timeout=timeout)
        stream = None
        try:
            # Connect to the checked IP. Keep the original hostname for Host and TLS.
            stream = socket.create_connection((str(address), default_port), timeout)
            if parsed.scheme == "https":
                context = _tls_context(os.environ.get("SSL_CERT_FILE") or certifi.where())
                stream = context.wrap_socket(stream, server_hostname=host)
            connection.sock = stream
            connection.request("GET", path, headers={"User-Agent": "InquiryLoop-SourceCheck/1.0"})
            with connection.getresponse() as response:
                return response.status, response.getheader("Location")
        except (OSError, HTTPException):
            continue
        finally:
            connection.close()
            if stream is not None:
                stream.close()
    return None, None


def _exclusion(url, deadline):
    for _ in range(4):
        if time.monotonic() >= deadline:
            break
        try:
            status, location = _http_status(url, deadline)
        except InvalidSource as exc:
            return str(exc)
        except (OSError, ValueError):
            return None
        if status in {404, 410}:
            return f"HTTP {status}"
        if status not in _REDIRECTS or not location:
            break
        try:
            url = urljoin(url, location)
        except ValueError:
            return None
    return None


def excluded_source_links(urls):
    """Return exclusions for confirmed dead or non-public URLs; retain inconclusive results."""
    deadline = time.monotonic() + _TIMEOUT
    probes = {_PROBES.submit(_exclusion, url, deadline): url for url in urls}
    finished, pending = wait(probes, timeout=_TIMEOUT)
    for probe in pending:
        probe.cancel()
    return {probes[probe]: reason for probe in finished if (reason := probe.result()) is not None}
