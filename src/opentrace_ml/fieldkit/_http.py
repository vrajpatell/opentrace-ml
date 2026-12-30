"""Small HTTPS helpers for the preparation scripts. Nothing at run time uses them.

Only ``https`` is accepted, sizes are bounded, and errors never repeat a query
string. No identifying header is sent.
"""

from __future__ import annotations

import hashlib
import io
import os
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

_AGENT = "opentrace-ml-fieldkit"
_RETRIES = 4
_CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """A source could not be read. The message names the host, not the request."""


def open_url(url: str, headers: Mapping[str, str] | None = None, timeout_s: float = 60.0):
    """Open an HTTPS URL, retrying connection errors, throttling and server errors."""
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("Only https URLs can be downloaded")
    request = urllib.request.Request(url, headers={"User-Agent": _AGENT, **(headers or {})})
    for attempt in range(_RETRIES):
        try:
            return urllib.request.urlopen(request, timeout=timeout_s)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == _RETRIES - 1:
                raise DownloadError(f"{parts.hostname} answered HTTP {error.code}") from None
        except OSError as error:
            if attempt == _RETRIES - 1:
                raise DownloadError(
                    f"Could not reach {parts.hostname}: {type(error).__name__}"
                ) from None
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def read_range(url: str, start: int, stop: int) -> bytes:
    """Bytes ``start`` up to, not including, ``stop``."""
    for attempt in range(_RETRIES):
        try:
            with open_url(url, {"Range": f"bytes={start}-{stop - 1}"}) as response:
                if response.status != 206:
                    raise DownloadError(f"{urlsplit(url).hostname} does not serve byte ranges")
                data = response.read()
            if len(data) == stop - start:
                return data
        except OSError:
            pass
        time.sleep(2**attempt)
    raise DownloadError(f"{urlsplit(url).hostname} returned incomplete data")


def download(
    url: str, destination: Path, *, sha256: str | None = None, max_bytes: int | None = None
) -> str:
    """Stream ``url`` to ``destination`` atomically and return its SHA-256.

    A file already there is reused only when it matches ``sha256``.
    """
    if sha256 is not None and destination.exists() and file_sha256(destination) == sha256:
        return sha256
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    digest, size = hashlib.sha256(), 0
    try:
        with open_url(url) as response, partial.open("wb") as output:
            expected = response.headers.get("Content-Length")
            while chunk := response.read(_CHUNK):
                size += len(chunk)
                if max_bytes is not None and size > max_bytes:
                    raise DownloadError("The file is larger than the configured limit")
                digest.update(chunk)
                output.write(chunk)
        if expected is not None and int(expected) != size:
            raise DownloadError(f"{urlsplit(url).hostname} returned incomplete data")
        if sha256 is not None and digest.hexdigest() != sha256:
            raise DownloadError("The file does not match its recorded checksum")
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


class RangeFile(io.RawIOBase):
    """Seekable read-only view of a remote file, with prefetched byte spans."""

    def __init__(self, url: str, size: int) -> None:
        super().__init__()
        self._url, self._size, self._position = url, size, 0
        self._spans: list[tuple[int, bytes]] = []
        self.bytes_read = 0

    def prefetch(self, start: int, stop: int) -> None:
        """Fetch one span in a single request so later small reads stay local."""
        start, stop = max(0, start), min(self._size, stop)
        self._spans.append((start, read_range(self._url, start, stop)))
        self.bytes_read += stop - start

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._position, io.SEEK_END: self._size}[whence]
        self._position = max(0, base + offset)
        return self._position

    def read(self, size: int = -1) -> bytes:
        stop = self._size if size < 0 else min(self._size, self._position + size)
        if stop <= self._position:
            return b""
        for start, data in self._spans:
            if start <= self._position and stop <= start + len(data):
                piece = data[self._position - start : stop - start]
                break
        else:
            piece = read_range(self._url, self._position, stop)
            self.bytes_read += len(piece)
        self._position = stop
        return piece
