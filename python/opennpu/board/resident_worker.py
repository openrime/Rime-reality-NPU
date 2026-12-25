"""Synchronous JSON-lines transport for a single, exclusively owned OpenNPU worker."""
from __future__ import annotations

import json
import os
import select
import subprocess
import time
from typing import Any


def _strict_pairs(fields: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(fields)
    if len(result) != len(fields):
        raise ValueError('Duplicate field in resident reply')
    return result


class ResidentWorker:
    """One outstanding request at a time. Never retry an ambiguous dispatch."""

    MAX_REPLY = 1 << 20

    def __init__(self, argv: list[str], timeout: float) -> None:
        self.timeout = timeout
        self.failed = False
        # Keep stderr attached to the operator. Piping it without a reader can
        # deadlock once the pipe fills, especially on hardware timeouts.
        self.process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        assert self.process.stdin is not None and self.process.stdout is not None
        self.writer = self.process.stdin
        self.reader = self.process.stdout

    def request(self, cmd: str, **fields: Any) -> dict[str, Any]:
        if self.failed:
            raise RuntimeError('Resident session failed; dispatch state uncertain')
        data = json.dumps(dict(cmd=cmd, **fields), ensure_ascii=False,
                          separators=(',', ':'), allow_nan=False).encode('utf-8')
        try:
            self.writer.write(data + b'\n')
            self.writer.flush()
            deadline = time.monotonic() + self.timeout
            line = bytearray()
            while not line.endswith(b'\n'):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not select.select([self.reader], [], [], remaining)[0]:
                    raise TimeoutError(f'{cmd} timed out after {self.timeout}s')
                chunk = os.read(self.reader.fileno(), 16384)
                if not chunk:
                    raise RuntimeError(f'Resident worker exited during {cmd}')
                line.extend(chunk)
                if len(line) > self.MAX_REPLY:
                    raise RuntimeError(f'Oversized worker response during {cmd}')
            res = json.loads(line, object_pairs_hook=_strict_pairs)
            if not isinstance(res, dict) or res.get('ok') is not True:
                raise RuntimeError(f'{cmd} failed: {res!r}')
            if 'stage_id' in fields and fields['stage_id'] != res.get('stage_id'):
                raise RuntimeError(f'Resident worker stage mismatch during {cmd}')
            return res
        except BaseException:
            self.failed = True
            raise

    def close(self) -> None:
        if self.writer.closed:
            return
        try:
            if not self.failed:
                self.request('quit')
        finally:
            # On transport failure, EOF lets the C engine drain or quarantine
            # its own outstanding DMA. Never kill the board owner mid-flight.
            try:
                self.writer.close()
            finally:
                try:
                    rc = self.process.wait(timeout=self.timeout)
                finally:
                    self.reader.close()
        if rc != 0 and not self.failed:
            raise RuntimeError(f'Resident worker exited with status {rc}')
