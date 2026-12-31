# SPDX-FileCopyrightText: 2026-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import select
import socket
import time
from socketserver import BaseRequestHandler, ThreadingTCPServer


class _WireProxy(ThreadingTCPServer):
    """A transparent test-only proxy; captures actual requests, not builder intent."""

    daemon_threads = True

    def __init__(self, target):
        self.target = target
        self.frames = []
        self.responses = []
        self.response_delay = 0
        self.drop_writes = False
        self.write_requests = 0
        super().__init__(("127.0.0.1", 0), _Forward)


class _Forward(BaseRequestHandler):
    def handle(self):
        pending = {self.request: bytearray()}
        write = False
        with socket.create_connection(self.server.target, timeout=5) as upstream:
            pending[upstream] = bytearray()
            upstream.settimeout(None)
            while True:
                readable, _, _ = select.select([self.request, upstream], [], [], 5)
                for source in readable:
                    data = source.recv(1024 * 1024)
                    if not data:
                        return
                    if source is upstream and write and self.server.drop_writes:
                        return
                    target = upstream if source is self.request else self.request
                    if source is upstream and self.server.response_delay:
                        time.sleep(self.server.response_delay)
                    buffer = pending[source]
                    buffer.extend(data)
                    while len(buffer) >= 8:
                        size = int.from_bytes(buffer[2:8]) + 8
                        if len(buffer) < size:
                            break
                        frame = bytes(buffer[:size])
                        if source is self.request:
                            self.server.frames.append(frame)
                            write = frame[1] == 3 and bool(frame[10] & 1)
                            if write:
                                self.server.write_requests += 1
                        else:
                            self.server.responses.append(frame)
                        del buffer[:size]
                    target.sendall(data)


def _query_fields(frame):
    """Decode only the public wire header/fields needed to disprove rank-all."""
    if frame[1] != 3 or len(frame) < 30:
        return {}
    count = int.from_bytes(frame[26:28])
    offset = 8 + frame[8]
    fields = {}
    for _ in range(count):
        length = int.from_bytes(frame[offset : offset + 4])
        fields[frame[offset + 4]] = frame[offset + 5 : offset + 4 + length]
        offset += 4 + length
    return fields


def _payload_records(frames):
    """Count payload-bearing server records before any SDK client-side merge."""
    count = 0
    for frame in frames:
        if frame[1] != 3:
            continue
        offset = 8
        while offset < len(frame):
            field_count = int.from_bytes(frame[offset + 18 : offset + 20])
            op_count = int.from_bytes(frame[offset + 20 : offset + 22])
            if op_count and frame[offset + 5] == 0:
                count += 1
            offset += frame[offset]
            for _ in range(field_count + op_count):
                offset += 4 + int.from_bytes(frame[offset : offset + 4])
    return count
