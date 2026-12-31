"""SmartLED binary protocol v1, adapted from the user-owned LEDClient. No Qt."""
import binascii
import struct
from dataclasses import dataclass

COMMAND, DYNAMIC_RGB, RESPONSE, EVENT = 1, 2, 3, 4
MAX_PAYLOAD = 1024

@dataclass(frozen=True)
class Packet:
    kind: int
    sequence: int
    payload: bytes


def encode_packet(kind: int, sequence: int, payload: bytes) -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError('Payload exceeds 1024 bytes')
    if kind == COMMAND and (len(payload) > 128 or any(c in payload for c in (b'\n', b'\r', b'\0'))):
        raise ValueError('Command must be at most 128 bytes without terminators')
    if kind == DYNAMIC_RGB and len(payload) != 3:
        raise ValueError('RGB payload must contain exactly three bytes')
    body = struct.pack('<BBHH', 1, kind, len(payload), sequence) + payload
    return b'SL' + body + struct.pack('<H', binascii.crc_hqx(body, 0xFFFF))


class PacketDecoder:
    def __init__(self):
        self.buffer = bytearray()
        self.errors = 0

    def feed(self, data: bytes) -> list[Packet]:
        self.buffer.extend(data)
        result = []
        while True:
            index = self.buffer.find(b'SL')
            if index < 0:
                self.buffer[:] = b'S' if self.buffer.endswith(b'S') else b''
                break
            if index:
                del self.buffer[:index]
            if len(self.buffer) < 8:
                break
            version, kind, length, sequence = struct.unpack_from('<BBHH', self.buffer, 2)
            if version != 1 or kind not in (COMMAND, DYNAMIC_RGB, RESPONSE, EVENT) or length > MAX_PAYLOAD:
                self.errors += 1
                del self.buffer[0]
                continue
            size = 10 + length
            if len(self.buffer) < size:
                break
            checksum = struct.unpack_from('<H', self.buffer, size - 2)[0]
            if checksum != binascii.crc_hqx(self.buffer[2:size - 2], 0xFFFF):
                self.errors += 1
                del self.buffer[0]
                continue
            result.append(Packet(kind, sequence, bytes(self.buffer[8:size - 2])))
            del self.buffer[:size]
        return result
