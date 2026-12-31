"""One serialized RFCOMM connection. No pairing or automatic reconnection."""
from __future__ import annotations
import errno
import socket
import threading
import time
from .smartled_packets import COMMAND, RESPONSE, DYNAMIC_RGB, PacketDecoder, encode_packet

class BluetoothError(RuntimeError):
    pass
class ProtocolError(BluetoothError):
    pass
class FirmwareError(BluetoothError):
    pass

class BluetoothSession:
    def __init__(self,address,channel=1):
        self.address,self.channel=address,channel
        self.lock=threading.RLock()
        self.socket=None
        self.decoder=PacketDecoder()
        self.sequence=0

    @property
    def connected(self):
        with self.lock:return self.socket is not None

    def close(self):
        with self.lock:
            connection,self.socket=self.socket,None
            self.decoder=PacketDecoder();self.sequence=0
            if connection is not None:connection.close()

    def connect(self):
        with self.lock:
            if self.socket is not None:return
            if not hasattr(socket,'AF_BLUETOOTH'):
                raise BluetoothError('Bluetooth Classic RFCOMM is unavailable on this platform')
            try:
                self.socket=socket.socket(socket.AF_BLUETOOTH,socket.SOCK_STREAM,socket.BTPROTO_RFCOMM)
                self.socket.settimeout(3)
                self.socket.connect((self.address,self.channel))
                if self.command('PING')!='PONG':raise ProtocolError('PING did not return PONG')
            except OSError as exc:
                self.close()
                if exc.errno in {errno.ENETDOWN,errno.ENODEV,errno.EAFNOSUPPORT,errno.EPROTONOSUPPORT}:
                    raise BluetoothError('Bluetooth adapter is unavailable, powered off, or lacks Classic RFCOMM support') from exc
                if exc.errno in {errno.EACCES,errno.EPERM}:
                    raise BluetoothError('Bluetooth access denied; check pairing/authorization in Linux settings') from exc
                raise BluetoothError('Bluetooth connection unavailable: device may be offline, adapter unavailable, unpaired or occupied by another client. No other client was disconnected.') from exc
            except BaseException:
                self.close();raise

    def send_rgb(self, rgb, cancel):
        if len(rgb)!=3 or any(type(value)is not int or not 0<=value<=255 for value in rgb):
            raise ValueError('RGB frame must contain three integer channels')
        with self.lock:
            if cancel.is_set():return False
            if self.socket is None:raise BluetoothError('Bluetooth connection lost')
            packet=encode_packet(DYNAMIC_RGB,self.sequence,bytes(rgb))
            self.sequence=(self.sequence+1)&0xffff
            try:
                self.socket.settimeout(.25)
                self.socket.sendall(packet)
                return True
            except OSError as exc:
                self.close()
                raise BluetoothError('RGB send failed; no automatic reconnect or resend') from exc

    def command(self,text):
        payload=text.encode('ascii')
        with self.lock:
            if self.socket is None:raise BluetoothError('Bluetooth is not connected')
            sequence=self.sequence;self.sequence=(sequence+1)&0xffff
            packet=encode_packet(COMMAND,sequence,payload)
            deadline=time.monotonic()+3
            try:
                self.socket.settimeout(1.8)
                self.socket.sendall(packet)
                while True:
                    remaining=deadline-time.monotonic()
                    if remaining<=0:raise TimeoutError()
                    self.socket.settimeout(min(remaining,1.8))
                    data=self.socket.recv(4096)
                    if not data:raise BluetoothError('Bluetooth connection lost; command outcome is unknown')
                    packets=self.decoder.feed(data)
                    if self.decoder.errors:raise ProtocolError('Invalid Bluetooth header or CRC; command execution is unconfirmed')
                    for response in packets:
                        if response.kind!=RESPONSE or response.sequence!=sequence:continue
                        value=response.payload.decode('utf-8').rstrip('\r\n')
                        if value.startswith('ERROR '):raise FirmwareError('SmartLED refused command: '+value)
                        return value
            except FirmwareError:
                raise
            except (TimeoutError,socket.timeout) as exc:
                self.close()
                raise BluetoothError('Bluetooth response timed out; command may have executed. No automatic resend.') from exc
            except (OSError,UnicodeError,ProtocolError,BluetoothError) as exc:
                self.close()
                if isinstance(exc,BluetoothError):raise
                raise BluetoothError('Bluetooth send/receive failed; command execution is unknown') from exc
