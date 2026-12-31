import json
import socket
import threading
import unittest
from unittest.mock import Mock,patch
from grub.tools.smartled import SmartLEDTools,SmartLEDCommandError,SMARTLED_RAINBOW_SCHEMA
from grub.tools.smartled_bluetooth import BluetoothSession,ProtocolError,FirmwareError,BluetoothError
from grub.tools.smartled_packets import encode_packet,PacketDecoder,COMMAND,RESPONSE,DYNAMIC_RGB
from jsonschema import validate,ValidationError

class PacketTests(unittest.TestCase):
    def test_fragmentation_concatenation_sequence_and_crc(self):
        raw=encode_packet(RESPONSE,65535,b'OK\n')+encode_packet(RESPONSE,0,b'PONG\n')
        decoder=PacketDecoder();packets=[]
        for byte in raw:packets.extend(decoder.feed(bytes([byte])))
        self.assertEqual([p.sequence for p in packets],[65535,0]);self.assertFalse(decoder.buffer)
        broken=bytearray(raw[:13]);broken[-1]^=1
        decoder=PacketDecoder();self.assertEqual(decoder.feed(broken),[]);self.assertEqual(decoder.errors,1)
    def test_payload_and_command_limits(self):
        for payload in (b'x'*129,b'PING\n',b'PING\0',b'PING\r'):
            with self.assertRaises(ValueError):encode_packet(COMMAND,0,payload)
        with self.assertRaises(ValueError):encode_packet(RESPONSE,0,b'x'*1025)
        with self.assertRaises(ValueError):encode_packet(DYNAMIC_RGB,0,b'xx')

class SessionTests(unittest.TestCase):
    def session(self):
        session=BluetoothSession('00:11:22:33:44:55');session.socket=Mock();return session
    def test_matching_response_no_resend(self):
        s=self.session();s.socket.recv.side_effect=[encode_packet(RESPONSE,9,b'OLD'),encode_packet(RESPONSE,0,b'OK\n')]
        conn=s.socket;self.assertEqual(s.command('MODE STATIC 255 0 0'),'OK')
        conn.sendall.assert_called_once_with(encode_packet(COMMAND,0,b'MODE STATIC 255 0 0'))
    def test_timeout_unknown_and_socket_closed(self):
        s=self.session();conn=s.socket;conn.recv.side_effect=socket.timeout()
        with self.assertRaisesRegex(BluetoothError,'unknown|timed out'):s.command('MODE STATIC 0 0 0')
        conn.sendall.assert_called_once();conn.close.assert_called_once();self.assertFalse(s.connected)
    def test_crc_error_is_protocol_failure(self):
        s=self.session();raw=bytearray(encode_packet(RESPONSE,0,b'OK\n'));raw[-1]^=1;s.socket.recv.return_value=raw
        with self.assertRaises(ProtocolError):s.command('MODE STATIC 0 0 0')
        self.assertFalse(s.connected)
    def test_firmware_busy_is_not_retried(self):
        s=self.session();s.socket.recv.return_value=encode_packet(RESPONSE,0,b'ERROR BUSY\n');conn=s.socket
        with self.assertRaises(FirmwareError):s.command('MODE RAINBOW')
        conn.sendall.assert_called_once()
    def test_sequence_wraps(self):
        s=self.session();s.sequence=65535;s.socket.recv.return_value=encode_packet(RESPONSE,65535,b'PONG\n')
        self.assertEqual(s.command('PING'),'PONG');self.assertEqual(s.sequence,0)
    def test_connect_handshake_and_failure_cleanup(self):
        with patch('grub.tools.smartled_bluetooth.socket.socket') as factory:
            conn=factory.return_value;conn.recv.return_value=encode_packet(RESPONSE,0,b'PONG\n')
            s=BluetoothSession('00:11:22:33:44:55');s.connect();s.connect()
            factory.assert_called_once();s.close();self.assertFalse(s.connected);self.assertFalse(s.decoder.buffer)
        with patch('grub.tools.smartled_bluetooth.socket.socket') as factory:
            factory.return_value.connect.side_effect=OSError('busy')
            with self.assertRaises(BluetoothError):BluetoothSession('00:11:22:33:44:55').connect()
            factory.return_value.close.assert_called_once()

class SmartLEDToolsTests(unittest.TestCase):
    def tool(self):
        led=SmartLEDTools();led._session=Mock();led._session.lock=threading.RLock();led._session.command.return_value='OK';return led
    def test_constructor_does_not_connect(self):
        with patch('grub.tools.smartled_bluetooth.socket.socket') as factory:SmartLEDTools()
        factory.assert_not_called()
    def test_static_and_off_confirm_then_release(self):
        for rgb in ((255,0,0),(0,64,0),(0,0,0)):
            led=self.tool();result=led.set_static(*rgb)
            self.assertTrue(result['execution_confirmed']);led._session.command.assert_called_once_with('MODE STATIC %d %d %d'%rgb);led._session.close.assert_called_once()
    def test_timeout_does_not_claim_success(self):
        led=self.tool();led._session.command.side_effect=BluetoothError('timeout')
        with self.assertRaises(BluetoothError):led.turn_off()
        led._session.close.assert_called_once()
    def test_rainbow_limits_and_traffic_light(self):
        led=self.tool();led.set_rainbow(3600000);led._session.command.assert_called_with('MODE RAINBOW INTERVAL 3600000')
        led.set_traffic_light();led._session.command.assert_called_with('MODE TRAFFIC_LIGHT')
        for value in (99,3600001,True):
            with self.assertRaises((SmartLEDCommandError,ValidationError)):
                validate({'interval':value},SMARTLED_RAINBOW_SCHEMA);led.set_rainbow(value)
    def test_invalid_rgb_does_not_connect(self):
        led=self.tool()
        for rgb in ((True,0,0),(-1,0,0),(256,0,0)):
            with self.assertRaises(BluetoothError):led.set_static(*rgb)
        led._session.connect.assert_not_called()
    def test_status_never_connects_implicitly_or_claims_rgb_readback(self):
        led=self.tool();led._session.connected=False
        with self.assertRaises(BluetoothError):led.status()
        led._session.connect.assert_not_called()
        led._session.connected=True;led._session.command.return_value=json.dumps({'transport':'bluetooth_spp','mode':'RAINBOW','state':'CONNECTED','uptime_ms':1})
        self.assertFalse(led.status()['rgb_readback_available'])

class SmartLEDRequestPolicyTests(unittest.TestCase):
    def test_allowed_connection_tool_executes_in_first_agent_turn(self):
        from grub.agent import AgentCore, ToolRegistry, ToolExecutor
        from grub.tools.smartled import SMARTLED_EMPTY_SCHEMA
        handler=Mock(return_value={'status':'connected'})
        registry=ToolRegistry()
        registry.register('smartled_connect','Connect without reconfirmation',SMARTLED_EMPTY_SCHEMA,handler,'write')
        llm=Mock()
        llm.chat_messages.side_effect=[
            ({'content':'','tool_calls':[{'function':{'name':'smartled_connect','arguments':{}}}]},.01),
            ({'content':'Подключился.'},.01),
        ]
        executor=ToolExecutor(registry,allowed_tool_permissions={'write':{'smartled_connect'}})
        response=AgentCore(llm,registry,executor).run('Подключись к ленте')
        handler.assert_called_once_with()
        self.assertTrue(response.tool_results[0].success)
