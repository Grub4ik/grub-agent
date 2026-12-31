import threading
import time
import unittest
from unittest.mock import Mock,patch
import numpy as np
from grub.tools.smartled_spectrum import SpectrumController
from grub.tools.smartled_bluetooth import BluetoothSession,BluetoothError
from grub.tools.smartled_packets import PacketDecoder,DYNAMIC_RGB
from grub.tools.smartled import SmartLEDTools

class SpectrumTests(unittest.TestCase):
    def transport(self):
        transport=Mock();transport.command.return_value='OK';transport.connected=True;transport.send_rgb.return_value=True
        return transport

    def source(self,controller):
        def capture(_settings):
            controller.source_ready.set()
            while not controller.stop_event.is_set():
                with controller.lock:controller.latest=((10,20,30),time.monotonic())
                controller.stop_event.wait(.01)
        return capture

    def test_dynamic_ack_before_frames_and_black_ack_before_close(self):
        transport=self.transport();controller=SpectrumController(transport)
        with patch.object(controller,'_capture',side_effect=self.source(controller)):
            result=controller.start()
            self.assertEqual(result['status'],'running')
            self.assertFalse(result['frames_acknowledged'])
            controller.stop()
        methods=[c[0] for c in transport.mock_calls]
        self.assertLess(methods.index('command'),methods.index('send_rgb'))
        self.assertEqual(transport.command.call_args.args[0],'MODE STATIC 0 0 0')
        self.assertEqual(methods[-1],'close')
        self.assertTrue(controller.off_confirmed)

    def test_capture_failure_never_connects(self):
        transport=self.transport();controller=SpectrumController(transport)
        def failure(_):
            controller._set_error('capture unavailable');controller.source_ready.set()
        with patch.object(controller,'_capture',side_effect=failure):
            with self.assertRaises(BluetoothError):controller.start()
        transport.connect.assert_not_called();transport.send_rgb.assert_not_called()

    def test_dynamic_rejected_sends_no_frames(self):
        transport=self.transport();transport.command.side_effect=['NOT OK','OK'];controller=SpectrumController(transport)
        with patch.object(controller,'_capture',side_effect=self.source(controller)):
            with self.assertRaises(BluetoothError):controller.start()
        transport.send_rgb.assert_not_called();self.assertTrue(controller.off_confirmed)

    def test_shutdown_without_ack_is_reported_as_error(self):
        transport=self.transport();controller=SpectrumController(transport)
        with patch.object(controller,'_capture',side_effect=self.source(controller)):
            controller.start();transport.command.return_value='NOT OK'
            with self.assertRaises(BluetoothError):controller.stop()
        self.assertFalse(controller.off_confirmed);transport.close.assert_called_once()

    def test_duration_expires_and_cleans_up(self):
        transport=self.transport();controller=SpectrumController(transport)
        with patch.object(controller,'_capture',side_effect=self.source(controller)):
            controller.start(duration_seconds=1)
            controller.worker.join(3)
        self.assertFalse(controller.worker.is_alive());self.assertTrue(controller.off_confirmed)

    def test_rgb_send_failure_does_not_restart_or_claim_black(self):
        transport=self.transport();controller=SpectrumController(transport)
        def fail(*args):
            transport.connected=False
            raise BluetoothError('link lost')
        transport.send_rgb.side_effect=fail
        with patch.object(controller,'_capture',side_effect=self.source(controller)):
            with self.assertRaises(BluetoothError):controller.start()
        transport.connect.assert_called_once();self.assertFalse(controller.off_confirmed)

    def test_pending_capture_prevents_overlapping_workers(self):
        transport=self.transport();controller=SpectrumController(transport)
        controller.worker=Mock();controller.worker.is_alive.return_value=False
        controller._producer=Mock();controller._producer.is_alive.return_value=True
        with self.assertRaises(BluetoothError):controller.start()
        transport.connect.assert_not_called()

    def test_replacing_effect_waits_for_previous_worker(self):
        transport=self.transport();controller=SpectrumController(transport)
        with patch.object(controller,'_capture',side_effect=self.source(controller)):
            controller.start();old=controller.worker
            controller.start();new=controller.worker
            self.assertIsNot(old,new);self.assertFalse(old.is_alive())
            controller.stop()

    def test_latest_slot_replaces_old_frame_without_burst(self):
        transport=self.transport();controller=SpectrumController(transport)
        def capture(_):
            with controller.lock:
                for i in range(1000):controller.latest=((255,0,0),time.monotonic())
            controller.source_ready.set();controller.stop_event.wait()
        with patch.object(controller,'_capture',side_effect=capture):
            controller.start();controller.stop()
        self.assertLess(transport.send_rgb.call_count,10)
        self.assertEqual(transport.send_rgb.call_args.args[0],(255,0,0))

    def test_loopback_is_speaker_not_microphone(self):
        controller=SpectrumController(self.transport());recorder=Mock()
        def record(**kwargs):
            controller.stop_event.set();return np.zeros((800,2),dtype=np.float32)
        recorder.record.side_effect=record
        context=Mock();context.__enter__=Mock(return_value=recorder);context.__exit__=Mock(return_value=False)
        source=Mock();source.recorder.return_value=context
        soundcard=Mock();soundcard.default_speaker.return_value.name='System output';soundcard.get_microphone.return_value=source
        with patch.dict('sys.modules',{'soundcard':soundcard}):
            from grub.tools.smartled_audio import SpectrumSettings
            controller._capture(SpectrumSettings())
        soundcard.get_microphone.assert_called_once_with('System output',include_loopback=True)

    def test_mode_change_cancels_effect_before_command(self):
        led=SmartLEDTools();led._spectrum=Mock();led._spectrum.is_running=True;led._spectrum.stop.return_value={'off_confirmed':True}
        led._session=Mock();led._session.lock=threading.RLock();led._session.command.return_value='OK'
        result=led.turn_off()
        self.assertTrue(result['execution_confirmed']);led._session.connect.assert_not_called()
        led._spectrum.stop.assert_called_once()

    def test_frame_packet_has_three_bytes_and_honours_cancel(self):
        transport=BluetoothSession('00:11:22:33:44:55');transport.socket=Mock();connection=transport.socket
        cancel=threading.Event()
        self.assertTrue(transport.send_rgb((10,20,30),cancel))
        packet=PacketDecoder().feed(connection.sendall.call_args.args[0])[0]
        self.assertEqual(packet.kind,DYNAMIC_RGB);self.assertEqual(packet.payload,bytes([10,20,30]))
        cancel.set();self.assertFalse(transport.send_rgb((1,2,3),cancel));connection.sendall.assert_called_once()
