import os
import unittest
from unittest.mock import patch,Mock
from grub.tools.discover_smartled import discover_smartled,configuration,SmartLEDDiscoveryError

class DiscoveryTests(unittest.TestCase):
    def test_paired_listing_never_connects(self):
        address,_=configuration()
        with patch('grub.tools.discover_smartled.subprocess.run',return_value=Mock(returncode=0,stdout=f'Device {address} SmartLED-ESP32-2.0\n')) as run:
            result=discover_smartled()
        self.assertEqual(result['status'],'found');self.assertFalse(result['connected'])
        self.assertEqual(run.call_args.args[0],['bluetoothctl','devices','Paired'])
    def test_not_paired_and_no_name_guessing(self):
        with patch('grub.tools.discover_smartled.subprocess.run',return_value=Mock(returncode=0,stdout='Device 00:11:22:33:44:55 Other\n')):
            self.assertEqual(discover_smartled()['status'],'not_found')
    def test_unavailable_adapter(self):
        with patch('grub.tools.discover_smartled.subprocess.run',side_effect=OSError()):
            with self.assertRaises(SmartLEDDiscoveryError):discover_smartled()
    def test_configuration_not_controlled_by_model(self):
        with patch.dict(os.environ,{'GRUB_SMARTLED_ADDRESS':'invalid'}):
            with self.assertRaises(ValueError):configuration()
