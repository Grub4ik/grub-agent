"""Read-only enumeration of paired Bluetooth devices; never connects or pairs."""
import os
import re
import subprocess
SMARTLED_DISCOVERY_SCHEMA={'type':'object','properties':{},'additionalProperties':False}
DEFAULT_ADDRESS='20:9B:A9:73:F4:E6'
DEVICE_NAME='SmartLED-ESP32-2.0'
class SmartLEDDiscoveryError(RuntimeError):pass

def configuration():
    address=os.environ.get('GRUB_SMARTLED_ADDRESS',DEFAULT_ADDRESS).upper()
    channel=int(os.environ.get('GRUB_SMARTLED_CHANNEL','1'))
    if not re.fullmatch(r'(?:[0-9A-F]{2}:){5}[0-9A-F]{2}',address):raise ValueError('Invalid configured Bluetooth address')
    if not 1<=channel<=30:raise ValueError('RFCOMM channel must be 1–30')
    return address,channel

def discover_smartled():
    address,channel=configuration()
    try:
        result=subprocess.run(['bluetoothctl','devices','Paired'],capture_output=True,text=True,timeout=5,check=False)
    except (OSError,subprocess.TimeoutExpired) as exc:
        raise SmartLEDDiscoveryError('Cannot list paired Bluetooth devices; check BlueZ and the adapter. Pair SmartLED manually in Linux settings.') from exc
    if result.returncode:raise SmartLEDDiscoveryError('BlueZ could not list paired devices; check adapter availability')
    for line in result.stdout.splitlines():
        match=re.fullmatch(r'Device ([0-9A-Fa-f:]{17}) (.+)',line.strip())
        if match and match[1].upper()==address and match[2]==DEVICE_NAME:
            return {'status':'found','transport':'bluetooth_spp','address':address,'channel':channel,'connected':False,'paired':True}
    return {'status':'not_found','transport':'bluetooth_spp','paired':False,'message':'Configured SmartLED is not listed as paired. Pair it manually; Grub does not change pairing.'}
