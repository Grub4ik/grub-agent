"""Existing SmartLED tools backed by the single configured Bluetooth session."""
import json
import logging
from .smartled_spectrum import SpectrumController, SCHEMA as SMARTLED_SPECTRUM_SCHEMA
from .smartled_effects import EffectController, SCHEMA as SMARTLED_EFFECT_SCHEMA
from .discover_smartled import configuration, discover_smartled
from .smartled_bluetooth import BluetoothSession, BluetoothError, ProtocolError

SMARTLED_STATIC_SCHEMA={'type':'object','properties':{c:{'type':'integer','minimum':0,'maximum':255} for c in ('r','g','b')},'required':['r','g','b'],'additionalProperties':False}
SMARTLED_RAINBOW_SCHEMA={'type':'object','properties':{'interval':{'type':'integer','minimum':100,'maximum':3600000}},'required':['interval'],'additionalProperties':False}
SMARTLED_EMPTY_SCHEMA={'type':'object','properties':{},'additionalProperties':False}
SmartLEDCommandError=BluetoothError

class SmartLEDTools:
    def __init__(self):
        address,channel=configuration()
        self._session=BluetoothSession(address,channel)
        self._spectrum=SpectrumController(self._session)
        self._effect=EffectController(self._session)

    def discover(self):return discover_smartled()

    def connect(self):
        self._session.connect()
        return {'status':'connected','transport':'bluetooth_spp','message':'Подключение подтверждено PONG. Само подключение устанавливает синий STATIC.'}

    def ping(self):
        if not self._session.connected:raise BluetoothError('Not connected; call smartled_connect first. Connecting changes the strip to blue.')
        if self._session.command('PING')!='PONG':raise ProtocolError('Invalid PING response')
        return {'status':'ok','response':'PONG'}

    def status(self):
        if not self._session.connected:raise BluetoothError('Not connected. A new connection changes the strip to blue; call smartled_connect explicitly before reading STATUS.')
        try:data=json.loads(self._session.command('STATUS'))
        except (ValueError,TypeError) as exc:raise ProtocolError('STATUS was not valid JSON') from exc
        if not isinstance(data,dict) or data.get('transport')!='bluetooth_spp' or data.get('mode') not in {'STATIC','RAINBOW','TRAFFIC_LIGHT','DYNAMIC'} or data.get('state') != 'CONNECTED' or type(data.get('uptime_ms')) is not int or data['uptime_ms'] < 0:
            raise ProtocolError('Unexpected STATUS response')
        return {'status':'ok','device':data,'rgb_readback_available':False}

    def disconnect(self):
        self._spectrum.stop()
        self._effect.stop()
        self._session.close()
        return {'status':'disconnected','message':'Bluetooth-соединение закрыто. Автономные режимы сохраняются; DYNAMIC при отключении переходит в красный STATIC.'}

    def _mode(self,command,mode,**details):
        was_running=self._spectrum.is_running
        effect_running=self._effect.is_running
        stopped=self._spectrum.stop()
        effect_stopped=self._effect.stop()
        if command=='MODE STATIC 0 0 0' and (was_running and stopped.get('off_confirmed') or effect_running and effect_stopped.get('off_confirmed')):
            return {'status':'confirmed','mode':mode,'execution_confirmed':True,'connection_closed':True,**details}
        with self._session.lock:
            try:
                self._session.connect()
                if self._session.command(command)!='OK':raise ProtocolError('Mode change not acknowledged with OK')
                return {'status':'confirmed','mode':mode,'execution_confirmed':True,'connection_closed':True,**details}
            finally:self._session.close()

    def set_static(self,r,g,b):
        if any(type(v)is not int or not 0<=v<=255 for v in (r,g,b)):raise BluetoothError('RGB channels must be integers 0–255')
        return self._mode(f'MODE STATIC {r} {g} {b}','static',requested_rgb={'r':r,'g':g,'b':b})

    def set_rainbow(self,interval):
        if type(interval)is not int or not 100<=interval<=3600000:raise BluetoothError('Rainbow interval must be 100–3600000 milliseconds')
        return self._mode(f'MODE RAINBOW INTERVAL {interval}','rainbow',interval=interval)

    def set_traffic_light(self):return self._mode('MODE TRAFFIC_LIGHT','traffic_light')
    def turn_off(self):return self.set_static(0,0,0)
    def set_work_rainbow(self):return self.set_rainbow(16000)
    def start_spectrum(self, **settings):
        self._effect.stop()
        return self._spectrum.start(**settings)

    def start_effect(self, **scene):
        self._spectrum.stop()
        return self._effect.start(**scene)

    def stop_audio_mode(self):return self._spectrum.stop()

    def stop_effect(self):return self._effect.stop()

    def close(self):
        try:self._spectrum.stop()
        except BluetoothError as exc:logging.getLogger('grub.smartled').warning('Shutdown: %s',exc)
        try:self._effect.stop()
        except BluetoothError as exc:logging.getLogger('grub.smartled').warning('Effect shutdown: %s',exc)
        finally:self._session.close()
