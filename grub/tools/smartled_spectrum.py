"""System-output FFT to Bluetooth RGB, with a single latest-frame slot."""
from __future__ import annotations
import importlib
import logging
import math
import threading
import time
from .smartled_audio import SpectrumAnalyzer, SpectrumSettings, SAMPLE_RATE
from .smartled_bluetooth import BluetoothError, ProtocolError

SCHEMA = {'type':'object','properties':{
    'sensitivity':{'type':'integer','minimum':0,'maximum':100,'default':70},
    'noise_threshold':{'type':'integer','minimum':0,'maximum':30,'default':1},
    'duration_seconds':{'type':'number','minimum':1,'maximum':3600,
                        'description':'Optional explicit duration; omit for continuous mode until stopped.'},
},'additionalProperties':False}
_LOG=logging.getLogger('grub.smartled.spectrum')
FPS=60

class SpectrumController:
    def __init__(self, transport):
        self.transport=transport
        self.lock=threading.Lock()
        self.latest=None
        self.worker=None
        self.stop_event=threading.Event()
        self.started=threading.Event()
        self.source_ready=threading.Event()
        self.error=None
        self.off_confirmed=False

    @property
    def is_running(self):
        with self.lock:return self.worker is not None and self.worker.is_alive()

    def start(self,sensitivity=70,noise_threshold=1,duration_seconds=None):
        settings=SpectrumSettings(sensitivity,noise_threshold)
        if duration_seconds is not None and (isinstance(duration_seconds,bool) or not isinstance(duration_seconds,(int,float)) or not math.isfinite(duration_seconds) or not 1<=duration_seconds<=3600):
            raise ValueError('Spectrum duration must be 1–3600 seconds')
        self.stop()
        with self.lock:
            self.latest=None;self.error=None;self.off_confirmed=False
            self.stop_event=threading.Event();self.started=threading.Event();self.source_ready=threading.Event()
            self.worker=threading.Thread(target=self._run,args=(settings,duration_seconds),name='smartled-spectrum',daemon=True)
            self.worker.start()
        if not self.started.wait(10):
            try:self.stop()
            finally:raise BluetoothError('Spectrum did not start in time')
        if self.error:raise BluetoothError(self.error)
        if not self.is_running:raise BluetoothError('Spectrum stopped before startup completed')
        return {'status':'running','mode':'spectrum','transport':'bluetooth_spp','fps_limit':FPS,
                'duration_seconds':duration_seconds,'frames_acknowledged':False,
                'message':'Передача RGB по системному звуку запущена; отображение каждого кадра не подтверждается.'}

    def _set_error(self,message):
        with self.lock:
            if self.error is None:self.error=message
        _LOG.error('%s',message)
        self.stop_event.set()

    def _capture(self,settings):
        try:
            sc=importlib.import_module('soundcard')
            speaker=sc.default_speaker()
            if speaker is None:raise RuntimeError('No default system speaker')
            loopback=sc.get_microphone(str(speaker.name),include_loopback=True)
            analyzer=SpectrumAnalyzer(settings)
            frames=SAMPLE_RATE//FPS
            with loopback.recorder(samplerate=SAMPLE_RATE,blocksize=frames) as recorder:
                self.source_ready.set()
                while not self.stop_event.is_set():
                    samples=recorder.record(numframes=frames)
                    if self.stop_event.is_set():break
                    frame=analyzer.process(samples)
                    with self.lock:self.latest=((frame.red,frame.green,frame.blue),time.monotonic())
        except Exception as exc:
            self._set_error('System loopback capture failed: '+str(exc))
        finally:self.source_ready.set()

    def _run(self,settings,duration):
        producer=threading.Thread(target=self._capture,args=(settings,),name='smartled-spectrum-capture',daemon=True)
        self._producer=producer
        touched=False
        try:
            producer.start()
            if not self.source_ready.wait(4):raise RuntimeError('Loopback capture startup timed out')
            if self.error or self.stop_event.is_set():return
            self.transport.connect();touched=True
            if self.stop_event.is_set():return
            if self.transport.command('MODE DYNAMIC')!='OK':raise ProtocolError('MODE DYNAMIC was not acknowledged')
            began=time.monotonic();next_frame=began
            while not self.stop_event.is_set():
                now=time.monotonic()
                if duration is not None and now-began>=duration:break
                with self.lock:latest=self.latest
                if latest is not None and now-latest[1]<.25:
                    if self.transport.send_rgb(latest[0],self.stop_event):self.started.set()
                # Drop missed ticks; never send a catch-up burst.
                next_frame=max(next_frame+1/FPS,time.monotonic()+.001)
                self.stop_event.wait(max(0,next_frame-time.monotonic()))
        except Exception as exc:
            self._set_error('Bluetooth Spectrum failed: '+str(exc))
        finally:
            self.stop_event.set()
            if producer.ident is not None:producer.join(timeout=2)
            if producer.is_alive():self._set_error('Audio capture has not stopped; no new Spectrum worker may start yet')
            if touched:
                try:
                    if not self.transport.connected:raise BluetoothError('Connection lost; safe shutdown cannot be confirmed')
                    if self.transport.command('MODE STATIC 0 0 0')!='OK':raise ProtocolError('Black STATIC was not acknowledged')
                    self.off_confirmed=True
                except Exception as exc:
                    self._set_error('Spectrum shutdown unconfirmed; disconnect may leave red STATIC: '+str(exc))
                finally:self.transport.close()
            self._producer=producer
            self.started.set()

    def stop(self):
        with self.lock:
            worker=self.worker
            if worker is None:return {'status':'already_stopped'}
            self.stop_event.set()
        worker.join(timeout=8)
        if worker.is_alive() or (getattr(self,'_producer',None) and self._producer.is_alive()):
            raise BluetoothError('Spectrum stop is pending; refusing to overlap workers')
        with self.lock:self.worker=None
        if self.error:raise BluetoothError(self.error)
        return {'status':'stopped','off_confirmed':self.off_confirmed}
