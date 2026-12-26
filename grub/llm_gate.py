"""Serialize use of one Ollama connection; queued dialogue wins over maintenance."""
from contextlib import contextmanager
from functools import wraps
import threading


def serialized(function):
    @wraps(function)
    def wrapped(self,*args,**kwargs):
        background=threading.current_thread().name=='grub-memory'
        with self._gate:
            if not background: self._foreground_waiting+=1
            try:
                while self._busy or (background and self._foreground_waiting): self._gate.wait()
                self._busy=True
            finally:
                if not background: self._foreground_waiting-=1
        try: return function(self,*args,**kwargs)
        finally:
            with self._gate:
                self._busy=False
                self._gate.notify_all()
    return wrapped

def serialized_stream(function):
    @wraps(function)
    def wrapped(self,*args,**kwargs):
        with self._gate:
            self._foreground_waiting+=1
            try:
                while self._busy: self._gate.wait()
                self._busy=True
            finally: self._foreground_waiting-=1
        try: yield from function(self,*args,**kwargs)
        finally:
            with self._gate:
                self._busy=False; self._gate.notify_all()
    return wrapped
