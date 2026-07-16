import speech_recognition as sr
import threading
import time
import logging
from queue import Queue
import os
import platform
import re

class VoiceCommandRecognizer:
    def __init__(self, config):
        self.command_queue = Queue(maxsize=8)
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.command_mapping = config.get('voice_commands', {}) 
        self.voice_cfg = config.get('voice', {})
        self.wake_word = self.voice_cfg.get('wake_word', 'computer').lower()
        self.activation_timeout = int(self.voice_cfg.get('activation_timeout', 5))
        self.enabled = bool(self.voice_cfg.get('enabled', True))
        self.is_awake = False
        self.last_activation = 0.0
        self.running = False

        self.listen_timeout = float(self.voice_cfg.get('listen_timeout', 2.0))
        self.phrase_time_limit = int(self.voice_cfg.get('phrase_time_limit', 4))

        self.recognizer.dynamic_energy_threshold = bool(self.voice_cfg.get('dynamic_energy_threshold', True))
        with self.microphone as source:
            try:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.8)
            except Exception:
                logging.exception("Ambient noise calibration failed (non-fatal)")

        self.sounds_cfg = config.get('sounds', {"enabled": False})
        self.sounds_enabled = bool(self.sounds_cfg.get('enabled', False))
        self.sound_activate = self.sounds_cfg.get('activate', '')
        self.sound_confirm = self.sounds_cfg.get('confirm', '')

        self._build_trigger_index()

    def _build_trigger_index(self):
        self._triggers = []
        for action, triggers in self.command_mapping.items():
            for trig in triggers:
                pattern = r'\b' + re.escape(trig.strip().lower()) + r'\b'
                cre = re.compile(pattern, flags=re.IGNORECASE)
                self._triggers.append((action, trig, cre))
        self._triggers.sort(key=lambda x: len(x[1]), reverse=True)

    def _play_sound(self, path):
        if not self.sounds_enabled or not path or not os.path.exists(path):
            return
        try:
            if platform.system().lower().startswith('win'):
                import winsound
                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            else:
                os.system(f"aplay '{path}' >/dev/null 2>&1 &")
        except Exception:
            logging.debug("Failed to play sound", exc_info=True)

    def start_listening(self):
        if not self.enabled:
            logging.info("Voice disabled in config; not starting listener.")
            return
        self.running = True
        threading.Thread(target=self._listen_loop, daemon=True).start()

    def stop_listening(self):
        self.running = False

    def _tokenize(self, text):
        return [t for t in text.lower().strip().split() if t]

    def _contains_wake_word(self, text):
        tokens = self._tokenize(text)
        return self.wake_word in tokens

    def _listen_loop(self):
        while self.running:
            try:
                with self.microphone as source:
                    audio = self.recognizer.listen(source, timeout=self.listen_timeout, phrase_time_limit=self.phrase_time_limit)
                try:
                    text = self.recognizer.recognize_google(audio).lower()
                    logging.info(f"Recognized: {text}")
                    self._process_text(text)
                except sr.UnknownValueError:
                   
                    pass
                except sr.RequestError as e:
                    logging.error(f"Speech recognition service error: {e}")
            except sr.WaitTimeoutError:
                
                time.sleep(0.01)
                continue
            except Exception as e:
                
                logging.exception(f"Voice loop unexpected error: {e}")
                time.sleep(0.1)
            time.sleep(0.02)

    def _process_text(self, text):
        now = time.time()
      
        if self._contains_wake_word(text):
            self.is_awake = True
            self.last_activation = now
            self._play_sound(self.sound_activate)
            logging.info("Wake word detected — voice active")
            return

      
        if not self.is_awake:
            return

       
        if now - self.last_activation > self.activation_timeout:
            self.is_awake = False
            logging.debug("Activation expired; going back to sleep")
            return

     
        matched = False
        for action, trig, cre in self._triggers:
            if cre.search(text):
                try:
                    self.command_queue.put_nowait(action)
                    logging.info(f"Voice trigger matched: '{trig}' -> action '{action}'")
                except Exception:
                    logging.warning("Voice command queue full; dropping command")
                self.last_activation = now
                self._play_sound(self.sound_confirm)
                matched = True
                break

        if not matched:
            logging.debug(f"No matching trigger for recognized text: '{text}'")

    def get_command(self):
        return self.command_queue.get() if not self.command_queue.empty() else None
