import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import os
import json
import threading
import logging
import time
import argparse
import platform
import shutil
from logging.handlers import RotatingFileHandler
from queue import Queue
from voice_command import VoiceCommandRecognizer

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

def setup_logging():
    os.makedirs("logs", exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    fh = RotatingFileHandler("logs/run.log", maxBytes=1_000_000, backupCount=5)
    fh.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    ch.setFormatter(fmt)
    fh.setFormatter(fmt)
    logger.addHandler(ch)
    logger.addHandler(fh)

class ConfigurationManager:
    def __init__(self, config_file='config.json'):
        with open(config_file, 'r') as f:
            self.config = json.load(f)
        self.camera_settings = self.config.get('camera', {'resolution': [640, 480], 'fps': 30})
        self.voice_settings = self.config.get('voice', {'wake_word': 'computer', 'activation_timeout': 5})
        self.cursor_cfg = self.config.get('cursor', {"ema_alpha": 0.35, "use_index_tip": True, "screen_margin_px": 6})
        self.scroll_cfg = self.config.get('scroll', {"step": 80, "repeat_interval_ms": 120})
        self.cooldowns = self.config.get('cooldowns', {"default_ms": 250, "lock_screen_ms": 2000, "screenshot_ms": 1500})
        self.sounds_cfg = self.config.get('sounds', {"enabled": False})
        self.os_actions = self.config.get('os_actions', {})
        self.display_cfg = self.config.get('display', {"show_window": True})

class GestureRecognizer:
    def __init__(self):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )
        self.prev_gesture = None
        self.gesture_count = 0
        self.gesture_threshold = 3
        self.last_detection_reason = ""
        self.last_landmarks = None

    def _get(self, lm, i):
        p = lm[i]
        return (p.x, p.y)

    def _is_ext(self, tip, pip, dip=None, th=0.05):
        if dip is not None:
            return tip[1] < min(pip[1], dip[1]) - th
        return tip[1] < pip[1] - th

    def _count_up(self, lm):
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        dips = [7, 11, 15, 19]
        c = 0
        for t, p, d in zip(tips, pips, dips):
            if self._is_ext(self._get(lm, t), self._get(lm, p), self._get(lm, d)):
                c += 1
        return c

    def _dist(self, a, b):
        return float(np.hypot(a[0]-b[0], a[1]-b[1]))

    def _hand_tilt(self, lm):
        idx_mcp = self._get(lm, 5)
        pky_mcp = self._get(lm, 17)
        if idx_mcp[1] + 0.06 < pky_mcp[1]:
            return "tilt_right"  
        if pky_mcp[1] + 0.06 < idx_mcp[1]:
            return "tilt_left"   
        return "none"

    def _pinch(self, lm, tip_a, tip_b, thresh=0.06):
        return self._dist(self._get(lm, tip_a), self._get(lm, tip_b)) < thresh

    def recognize_gesture(self, hand_landmarks):
        self.last_detection_reason = ""
        if not hand_landmarks:
            return "unknown"
        self.last_landmarks = hand_landmarks.landmark

        tilt = self._hand_tilt(self.last_landmarks)
        if tilt == "tilt_right":
            self.last_detection_reason = "Hand tilt right"
            gesture = "tilt_right"
        elif tilt == "tilt_left":
            self.last_detection_reason = "Hand tilt left"
            gesture = "tilt_left"
        elif self._pinch(self.last_landmarks, 4, 8):   
            self.last_detection_reason = "Thumb-index pinch"
            gesture = "pinch_index"
        elif self._pinch(self.last_landmarks, 4, 16):  
            self.last_detection_reason = "Thumb-ring pinch"
            gesture = "pinch_ring"
        else:
            fingers = self._count_up(self.last_landmarks)
            if fingers == 0:
                self.last_detection_reason = "All fingers closed"
                gesture = "fist"
            elif fingers == 1:
                self.last_detection_reason = "Single finger"
                gesture = "one_finger_up"
            elif fingers == 2:
                self.last_detection_reason = "Two fingers"
                gesture = "two_fingers_up"
            elif fingers == 3:
                self.last_detection_reason = "Three fingers"
                gesture = "three_fingers_up"
            elif fingers >= 4:
                self.last_detection_reason = "All fingers open"
                gesture = "open_palm"
            else:
                gesture = "unknown"

        if gesture == self.prev_gesture:
            self.gesture_count += 1
        else:
            self.gesture_count = 1
            self.prev_gesture = gesture

        return gesture if self.gesture_count >= self.gesture_threshold else "unknown"

class ActionController:
    def __init__(self, cfg: ConfigurationManager):
        self.cfg = cfg
        self.screen_w, self.screen_h = pyautogui.size()
        self.prev_x, self.prev_y = None, None
        self.ema_alpha = float(cfg.cursor_cfg.get('ema_alpha', 0.35))
        self.margin = int(cfg.cursor_cfg.get('screen_margin_px', 6))
        self.scroll_step = int(cfg.scroll_cfg.get('step', 80))
        self.scroll_interval = int(cfg.scroll_cfg.get('repeat_interval_ms', 120)) / 1000.0
        self.cooldowns = {
            "default": int(cfg.cooldowns.get('default_ms', 250)) / 1000.0,
            "screenshot": int(cfg.cooldowns.get('screenshot_ms', 1500)) / 1000.0,
            "lock_screen": int(cfg.cooldowns.get('lock_screen_ms', 2000)) / 1000.0
        }
        self.last_action_times = {}
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.02
        self.os_key = platform.system().lower()
        self.last_scroll_time = 0.0
        self.last_gesture = "none"

    def _cooldown_ok(self, action):
        key = action if action in self.cooldowns else "default"
        last = self.last_action_times.get(action, 0.0)
        if time.time() - last >= self.cooldowns.get(key, self.cooldowns["default"]):
            self.last_action_times[action] = time.time()
            return True
        return False

    def _map_coords(self, x_norm, y_norm):
        x = int(x_norm * self.screen_w)
        y = int(y_norm * self.screen_h)
        x = max(self.margin, min(x, self.screen_w - self.margin))
        y = max(self.margin, min(y, self.screen_h - self.margin))
        if self.prev_x is None:
            self.prev_x, self.prev_y = x, y
        x_s = int(self.ema_alpha * x + (1 - self.ema_alpha) * self.prev_x)
        y_s = int(self.ema_alpha * y + (1 - self.ema_alpha) * self.prev_y)
        self.prev_x, self.prev_y = x_s, y_s
        return x_s, y_s

    def _handle_move(self, hand_landmarks):
        idx = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
        x, y = self._map_coords(idx.x, idx.y)
        pyautogui.moveTo(x, y)
        self.last_gesture = "move_mouse"

    def _platform_hotkey(self, action):
        os_map = {"windows": "windows", "darwin": "darwin", "linux": "linux"}
        key = os_map.get(self.os_key, "windows")
        act_map = self.cfg.os_actions.get(key, {})
        if action == "screenshot":
            seq = act_map.get("screenshot", [])
            if key == "linux" and not seq:
                if shutil.which("gnome-screenshot"):
                    os.system("gnome-screenshot >/dev/null 2>&1 &")
                    return
            if seq:
                pyautogui.hotkey(*seq)
        elif action == "lock_screen":
            seq = act_map.get("lock", [])
            if key == "linux" and seq == ["loginctl_lock"]:
                os.system("loginctl lock-session >/dev/null 2>&1")
                return
            if seq:
                pyautogui.hotkey(*seq)

    def execute(self, action, hand_landmarks=None):
        if action == "move_mouse" and hand_landmarks is not None:
            self._handle_move(hand_landmarks)
            return

        if action == "left_click" and self._cooldown_ok("left_click"):
            pyautogui.click()
        elif action == "right_click" and self._cooldown_ok("right_click"):
            pyautogui.click(button="right")
        elif action == "scroll_up":
            now = time.time()
            if now - self.last_scroll_time >= self.scroll_interval:
                pyautogui.scroll(self.scroll_step)
                self.last_scroll_time = now
        elif action == "scroll_down":
            now = time.time()
            if now - self.last_scroll_time >= self.scroll_interval:
                pyautogui.scroll(-self.scroll_step)
                self.last_scroll_time = now
        elif action == "volume_up" and self._cooldown_ok("volume_up"):
            pyautogui.press('volumeup')
        elif action == "volume_down" and self._cooldown_ok("volume_down"):
            pyautogui.press('volumedown')
        elif action == "screenshot" and self._cooldown_ok("screenshot"):
            self._platform_hotkey("screenshot")
        elif action == "lock_screen" and self._cooldown_ok("lock_screen"):
            self._platform_hotkey("lock_screen")

        self.last_gesture = action

class CameraHandler:
    def __init__(self, frame_queue, config: ConfigurationManager):
        self.frame_queue = frame_queue
        width, height = config.camera_settings.get('resolution', [640, 480])
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Could not open video device")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, config.camera_settings.get('fps', 30))
        self.running = True

    def run(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret and not self.frame_queue.full():
                self.frame_queue.put(cv2.flip(frame, 1))
            elif not ret:
                time.sleep(0.01)

    def release(self):
        self.running = False
        try:
            self.cap.release()
        except Exception:
            pass

class GestureControlSystem:
    def __init__(self, cfg_path='config.json', enable_voice=None, show_window=None):
        self.config = ConfigurationManager(cfg_path)
        if enable_voice is not None:
            self.config.config.setdefault("voice", {})["enabled"] = bool(enable_voice)
        if show_window is not None:
            self.config.display_cfg["show_window"] = bool(show_window)
        self.recognizer = GestureRecognizer()
        self.action_controller = ActionController(self.config)
        self.frame_queue = Queue(maxsize=3)
        self.voice = VoiceCommandRecognizer(self.config.config)
        self.running = False
        self.fps_avg = 0.0
        self.last_frame_time = time.time()

    def _map_gesture_to_action(self, gesture):
        gmap = self.config.config.get("gestures", {})
        entry = gmap.get(gesture, {})
        return entry.get("action", "unknown")

    def _cleanup(self):
        logging.info("Cleaning up...")
        if hasattr(self, 'camera_handler'):
            self.camera_handler.release()
        self.voice.stop_listening()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        for t in list(threading.enumerate()):
            if t is not threading.main_thread():
                t.join(timeout=0.8)

    def _warmup(self):
        warm = int(self.config.camera_settings.get("warmup_seconds", 2))
        if warm <= 0:
            return
        end = time.time() + warm
        while time.time() < end and self.running:
            if not self.frame_queue.empty():
                frame = self.frame_queue.get()
                cv2.putText(frame, "Get Ready...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                cv2.imshow('Gesture & Voice Control', frame)
                cv2.waitKey(1)

    def start(self):
        logging.info("Starting Gesture & Voice Control")
        self.camera_handler = CameraHandler(self.frame_queue, self.config)
        threading.Thread(target=self.camera_handler.run, daemon=True).start()
        self.voice.start_listening()
        self.running = True
        self._warmup()

        try:
            while self.running:
                v = self.voice.get_command()
                if v:
                    if v == "stop":
                        break
                    logging.info(f"Voice action: {v}")
                    self.action_controller.execute(v)

                if not self.frame_queue.empty():
                    frame = self.frame_queue.get()
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    results = self.recognizer.hands.process(rgb)
                    gesture = "unknown"
                    if results.multi_hand_landmarks:
                        for hlm in results.multi_hand_landmarks:
                            gesture = self.recognizer.recognize_gesture(hlm)
                            action = self._map_gesture_to_action(gesture) if gesture != "unknown" else "unknown"
                            if action == "move_mouse":
                                self.action_controller.execute("move_mouse", hlm)
                            elif action != "unknown":
                                self.action_controller.execute(action)
                            mp_drawing.draw_landmarks(frame, hlm, mp_hands.HAND_CONNECTIONS)

                    now = time.time()
                    dt = now - self.last_frame_time
                    self.last_frame_time = now
                    fps = 1.0 / dt if dt > 0 else 0
                    self.fps_avg = 0.9 * self.fps_avg + 0.1 * fps if self.fps_avg else fps

                    cv2.putText(frame, f"Gesture: {gesture}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 220, 50), 2)
                    cv2.putText(frame, f"Action: {self.action_controller.last_gesture}", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 180, 255), 2)
                    cv2.putText(frame, f"Voice: {'ACTIVE' if self.voice.is_awake else 'SLEEPING'}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if not self.voice.is_awake else (0, 200, 0), 2)
                    cv2.putText(frame, f"Det: {self.recognizer.last_detection_reason}", (10, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                    cv2.putText(frame, f"FPS: {self.fps_avg:.1f}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
                    cv2.putText(frame, "Esc/Q to Quit", (10, frame.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

                    if self.config.display_cfg.get("show_window", True):
                        cv2.imshow('Gesture & Voice Control', frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):  
                    self.running = False

        except KeyboardInterrupt:
            logging.info("Interrupted by user")
        finally:
            self._cleanup()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--no-voice", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    setup_logging()
    system = GestureControlSystem(
        cfg_path=args.config,
        enable_voice=not args.no_voice,
        show_window=not args.no_window
    )
    system.start()

if __name__ == "__main__":
    main()
