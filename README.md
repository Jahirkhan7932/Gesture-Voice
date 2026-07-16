# Gesture & Voice Control

Hand-gesture mouse control with wake-word voice commands. Uses MediaPipe Hands, OpenCV, PyAutoGUI, and SpeechRecognition. Robust distinct gestures (tilt and pinch), EMA cursor smoothing, HUD, logging, safety keys.

## Install
1) Python 3.10+ recommended.
2) Create venv and install:
   python -m venv .venv
   .venv/Scripts/activate  (Windows)  |  source .venv/bin/activate  (macOS/Linux)
   pip install -r requirements.txt
3) Linux: sudo apt install portaudio19-dev before installing pyaudio.

## Run
python gest_v_control.py
Options:
- --no-voice (disable mic)
- --no-window (headless)
- --config path/to/config.json

## Gestures (default)
- One finger: move cursor.
- Two fingers: left click.
- Three fingers: right click.
- Fist: scroll down (repeats while held).
- Open palm: scroll up (repeats while held).
- Tilt right (index MCP above pinky MCP): volume up.
- Tilt left (pinky MCP above index MCP): volume down.
- Pinch thumb–index: screenshot.
- Pinch thumb–ring: lock screen.

## Voice
- Say “computer” to activate for 5s; say “click”, “right click”, “scroll up/down”, “screenshot”, “lock”, “stop”.

## Safety and HUD
- Esc or Q quits. PyAutoGUI failsafe enabled (slam mouse to corner to abort).
- HUD shows current gesture, action, voice state, detection reason, and FPS.

## Logs
- Rotating logs at logs/run.log.
