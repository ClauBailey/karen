from datetime import datetime
import glob
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import subprocess
import threading
import time
import requests
import sounddevice as sd
from vosk import KaldiRecognizer, Model, SetLogLevel

SetLogLevel(-1)

KAREN_URL = "http://127.0.0.1:8000"
BRIDGE_PORT = 8001
PIPER_BIN = os.path.expanduser("~/karen/voice/piper/piper")
VOICE_MODEL = os.path.expanduser("~/karen/voice/voices/es_ES-davefx-medium.onnx")
VOSK_MODEL_PATH = os.path.expanduser("~/karen/voice/models/vosk-model-small-es-0.42")
SCHEDULE_FILE = os.path.expanduser("~/karen/voice/display_schedule.json")

SAMPLE_RATE = 16000
BLOCK_SIZE = 4000
POST_SPEAK_COOLDOWN = 0.8
WAKE_WORDS = ("artur", "arturo", "arturito", "arthur")
FILLER_WORDS = {"oye", "hola", "eh", "hey", "ok", "bueno"}
FOLLOWUP_TIMEOUT = 6.0

CACHED_OUTPUT = None
DISPLAY_POWERED = True


def load_schedule() -> dict:
    default = {"enabled": True, "off_time": "01:00", "on_time": "07:30"}
    try:
        with open(SCHEDULE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if "enabled" in data:
                default["enabled"] = bool(data["enabled"])
            for k in ("off_time", "on_time"):
                if isinstance(data.get(k), str) and re.match(r"^\d{2}:\d{2}$", data[k]):
                    default[k] = data[k]
    except Exception:
        pass
    return default


def save_schedule(data: dict):
    try:
        with open(SCHEDULE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


display_schedule = load_schedule()


def get_wayland_env() -> dict:
    env = os.environ.copy()
    runtime_dir = env.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    env["XDG_RUNTIME_DIR"] = runtime_dir
    if not env.get("WAYLAND_DISPLAY"):
        sockets = [
            os.path.basename(p)
            for p in sorted(glob.glob(os.path.join(runtime_dir, "wayland-*")))
            if not p.endswith(".lock")
        ]
        env["WAYLAND_DISPLAY"] = sockets[0] if sockets else "wayland-0"
    return env


def detect_display_output(env: dict) -> str | None:
    global CACHED_OUTPUT
    res = subprocess.run(["wlr-randr"], env=env, capture_output=True, text=True, check=False)
    outputs = []
    for line in res.stdout.splitlines():
        if line and not line[0].isspace():
            outputs.append(line.split()[0])
    for out in outputs:
        if out.startswith("DP-"):
            CACHED_OUTPUT = out
            return out
    if outputs:
        CACHED_OUTPUT = outputs[0]
        return outputs[0]
    return CACHED_OUTPUT


def get_display_state() -> dict:
    global DISPLAY_POWERED
    env = get_wayland_env()
    output = detect_display_output(env)
    if not output:
        return {"power": DISPLAY_POWERED, "output": None, "schedule": display_schedule}
    res = subprocess.run(["wlr-randr"], env=env, capture_output=True, text=True, check=False)
    in_block = False
    for line in res.stdout.splitlines():
        if line and not line[0].isspace():
            in_block = line.split()[0] == output
        elif in_block and "Enabled:" in line:
            DISPLAY_POWERED = "yes" in line.lower()
            break
    return {"power": DISPLAY_POWERED, "output": output, "schedule": display_schedule}


def set_display_power(power: bool) -> dict:
    global DISPLAY_POWERED
    env = get_wayland_env()
    output = CACHED_OUTPUT or detect_display_output(env)
    if not output:
        return {"power": DISPLAY_POWERED, "output": None, "error": "No se detectó salida DisplayPort"}
    flag = "--on" if power else "--off"
    subprocess.run(["wlr-randr", "--output", output, flag], env=env, check=False)
    DISPLAY_POWERED = bool(power)
    print(f"[DISPLAY] {output} -> {'ON' if DISPLAY_POWERED else 'OFF'}", flush=True)
    return {"power": DISPLAY_POWERED, "output": output, "schedule": display_schedule}


def wake_display_async():
    if not DISPLAY_POWERED:
        threading.Thread(target=set_display_power, args=(True,), daemon=True).start()


def schedule_worker():
    last_minute = ""
    while True:
        time.sleep(15)
        if not display_schedule.get("enabled"):
            continue
        now_hm = datetime.now().strftime("%H:%M")
        if now_hm == last_minute:
            continue
        if now_hm == display_schedule.get("off_time"):
            last_minute = now_hm
            print(f"[SCHEDULE] Apagado automático ({now_hm})", flush=True)
            set_display_power(False)
        elif now_hm == display_schedule.get("on_time"):
            last_minute = now_hm
            print(f"[SCHEDULE] Encendido automático ({now_hm})", flush=True)
            set_display_power(True)


def get_volume_state() -> dict:
    res = subprocess.run(
        ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = res.stdout.strip()
    match = re.search(r"Volume:\s*([0-9.]+)", out)
    vol = round(float(match.group(1)) * 100) if match else 100
    muted = "[MUTED]" in out
    return {"volume": vol, "muted": muted}


def set_volume_state(volume=None, delta=None, muted=None) -> dict:
    current = get_volume_state()
    if delta is not None:
        volume = current["volume"] + int(delta)
    if volume is not None:
        clamped = max(0, min(120, int(volume)))
        subprocess.run(
            ["wpctl", "set-volume", "-l", "1.2", "@DEFAULT_AUDIO_SINK@", f"{clamped / 100:.2f}"],
            check=False,
        )
        if clamped > 0 and muted is None:
            subprocess.run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"], check=False)
    if muted is not None:
        subprocess.run(
            ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1" if muted else "0"],
            check=False,
        )
    return get_volume_state()


class HostBridgeHandler(BaseHTTPRequestHandler):
    def _send_json(self, code: int, data: dict):
        body = json.dumps(data).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/volume":
            self._send_json(200, get_volume_state())
        elif self.path == "/display":
            self._send_json(200, get_display_state())
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception:
            data = {}

        if self.path == "/volume":
            state = set_volume_state(
                volume=data.get("volume"),
                delta=data.get("delta"),
                muted=data.get("muted"),
            )
            self._send_json(200, state)
        elif self.path == "/display":
            if "schedule_enabled" in data:
                display_schedule["enabled"] = bool(data["schedule_enabled"])
            for key in ("off_time", "on_time"):
                val = data.get(key)
                if isinstance(val, str) and re.match(r"^\d{2}:\d{2}$", val):
                    display_schedule[key] = val
            if any(k in data for k in ("schedule_enabled", "off_time", "on_time")):
                save_schedule(display_schedule)
            if "power" in data and data["power"] is not None:
                res = set_display_power(bool(data["power"]))
            else:
                res = get_display_state()
            self._send_json(200, res)
        else:
            self._send_json(404, {"error": "not found"})

    def log_message(self, format, *args):
        return


def start_host_bridge():
    get_display_state()
    server = ThreadingHTTPServer(("0.0.0.0", BRIDGE_PORT), HostBridgeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=schedule_worker, daemon=True).start()
    print(f"[BRIDGE] Puente de audio y pantalla activo en puerto {BRIDGE_PORT}", flush=True)


def set_mic_mute(muted: bool):
    subprocess.run(
        ["wpctl", "set-mute", "@DEFAULT_AUDIO_SOURCE@", "1" if muted else "0"],
        check=False,
    )


def set_state(state: str, text: str = ""):
    try:
        requests.post(f"{KAREN_URL}/api/state", json={"state": state, "text": text}, timeout=3)
    except Exception:
        pass


def speak(text: str):
    wav_path = "/tmp/karen_reply.wav"
    set_mic_mute(True)
    try:
        subprocess.run(
            [PIPER_BIN, "--model", VOICE_MODEL, "--output_file", wav_path],
            input=text.encode("utf-8"),
            check=True,
        )
        subprocess.run(["aplay", "-q", wav_path], check=True)
        time.sleep(POST_SPEAK_COOLDOWN)
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)
        set_mic_mute(False)


def has_wake_word(text: str) -> bool:
    words = text.lower().split()
    return any(w in WAKE_WORDS for w in words[:3])


def is_only_wake_word(text: str) -> bool:
    words = [w for w in text.lower().split() if w not in WAKE_WORDS and w not in FILLER_WORDS]
    return len(words) == 0


def listen_for_command(model: Model) -> str:
    rec = KaldiRecognizer(model, SAMPLE_RATE)
    listening_ui = False
    awaiting_followup = False
    followup_deadline = 0.0

    print("\n[IDLE] Escuchando localmente por 'Karen'...", flush=True)
    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="int16",
        channels=1,
    ) as stream:
        while True:
            data, _ = stream.read(BLOCK_SIZE)
            raw = bytes(data)

            if awaiting_followup and time.monotonic() > followup_deadline:
                print("[TIMEOUT] No dijiste nada tras llamar a Karen.", flush=True)
                awaiting_followup = False
                listening_ui = False
                set_state("idle", "En espera...")
                rec.Reset()

            if rec.AcceptWaveform(raw):
                result = json.loads(rec.Result())
                text = result.get("text", "").strip()
                if not text:
                    continue

                print(f"[LOCAL] Escuché: '{text}'", flush=True)

                if awaiting_followup:
                    wake_display_async()
                    return text

                if has_wake_word(text):
                    wake_display_async()
                    if is_only_wake_word(text):
                        awaiting_followup = True
                        followup_deadline = time.monotonic() + FOLLOWUP_TIMEOUT
                        listening_ui = True
                        set_state("listening", "¿Sí? Te escucho...")
                        print("[LISTENING] Esperando tu orden...", flush=True)
                    else:
                        return text
                elif listening_ui:
                    listening_ui = False
                    set_state("idle", "En espera...")
            else:
                if not listening_ui:
                    partial = json.loads(rec.PartialResult()).get("partial", "")
                    if has_wake_word(partial):
                        wake_display_async()
                        listening_ui = True
                        set_state("listening", "Escuchando...")
                        print("[WAKE] Palabra 'Karen' detectada...", flush=True)


def main():
    start_host_bridge()
    print("Cargando modelo de voz local Vosk...", flush=True)
    model = Model(VOSK_MODEL_PATH)
    set_mic_mute(False)
    set_state("idle", "En espera...")

    while True:
        try:
            command = listen_for_command(model)
            print(f"[ENVIANDO A GEMINI] {command}", flush=True)
            resp = requests.post(
                f"{KAREN_URL}/api/chat",
                json={"message": command, "auto_idle": False},
                timeout=30,
            )
            resp.raise_for_status()
            reply = resp.json().get("reply", "").strip()
            if reply:
                print(f"[KAREN] {reply}", flush=True)
                speak(reply)
            set_state("idle", "En espera...")
        except KeyboardInterrupt:
            print("\nDeteniendo servicio de voz...")
            set_mic_mute(False)
            set_state("idle", "Modo texto")
            break
        except Exception as e:
            print(f"[ERROR] {e}", flush=True)
            set_mic_mute(False)
            set_state("idle", "Error de conexión")
            time.sleep(2)


if __name__ == "__main__":
    main()
