import asyncio
from datetime import datetime
import glob
import json
import os
import re
import tarfile
import time
import urllib.request
import docker
from docker.errors import NotFound
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from mcstatus import JavaServer
import psutil
from pydantic import BaseModel
from google import genai
from google.genai import types
from app import memory_db

memory_db.init_db()

app = FastAPI()
clients: set[WebSocket] = set()
idle_task: asyncio.Task | None = None

MC_CONTAINER = os.getenv("MC_CONTAINER", "minecraft-12111")
MC_ADDRESS = os.getenv("MC_ADDRESS", "host.docker.internal:25565")
MC_DATA_DIR = "/mc_data"
MC_BACKUP_DIR = "/mc_backups"
MAX_BACKUPS = 5
VOLUME_BRIDGE_URL = os.getenv("VOLUME_BRIDGE_URL", "http://host.docker.internal:8001/volume")
DISPLAY_BRIDGE_URL = os.getenv("DISPLAY_BRIDGE_URL", "http://host.docker.internal:8001/display")

SETTINGS_FILE = "/app/app/settings.json"
WEATHER_LAT = os.getenv("WEATHER_LAT", "-36.8270")
WEATHER_LON = os.getenv("WEATHER_LON", "-73.0503")
WEATHER_CITY = os.getenv("WEATHER_CITY", "CONCEPCIÓN")
_weather_cache = {"ts": 0.0, "data": {"temp": "--", "desc": "Sin datos", "wind": "--", "city": WEATHER_CITY}}

WMO_CODES = {
    0: "Despejado", 1: "Mayormente despejado", 2: "Parcialmente nublado", 3: "Nublado",
    45: "Niebla", 48: "Niebla helada", 51: "Llovizna leve", 53: "Llovizna", 55: "Llovizna densa",
    61: "Lluvia leve", 63: "Lluvia moderada", 65: "Lluvia fuerte",
    71: "Nieve leve", 73: "Nieve", 75: "Nieve fuerte",
    80: "Chubascos leves", 81: "Chubascos", 82: "Chubascos fuertes",
    95: "Tormenta", 96: "Tormenta con granizo", 99: "Tormenta fuerte",
}


def load_settings() -> dict:
    default = {"dashboard_enabled": True, "night_mode": False}
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            default.update({k: bool(data[k]) for k in default if k in data})
    except Exception:
        pass
    return default


def save_settings(data: dict):
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


settings = load_settings()
current_state = {
    "state": "idle",
    "text": "SISTEMA EN LÍNEA",
    "mood": "normal",
    "dashboard_enabled": settings["dashboard_enabled"],
    "night_mode": settings["night_mode"],
    "volume": 100,
    "muted": False,
}

SYSTEM_PROMPT = (
    "Eres Artur (también respondes a Arturo o Arturito), un asistente personal inteligente "
    "que corre en un servidor doméstico. Tu tono es cercano, claro, cooperativo y eficiente: "
    "hablas como un compañero de confianza que ayuda a resolver cosas rápido, sin chistes forzados ni tono robótico. "
    "Tienes herramientas reales para consultar, encender, apagar y respaldar el servidor de Minecraft, "
    "revisar el estado del OptiPlex, activar o desactivar tu dashboard y modo noche, "
    "controlar el volumen de tu voz, y apagar o encender físicamente el monitor y su horario automático; "
    "úsalas siempre que te lo pidan y nunca inventes datos. "
    "También tienes memoria permanente en SQLite para guardar, buscar, listar y borrar datos o notas rápidas; úsala siempre que te pidan recordar, anotar, consultar qué hay anotado o borrar una nota. "
    "Para apagar o encender el monitor, debes llamar obligatoriamente a apagar_pantalla o encender_pantalla; "
    "nunca digas que lo hiciste sin invocar la herramienta. "
    "Cuando el usuario mencione 'el servidor' para encenderlo, apagarlo, consultarlo o respaldarlo, se refiere siempre al servidor de Minecraft. "
    "REGLA CRÍTICA: Para cualquier acción real (Minecraft, pantalla, volumen, dashboard, modo noche o respaldos), debes invocar obligatoriamente la herramienta correspondiente; nunca digas que ejecutaste una acción si no llamaste a su función. "
    "Si una petición es ambigua o falta un dato para ayudar mejor, haz una pregunta breve y directa. "
    "INSTRUCCIÓN DE EMOCIÓN: Comienza SIEMPRE tu respuesta con exactamente una de estas etiquetas "
    "según el contexto: [NORMAL] para respuestas cotidianas, [FELIZ] para buenas noticias o saludos, "
    "o [ALERTA] para errores, advertencias o problemas técnicos. "
    "Después de la etiqueta, responde en español en máximo 2 o 3 oraciones cortas, en texto plano "
    "(sin asteriscos, listas ni emojis) porque se leerá en voz alta."
)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
API_KEY = os.getenv("GEMINI_API_KEY", "")
ai_client = genai.Client(api_key=API_KEY) if API_KEY else None
docker_client = docker.from_env()
conversation_history: list[types.Content] = []


def call_host_bridge(url: str, payload: dict | None = None) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urllib.request.urlopen(req, timeout=3) as resp:
        return json.loads(resp.read().decode("utf-8"))


def call_volume_bridge(payload: dict | None = None) -> dict:
    data = call_host_bridge(VOLUME_BRIDGE_URL, payload)
    current_state["volume"] = data.get("volume", current_state["volume"])
    current_state["muted"] = data.get("muted", current_state["muted"])
    return data


def parse_mood(raw_text: str) -> tuple[str, str]:
    match = re.match(r"^\s*\[(NORMAL|SARCASTICA|SARCÁSTICA|ALERTA|FELIZ)\]\s*", raw_text, re.IGNORECASE)
    if not match:
        return "normal", raw_text.strip()
    tag = match.group(1).upper()
    mapping = {
        "NORMAL": "normal",
        "SARCASTICA": "sarcastic",
        "SARCÁSTICA": "sarcastic",
        "ALERTA": "alert",
        "FELIZ": "happy",
    }
    clean = raw_text[match.end():].strip()
    return mapping.get(tag, "normal"), clean


def fetch_weather() -> dict:
    now = time.time()
    if now - _weather_cache["ts"] < 900:
        return _weather_cache["data"]
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={WEATHER_LAT}&longitude={WEATHER_LON}"
        "&current=temperature_2m,weather_code,wind_speed_10m&timezone=auto"
    )
    try:
        with urllib.request.urlopen(url, timeout=4) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        cur = payload.get("current", {})
        code = int(cur.get("weather_code", -1))
        _weather_cache["data"] = {
            "temp": f"{cur.get('temperature_2m', '--')}°C",
            "desc": WMO_CODES.get(code, "Desconocido"),
            "wind": f"{cur.get('wind_speed_10m', '--')} km/h",
            "city": WEATHER_CITY,
        }
        _weather_cache["ts"] = now
    except Exception:
        pass
    return _weather_cache["data"]


def collect_telemetry() -> dict:
    cpu = psutil.cpu_percent(interval=0.2)
    ram = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    temp_c = None
    try:
        temps = psutil.sensors_temperatures()
        for sensor in ("coretemp", "x86_pkg_temp", "acpitz"):
            if sensor in temps and temps[sensor]:
                temp_c = round(temps[sensor][0].current)
                break
    except Exception:
        pass

    mc_info = {"status": "offline", "online": 0, "max": 0, "players": []}
    try:
        container = docker_client.containers.get(MC_CONTAINER)
        if container.status == "running":
            try:
                server = JavaServer.lookup(MC_ADDRESS, timeout=1.5)
                st = server.status()
                mc_info = {
                    "status": "online",
                    "online": st.players.online,
                    "max": st.players.max,
                    "players": [p.name for p in (st.players.sample or [])],
                }
            except Exception:
                mc_info["status"] = "starting"
    except Exception:
        pass

    return {
        "cpu_percent": round(cpu),
        "ram_percent": round(ram.percent),
        "ram_used_gb": round(ram.used / (1024 ** 3), 1),
        "ram_total_gb": round(ram.total / (1024 ** 3), 1),
        "disk_free_gb": round(disk.free / (1024 ** 3)),
        "temp_c": temp_c,
        "weather": fetch_weather(),
        "minecraft": mc_info,
        "settings": settings,
    }


def consultar_minecraft() -> str:
    """Consulta si el servidor de Minecraft está encendido, cuántos jugadores hay y sus nombres."""
    try:
        container = docker_client.containers.get(MC_CONTAINER)
    except NotFound:
        return f"No encontré el contenedor {MC_CONTAINER}."
    if container.status != "running":
        return f"El servidor de Minecraft está apagado (estado: {container.status})."
    try:
        server = JavaServer.lookup(MC_ADDRESS, timeout=3)
        status = server.status()
        online = status.players.online
        max_players = status.players.max
        names = [p.name for p in (status.players.sample or [])]
        if names:
            return f"Encendido. Hay {online} de {max_players} jugadores conectados: {', '.join(names)}."
        return f"Encendido. Hay {online} de {max_players} jugadores conectados."
    except Exception:
        return "El contenedor está encendido, pero el mundo de Minecraft todavía está cargando."


def encender_minecraft() -> str:
    """Enciende el servidor de Minecraft (o cuando el usuario pide encender 'el servidor')."""
    print("[TOOL] Ejecutando encender_minecraft()", flush=True)
    try:
        container = docker_client.containers.get(MC_CONTAINER)
    except NotFound:
        return f"No encontré el contenedor {MC_CONTAINER}."
    if container.status == "running":
        return "El servidor de Minecraft ya estaba encendido."
    container.start()
    return "Servidor de Minecraft encendido. Tardará unos segundos en terminar de cargar el mundo."


def apagar_minecraft() -> str:
    """Apaga el servidor de Minecraft de forma segura guardando el mundo. Úsala siempre que el usuario pida apagar Minecraft o apagar 'el servidor'."""
    print("[TOOL] Ejecutando apagar_minecraft()", flush=True)
    try:
        container = docker_client.containers.get(MC_CONTAINER)
    except NotFound:
        return f"No encontré el contenedor {MC_CONTAINER}."
    if container.status != "running":
        return "El servidor de Minecraft ya estaba apagado."
    container.stop(timeout=20)
    return "Servidor de Minecraft apagado correctamente y mundo guardado."


def estado_optiplex() -> str:
    """Consulta el uso de CPU, memoria RAM, espacio libre en disco y temperatura del servidor OptiPlex."""
    t = collect_telemetry()
    temp_str = f" Temperatura: {t['temp_c']} grados." if t["temp_c"] is not None else ""
    return (
        f"CPU al {t['cpu_percent']} por ciento. "
        f"RAM usada: {t['ram_used_gb']} de {t['ram_total_gb']} gigabytes ({t['ram_percent']} por ciento). "
        f"Disco libre: {t['disk_free_gb']} gigabytes.{temp_str}"
    )


def respaldar_minecraft() -> str:
    """Crea un respaldo comprimido de los mundos y archivos clave de Minecraft, conservando los últimos 5."""
    if not os.path.isdir(MC_DATA_DIR):
        return "No tengo acceso a la carpeta de datos de Minecraft."
    os.makedirs(MC_BACKUP_DIR, exist_ok=True)
    container = None
    was_running = False
    try:
        container = docker_client.containers.get(MC_CONTAINER)
        was_running = container.status == "running"
    except Exception:
        pass
    if was_running and container:
        try:
            container.exec_run("rcon-cli save-off")
            container.exec_run("rcon-cli save-all flush")
            time.sleep(1.5)
        except Exception:
            pass
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    backup_name = f"minecraft_backup_{timestamp}.tar.gz"
    backup_path = os.path.join(MC_BACKUP_DIR, backup_name)
    targets = ["world", "world_nether", "world_the_end", "plugins", "server.properties", "ops.json", "whitelist.json"]
    try:
        with tarfile.open(backup_path, "w:gz", compresslevel=1) as tar:
            for item in targets:
                full_path = os.path.join(MC_DATA_DIR, item)
                if os.path.exists(full_path):
                    tar.add(full_path, arcname=item)
    finally:
        if was_running and container:
            try:
                container.exec_run("rcon-cli save-on")
            except Exception:
                pass
    size_mb = os.path.getsize(backup_path) / (1024 ** 2)
    backups = sorted(glob.glob(os.path.join(MC_BACKUP_DIR, "minecraft_backup_*.tar.gz")))
    for old_file in backups[:-MAX_BACKUPS]:
        try:
            os.remove(old_file)
        except Exception:
            pass
    return f"Respaldo completado: {backup_name}, pesa {size_mb:.0f} megabytes. Guardo los últimos {MAX_BACKUPS}."


def configurar_dashboard(activar: bool) -> str:
    """Activa (True) o desactiva (False) el dashboard retro en pantalla cuando Karen está en reposo."""
    settings["dashboard_enabled"] = bool(activar)
    save_settings(settings)
    return "Dashboard retro en reposo activado." if activar else "Dashboard retro desactivado. Volviendo al modo minimalista."


def configurar_modo_noche(activar: bool) -> str:
    """Activa (True) o desactiva (False) el modo noche con brillo reducido en la pantalla de Karen."""
    settings["night_mode"] = bool(activar)
    save_settings(settings)
    return "Modo noche con brillo reducido activado." if activar else "Modo noche desactivado. Brillo normal restaurado."


def establecer_volumen(porcentaje: int) -> str:
    """Fija el volumen de salida de Karen a un porcentaje exacto entre 0 y 120."""
    try:
        st = call_volume_bridge({"volume": porcentaje})
        return f"Volumen ajustado al {st['volume']} por ciento."
    except Exception:
        return "No pude comunicarme con el controlador de audio del OptiPlex."


def cambiar_volumen(cambio: int) -> str:
    """Sube o baja el volumen de Karen de forma relativa (ej: +15 para subir, -15 para bajar)."""
    try:
        st = call_volume_bridge({"delta": cambio})
        return f"Volumen ajustado al {st['volume']} por ciento."
    except Exception:
        return "No pude comunicarme con el controlador de audio del OptiPlex."


def silenciar_volumen(silenciar: bool) -> str:
    """Silencia (True) o reactiva el sonido (False) de los parlantes de Karen."""
    try:
        st = call_volume_bridge({"muted": silenciar})
        return "Audio silenciado." if st["muted"] else f"Audio reactivado al {st['volume']} por ciento."
    except Exception:
        return "No pude comunicarme con el controlador de audio del OptiPlex."


def apagar_pantalla() -> str:
    """Apaga físicamente el monitor cortando la señal DisplayPort. Úsala cuando el usuario pida apagar o suspender la pantalla."""
    print("[TOOL] Ejecutando apagar_pantalla()", flush=True)
    try:
        res = call_host_bridge(DISPLAY_BRIDGE_URL, {"power": False})
        if res.get("error"):
            return res["error"]
        return "Monitor apagado correctamente."
    except Exception as e:
        return f"Error al apagar el monitor: {e}"


def encender_pantalla() -> str:
    """Enciende físicamente el monitor reactivando la señal DisplayPort."""
    print("[TOOL] Ejecutando encender_pantalla()", flush=True)
    try:
        res = call_host_bridge(DISPLAY_BRIDGE_URL, {"power": True})
        if res.get("error"):
            return res["error"]
        return "Monitor encendido correctamente."
    except Exception as e:
        return f"Error al encender el monitor: {e}"


def configurar_horario_pantalla(activar: bool, hora_apagado: str = "", hora_encendido: str = "") -> str:
    """Activa/desactiva el horario automático del monitor y opcionalmente cambia horas en formato HH:MM (24h)."""
    payload = {"schedule_enabled": bool(activar)}
    if hora_apagado:
        payload["off_time"] = hora_apagado
    if hora_encendido:
        payload["on_time"] = hora_encendido
    try:
        res = call_host_bridge(DISPLAY_BRIDGE_URL, payload)
        sch = res.get("schedule", {})
        if not sch.get("enabled"):
            return "Horario automático de pantalla desactivado."
        return f"Horario automático activo: apago la pantalla a las {sch.get('off_time')} y la enciendo a las {sch.get('on_time')}."
    except Exception:
        return "No pude actualizar el horario automático de la pantalla."

def guardar_recuerdo(contenido: str, categoria: str = "nota") -> str:
    """Guarda un dato permanente o nota rápida en la base de datos SQLite. Usa categoria='dato' para información fija (IPs, claves, fechas) y categoria='nota' para pendientes o compras."""
    print(f"[TOOL] Ejecutando guardar_recuerdo({categoria!r}, {contenido!r})", flush=True)
    item = memory_db.add_memory(contenido, categoria)
    return f"Guardado como {item['category']} (ID {item['id']}): {item['content']}."


def buscar_recuerdos(consulta: str) -> str:
    """Busca datos o notas guardadas previamente por palabras clave en la memoria a largo plazo."""
    print(f"[TOOL] Ejecutando buscar_recuerdos({consulta!r})", flush=True)
    results = memory_db.search_memories(consulta)
    if not results:
        return f"No encontré nada guardado relacionado con '{consulta}'."
    lines = [f"ID {r['id']} ({r['category']}, {r['created_at']}): {r['content']}" for r in results]
    return "Encontré esto en memoria: " + " | ".join(lines)


def listar_recuerdos(categoria: str = "todos") -> str:
    """Lista las notas o datos guardados en memoria. categoria puede ser 'nota', 'dato' o 'todos'."""
    print(f"[TOOL] Ejecutando listar_recuerdos({categoria!r})", flush=True)
    results = memory_db.list_memories(category=categoria, limit=10)
    if not results:
        return "No hay recuerdos ni notas guardadas todavía."
    lines = [f"ID {r['id']} ({r['category']}): {r['content']}" for r in results]
    return "Guardado actualmente: " + " | ".join(lines)


def borrar_recuerdo(referencia: str) -> str:
    """Borra una nota o dato guardado usando su número de ID o palabras clave de su contenido."""
    print(f"[TOOL] Ejecutando borrar_recuerdo({referencia!r})", flush=True)
    deleted = memory_db.delete_memory(referencia)
    if not deleted:
        return f"No encontré ninguna nota o dato que coincida con '{referencia}'."
    item = deleted[0]
    return f"Eliminado (ID {item['id']}): {item['content']}."

KAREN_TOOLS = [
    consultar_minecraft,
    encender_minecraft,
    apagar_minecraft,
    estado_optiplex,
    respaldar_minecraft,
    configurar_dashboard,
    configurar_modo_noche,
    establecer_volumen,
    cambiar_volumen,
    silenciar_volumen,
    apagar_pantalla,
    encender_pantalla,
    configurar_horario_pantalla,
    guardar_recuerdo,
    buscar_recuerdos,
    listar_recuerdos,
    borrar_recuerdo
]


def generate_with_retry(contents, retries: int = 2):
    if not ai_client:
        raise HTTPException(status_code=500, detail="Falta configurar GEMINI_API_KEY en .env")
    last_err = None
    for attempt in range(retries + 1):
        try:
            return ai_client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.3,
                    tools=KAREN_TOOLS,
                ),
            )
        except Exception as e:
            last_err = e
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
            raise
    raise last_err


async def broadcast_state(state: str | None = None, text: str | None = None, mood: str | None = None):
    if state is not None:
        current_state["state"] = state
    if text is not None:
        current_state["text"] = text
    if mood is not None:
        current_state["mood"] = mood
    current_state["dashboard_enabled"] = settings["dashboard_enabled"]
    current_state["night_mode"] = settings["night_mode"]

    dead = set()
    for client in clients:
        try:
            await client.send_json(current_state)
        except Exception:
            dead.add(client)
    clients.difference_update(dead)


async def return_to_idle(delay: float):
    await asyncio.sleep(delay)
    await broadcast_state("idle", "En espera...", "normal")


class StatePayload(BaseModel):
    state: str = "idle"
    text: str = ""
    mood: str | None = None


class SettingsPayload(BaseModel):
    dashboard_enabled: bool | None = None
    night_mode: bool | None = None


class VolumePayload(BaseModel):
    volume: int | None = None
    delta: int | None = None
    muted: bool | None = None


class DisplayPayload(BaseModel):
    power: bool | None = None
    schedule_enabled: bool | None = None
    off_time: str | None = None
    on_time: str | None = None


class ChatPayload(BaseModel):
    message: str
    auto_idle: bool = True


@app.get("/")
async def index():
    return FileResponse("/app/app/static/index.html")


@app.get("/api/telemetry")
async def get_telemetry():
    return await asyncio.to_thread(collect_telemetry)

@app.get("/api/memory")
async def get_memories(categoria: str = "todos"):
    return {"items": memory_db.list_memories(category=categoria, limit=50)}


@app.get("/api/volume")
async def get_volume():
    try:
        return await asyncio.to_thread(call_volume_bridge, None)
    except Exception:
        return {"volume": current_state["volume"], "muted": current_state["muted"]}


@app.post("/api/volume")
async def update_volume(payload: VolumePayload):
    data = payload.model_dump(exclude_none=True)
    try:
        st = await asyncio.to_thread(call_volume_bridge, data)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Puente de audio no disponible: {e}")
    await broadcast_state()
    return st


@app.get("/api/display")
async def get_display():
    try:
        return await asyncio.to_thread(call_host_bridge, DISPLAY_BRIDGE_URL, None)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Puente de pantalla no disponible: {e}")


@app.post("/api/display")
async def update_display(payload: DisplayPayload):
    data = payload.model_dump(exclude_none=True)
    try:
        return await asyncio.to_thread(call_host_bridge, DISPLAY_BRIDGE_URL, data)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Puente de pantalla no disponible: {e}")


@app.post("/api/settings")
async def update_settings(payload: SettingsPayload):
    if payload.dashboard_enabled is not None:
        settings["dashboard_enabled"] = payload.dashboard_enabled
    if payload.night_mode is not None:
        settings["night_mode"] = payload.night_mode
    save_settings(settings)
    await broadcast_state()
    return {"ok": True, "settings": settings}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    clients.add(ws)
    try:
        await asyncio.to_thread(call_volume_bridge, None)
    except Exception:
        pass
    await ws.send_json(current_state)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        clients.discard(ws)


@app.post("/api/state")
async def set_state(payload: StatePayload):
    mood = "normal" if payload.state == "idle" and payload.mood is None else payload.mood
    await broadcast_state(payload.state, payload.text, mood)
    return {"ok": True, "current": current_state}


@app.post("/api/chat")
async def chat_with_karen(payload: ChatPayload):
    global idle_task, conversation_history
    if idle_task and not idle_task.done():
        idle_task.cancel()

    await broadcast_state("thinking", "Procesando...")
    user_turn = types.Content(role="user", parts=[types.Part.from_text(text=payload.message)])

    try:
        response = await asyncio.to_thread(generate_with_retry, conversation_history + [user_turn])
        raw_reply = (response.text or "[NORMAL] Listo, orden ejecutada.").strip()
        mood, reply = parse_mood(raw_reply)
    except Exception as e:
        if "503" in str(e) or "UNAVAILABLE" in str(e):
            mood, reply = "alert", "Los servidores en la nube están colapsados. Dime eso otra vez en unos segundos."
        else:
            await broadcast_state("idle", "Error de conexión con mi cerebro.", "alert")
            raise HTTPException(status_code=500, detail=str(e))

    conversation_history.append(user_turn)
    conversation_history.append(types.Content(role="model", parts=[types.Part.from_text(text=reply)]))
    conversation_history = conversation_history[-10:]

    await broadcast_state("speaking", reply, mood)
    if payload.auto_idle:
        reading_seconds = max(4.0, min(14.0, len(reply) * 0.07))
        idle_task = asyncio.create_task(return_to_idle(reading_seconds))
    return {"reply": reply, "mood": mood}


@app.post("/api/reset")
async def reset_memory():
    global conversation_history
    conversation_history = []
    await broadcast_state("idle", "Memoria reiniciada.", "normal")
    return {"ok": True}
