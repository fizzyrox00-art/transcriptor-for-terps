import tkinter as tk
from tkinter import ttk, colorchooser, filedialog
import json
import queue
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["ONEDNN_PRIMITIVE_CACHE_CAPACITY"] = "0"
import time
import logging
import threading
import concurrent.futures
import traceback
import onnxruntime as ort
import numpy as np
import math
from scipy.signal import resample_poly
import pyaudiowpatch as pyaudio
import tkinter.font as tkfont
from collections import deque
from ctypes import wintypes
from Motor_Kroko import MotorKroko

import zipfile
from pathlib import Path

import psutil
import time
import threading

import gc
import gzip
import sqlite3
import re

# ---------------------------------------------------------------------------
# Optimización de CTranslate2 (motor de Argos)
# ---------------------------------------------------------------------------
os.environ.setdefault("ARGOS_DEVICE_TYPE", "cpu")
os.environ.setdefault("ARGOS_INTRA_THREADS", "2")
os.environ.setdefault("ARGOS_INTER_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("CT2_FORCE_CPU_ISA", "AVX2")

import stanza
_stanza_pipeline_original = stanza.Pipeline

def _stanza_pipeline_offline(*args, **kwargs):
    kwargs["download_method"] = None
    kwargs["resources_filepath"] = _ruta_asset(
        "assets/stanza/resources.json")

    return _stanza_pipeline_original(*args, **kwargs)

stanza.Pipeline = _stanza_pipeline_offline

import argostranslate.package
import argostranslate.translate

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)
logging.getLogger("argostranslate.utils").setLevel(logging.WARNING)
logging.getLogger("stanza").setLevel(logging.ERROR)

# ---------------------------------------------------------------------------
# Clase para SileroVAD
# ---------------------------------------------------------------------------

class SileroVAD:
    def __init__(self, ruta_modelo, sample_rate=16000):
        if sample_rate != 16000:
            raise ValueError("Silero VAD (v5) solo soporta 16kHz.")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = HILOS_SILERO_ONNX
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(
            ruta_modelo,
            providers=["CPUExecutionProvider"],
            sess_options=opts)
        self._sample_rate = np.array(sample_rate, dtype=np.int64)
        self._chunk_size = 512
        self._context_size = 64
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def reset(self):
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def process(self, audio_int16):
        if len(audio_int16) != self._chunk_size:
            raise ValueError(f"Se esperaban {self._chunk_size} muestras.")
        audio_f32 = audio_int16.astype(np.float32) / 32768.0
        audio_f32 = audio_f32.reshape(1, -1)
        input_with_context = np.concatenate([self._context, audio_f32], axis=1)
        self._context = audio_f32[:, -self._context_size:]
        output, self._state = self._session.run(
            None,
            {"input": input_with_context, "sr": self._sample_rate, "state": self._state})
        return float(output[0][0])

# ---------------------------------------------------------------------------
# Manejo de excepciones fatales
# ---------------------------------------------------------------------------
def _generar_reporte_fallo(tipo, valor, tb):
    try:
        from datetime import datetime
        import platform
        import sherpa_onnx

        ahora = datetime.now().strftime("%Y%m%d_%H%M%S")
        nombre = f"terpi_fallo_{ahora}.txt"
        ruta = os.path.join(CARPETA_PROGRAMA, nombre)
        lineas = []
        lineas.append("=" * 70)
        lineas.append("REPORTE DE FALLO - TERPI")
        lineas.append("=" * 70)
        lineas.append(f"Fecha: {datetime.now().isoformat(timespec='seconds')}")
        lineas.append(f"Version Terpi: {VERSION_TERPI}")
        lineas.append(f"Licencia: {LICENCIA_TERPI}")
        lineas.append("")
        lineas.append("--- ENTORNO ---")
        lineas.append(f"SO: {platform.platform()}")
        lineas.append(f"Python: {sys.version}")
        lineas.append(f"Arquitectura: {platform.machine()}")
        lineas.append(f"Executable: {sys.executable}")
        lineas.append(f"Frozen: {getattr(sys, 'frozen', False)}")
        try:
            lineas.append(f"sherpa_onnx: {getattr(sherpa_onnx, '__version__', 'desconocida')}")
        except Exception:
            lineas.append("sherpa_onnx: no disponible")
        try:
            import onnxruntime
            lineas.append(f"onnxruntime: {onnxruntime.__version__}")
        except Exception:
            lineas.append("onnxruntime: no disponible")
        lineas.append("")
        lineas.append("--- ESTADO DE TERPI ---")
        try:
            lineas.append(f"IDIOMA: {IDIOMA}")
            lineas.append(f"TRADUCCION_ACTIVA: {TRADUCCION_ACTIVA}")
            lineas.append(f"PUNTUACION_ACTIVA: {PUNTUACION_ACTIVA}")
            lineas.append(f"Audio pausado: {_audio_pausado}")
            lineas.append(f"Cola de audio: {audio_queue.qsize()}")
            lineas.append(f"Historial: {len(historial)}")
            lineas.append(f"Tarjetas visuales: {len(_tarjetas_visuales)}")
            lineas.append(f"Stream activo: {stream_actual.get('stream') is not None}")
            lineas.append(f"SR_ACTUAL: {SR_ACTUAL}")
        except Exception as e:
            lineas.append(f"(no se pudo leer estado: {e})")
        lineas.append("")
        lineas.append("--- TRACEBACK ---")
        lineas.extend(traceback.format_exception(tipo, valor, tb))
        lineas.append("")
        lineas.append("--- ULTIMAS LINEAS DEL LOG ---")
        try:
            ruta_log = globals().get("RUTA_LOG_ACTUAL")
            if ruta_log and os.path.exists(ruta_log):
                with open(ruta_log, "r", encoding="utf-8", errors="replace") as f:
                    contenido = f.readlines()
                lineas.extend(contenido[-200:])
            else:
                lineas.append("(log no configurado o no encontrado)")
        except Exception as e:
            lineas.append(f"(no se pudo leer log: {e})")

        return ruta
    except Exception as e:
        print(f"No se pudo generar el reporte: {e}")
        return None

def _manejar_excepcion_fatal(tipo, valor, tb):
    traceback.print_exception(tipo, valor, tb)
    print()
    print("=" * 60)
    print("Ami encontró un error y se cerrará.")
    ruta_reporte = _generar_reporte_fallo(tipo, valor, tb)
    if ruta_reporte:
        print(f"Se generó un reporte en: {ruta_reporte}")
        print("Comparte ese archivo en el dev para ayudar a diagnosticar.")
    else:
        print("No se pudo generar el reporte automático.")
        print("Copia el mensaje de arriba y compártelo en el grupo.")
    print("=" * 60)
    try:
        input("Pulsa Enter para cerrar...")
    except Exception:
        pass

sys.excepthook = _manejar_excepcion_fatal


# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
if getattr(sys, "frozen", False):
    CARPETA_PROGRAMA = os.path.dirname(sys.executable)
else:
    CARPETA_PROGRAMA = os.path.dirname(os.path.abspath(__file__))

MODELO_ES = os.path.join(CARPETA_PROGRAMA, "kroko_es_fp32")
MODELO_EN = os.path.join(CARPETA_PROGRAMA, "kroko_en_fp32")
CARPETA_TRADUCCIONES = os.path.join(CARPETA_PROGRAMA, "translate models")

RUTA_APPDATA = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "Terpi-Kroko")
RUTA_CONFIG = os.path.join(RUTA_APPDATA, "config.json")

RUTA_LOGS = os.path.join(RUTA_APPDATA, "logs")
RUTA_LOG_ACTUAL = os.path.join(RUTA_LOGS, "terpi.log")


# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
MAX_COLA_AUDIO = 100
IDIOMA = "INGLÉS"
TRADUCCION_ACTIVA = True
PUNTUACION_ACTIVA = False
DEBUG_TEXTO = False
CONFIANZA_MINIMA = 0.3
PALABRAS_VACIAS = {"the", "a", "an", "of", "to", "in", "at", "on"}
MIN_PALABRAS_CONFIRMAR = 4
TIMEOUT_FLUSH_SEG = 1.5
BLOQUES_POR_CICLO = 5
TICK_PROCESAR_MS = 10
TICK_WATCHDOG_MS = 2000
WATCHDOG_MIN_INTERVALO_SEG = 30.0
TICK_BUFFER_MS = 100
TIMEOUT_STREAM_SEG = 5
CODIGO_ARGOS = {"INGLÉS": "en", "ESPAÑOL": "es"}
HILOS_PROCESAMIENTO = 2
HILOS_CLASIFICACION = 1
HILOS_VOXLINGUA_ONNX = 2
HILOS_SILERO_ONNX = 1
VL_BUFFER_SEG = 3.0
VL_MIN_AUDIO_SEG = 2.5
VL_INTERVALO_SEG = 1.0
VL_CONFIANZA_MINIMA = 0.65
VL_CONFIANZA_RELATIVA = 0.95
VL_CONFIANZA_CONJUNTA = 0.25

BUFFER_RECUPERACION_SEG = 5.0
SILENCIO_FIN_TURNO_SEG = 1.8

HOTKEY_ID = 1
VK_F8 = 0x77
WM_HOTKEY =0x0312
WM_QUIT = 0x0012
MOD_NOREPEAT = 0x4000

VERSION_TERPI = "2.0.0"
LICENCIA_TERPI = "GPL-3.0"

URL_GITHUB = "https://github.com/fizzyrox00-art/transcriptor-for-terps"
URL_GITHUB_ISSUES = "https://github.com/fizzyrox00-art/transcriptor-for-terps/issues"
URL_FACEBOOK = "https://www.facebook.com/santiago.cachocordova.3"
EMAIL_CONTACTO = "elvientoazul@outlook.com"

URL_PAYPAL = "https://www.paypal.com/donate/?hosted_button_id=EJE43CLNFE6Q6"
CLABE_DONACIONES = "722969010149372781"
BENEFICIARIO = "Ivan Santiago Cacho Cordova"

TEMAS_PREDEFINIDOS = {
    "Terpi Original": {
        "fondo_ventana": "#000000",
        "fondo_texto": "#1E1E1E",
        "color_parcial": "#B8B8B8",
        "color_ingles": "#a5d7f2",
        "color_español": "#f2b27a",
        "color_traduccion": "#999999",
        "fuente_texto": "Merriweather",
        "fuente_ui": "Jost",
        "color_boton": "#2A2A2A",
        "color_boton_fg": "#E0E0E0",
        "color_boton_active": "#3A3A3A",
        "tamaño_ui": 11,
    },
    "☀ Bubblegum": {
        "fondo_ventana": "#ffabcc",
        "fondo_texto": "#ffebf0",
        "color_parcial": "#5E5E5E",
        "color_ingles": "#008b8b",
        "color_español": "#4b0082",
        "color_traduccion": "#8B5A7A",
        "fuente_texto": "Comic Sans MS",
        "fuente_ui": "Segoe UI",
        "color_boton": "#f589a7",
        "color_boton_fg": "#2e0308",
        "color_boton_active": "#e37f9b",
        "tamaño_ui": 11,
    },
    "☀ Profesional": {
        "fondo_ventana": "#4e2a1b",
        "fondo_texto": "#ce8757",
        "color_parcial": "#5A3A2A",
        "color_ingles": "#000080",
        "color_español": "#cc0000",
        "color_traduccion": "#5A3A2A",
        "fuente_texto": "Georgia",
        "fuente_ui": "Segoe UI",
        "color_boton": "#402114",
        "color_boton_fg": "#f4ecd8",
        "color_boton_active": "#361f10",
        "tamaño_ui": 11,
    },
    "☀ Ocean": {
        "fondo_ventana": "#0b2e59",
        "fondo_texto": "#a8d8d8",
        "color_parcial": "#1A4A5A",
        "color_ingles": "#3a8756",
        "color_español": "#293d85",
        "color_traduccion": "#1A4A5A",
        "fuente_texto": "Consolas",
        "fuente_ui": "Segoe UI",
        "color_boton": "#1b5a8a",
        "color_boton_fg": "#ffffff",
        "color_boton_active": "#2470a8",
        "tamaño_ui": 11,
    },
    "☀ TerpiAmiga": {
        "fondo_ventana": "#0055AA",
        "fondo_texto": "#AAAAAA",
        "color_parcial": "#383838",
        "color_ingles": "#000000",
        "color_español": "#000000",
        "color_traduccion": "#1c1c1c",
        "fuente_texto": "Topaz a500a1000a2000",
        "fuente_ui": "Topaz a500a1000a2000",
        "color_boton": "#AAAAAA",
        "color_boton_fg": "#000000",
        "color_boton_active": "#0055AA",
        "tamaño_ui": 11,
    },
    "🌙 Midnight": {
        "fondo_ventana": "#0a0a12",
        "fondo_texto": "#12121a",
        "color_parcial": "#B8B8B8",
        "color_ingles": "#66b2ff",
        "color_español": "#ffb366",
        "color_traduccion": "#999999",
        "fuente_texto": "Consolas",
        "fuente_ui": "Segoe UI",
        "color_boton": "#1e2a3a",
        "color_boton_fg": "#c8d8e8",
        "color_boton_active": "#2a3a50",
        "tamaño_ui": 11,
    },
    "🌙 Cyberpunk": {
        "fondo_ventana": "#000000",
        "fondo_texto": "#111111",
        "color_parcial": "#B8B8B8",
        "color_ingles": "#00ffcc",
        "color_español": "#ff00ff",
        "color_traduccion": "#732f2f",
        "fuente_texto": "Consolas",
        "fuente_ui": "Segoe UI",
        "color_boton": "#003d33",
        "color_boton_fg": "#00ffcc",
        "color_boton_active": "#006655",
        "tamaño_ui": 11,
    },
    "🌙 Sakura Night": {
        "fondo_ventana": "#1a1a24",
        "fondo_texto": "#222230",
        "color_parcial": "#B8B8B8",
        "color_ingles": "#ff99cc",
        "color_español": "#99ccff",
        "color_traduccion": "#684269",
        "fuente_texto": "Merriweather",
        "fuente_ui": "Segoe UI",
        "color_boton": "#3a2a3a",
        "color_boton_fg": "#ffb3d9",
        "color_boton_active": "#4d3a4d",
        "tamaño_ui": 11,
    },
    "🌙 Cassette Futurism": {
        "fondo_ventana": "#000000",
        "fondo_texto": "#000000",
        "color_parcial": "#B8B8B8",
        "color_ingles": "#207a39",
        "color_español": "#C17C1A",
        "color_traduccion": "#4A8A5A",
        "fuente_texto": "VT323",
        "fuente_ui": "VT323",
        "color_boton": "#000000",
        "color_boton_fg": "#C9D9D8",
        "color_boton_active": "#01a3b2",
        "tamaño_ui": 14,
    }
}

_config_visual = {
    "fondo_ventana": "#000000",
    "fondo_texto": "#1E1E1E",
    "fuente_texto": "Merriweather",
    "color_ingles": "#a5d7f2",
    "color_español": "#f2b27a",
    "color_traduccion": "#999999",
    "color_parcial": "#B8B8B8",
    "fuente_ui": "Jost",
    "modo_dislexia": False,
    "fuente_dislexia": "OpenDyslexic",
    "tamaño_texto": 11,
    "tamaño_ui": 11,
    "modo_tdah": False,
    "modo_daltonismo_rv": False,
    "modo_daltonismo_aa": False,
    "modo_vision_cansada": False,
    "imagen_fondo": None,
    "color_boton": "#2a2a2a",
    "color_boton_fg": "white",
    "color_boton_active": "#3a3a3a",
    "geometria_ventana": "900x650+100+50",
    "deteccion_automatica_idioma": True,
    "modo_tarjetas": True,
    "asistencia_lexica": True,
    "asistencia_fonetica": True,
    "anclajes_es": True,
    "diccionario_medico_es": True,
    "farmacologia_es_ampliada": False,
    "trituradora_automatica": True,
    "limite_intervenciones": 50,
    "tarjetas_horizontal": False,
}


# ---------------------------------------------------------------------------
# Carga y guardado de configuración
# ---------------------------------------------------------------------------
def cargar_configuracion():
    global _config_visual
    if os.path.exists(RUTA_CONFIG):
        try:
            with open(RUTA_CONFIG, "r", encoding="utf-8") as f:
                datos_guardados = json.load(f)
                _config_visual.update(datos_guardados)
            log.info("Configuración cargada desde %s", RUTA_CONFIG)
        except Exception as e:
            log.error("Error al cargar la configuración: %s", e)

    if "color_ingles" not in _config_visual:
        _config_visual["color_ingles"] = "#a5d7f2"
    if "color_español" not in _config_visual:
        _config_visual["color_español"] = "#f2b27a"

    _config_visual.setdefault("color_traduccion", "#999999")
    _config_visual.setdefault("color_parcial", "#B8B8B8")
    _config_visual.setdefault("color_boton", "#2A2A2A")
    _config_visual.setdefault("color_boton_fg", "white")
    _config_visual.setdefault("color_boton_active", "#3A3A3A")
    _config_visual.setdefault("geometria_ventana", "900x650+100+50")
    _config_visual.setdefault("tamaño_ui", 11)
    _config_visual.setdefault("deteccion_automatica_idioma", True)
    _config_visual.setdefault("tarjetas_horizontales", False)


def guardar_configuracion():
    try:
        os.makedirs(RUTA_APPDATA, exist_ok=True)
        with open(RUTA_CONFIG, "w", encoding="utf-8") as f:
            json.dump(_config_visual, f, indent=4, ensure_ascii=False)
    except Exception as e:
        log.error("Error al guardar la configuración: %s", e)


cargar_configuracion()


# ---------------------------------------------------------------------------
# Variables globales de la UI
# ---------------------------------------------------------------------------
frame_fuente_ref = None
frame_toggles_ref = None
frame_panel_superior = None
combo_fuente = None
btn_reiniciar = None
btn_pausa_audio = None
var_traduccion = None
chk_traduccion = None
label_estado = None
texto = None
scroll_texto = None
preview_widget = None
label_fondo = None
btn_mostrar_flotante = None
ventana_ajustes_ref = None
_widgets_fuente_ui = []
_imagen_fondo_original = None
_job_fondo = None
_ultimo_tamaño_fondo = (0, 0)
_info_completa_ref = None
titulo_carga = None
mensaje_carga = None
gif_carga = None
frame_panel_superior = None
frame_panel_inferior = None
label_atajos = None
frame_bienvenida = None
label_bienvenida = None
label_instrucciones = None

# ---------------------------------------------------------------------------
# Perfilador de rendimiento
# ---------------------------------------------------------------------------

_proceso_perfil = psutil.Process(os.getpid())

def _ram_mb():
    return _proceso_perfil.memory_info().rss / (1024 ** 2)

def _medir_carga(nombre, funcion, *args, **kwargs):
    def medir():
        memoria = _proceso_perfil.memory_info()

        return (memoria.rss / (1024 ** 2),
            memoria.vms / (1024 ** 2),
            psutil.virtual_memory().available / (1024 ** 2))

    ram_inicio, privada_inicio, disponible_inicio = medir()
    tiempo_inicio = time.perf_counter()

    pico = [ram_inicio, privada_inicio]
    disponible_min = [disponible_inicio]

    detener = threading.Event()

    def muestrear():
        while not detener.is_set():
            ram, privada, disponible = medir()
            pico[0] = max(pico[0], ram)
            pico[1] = max(pico[1], privada)
            disponible_min[0] = min(disponible_min[0], disponible)
            detener.wait(0.1)

    monitor = threading.Thread(
        target=muestrear,
        daemon=True)

    log.info("[PERFIL] Iniciando %s | RSS: %.1f MiB | "
        "Privada: %.1f MiB | Disponible: %.1f MiB",
        nombre,
        ram_inicio,
        privada_inicio,
        disponible_inicio)

    monitor.start()

    try:
        return funcion(*args, **kwargs)

    finally:
        detener.set()
        monitor.join()

        ram_final, privada_final, disponible_final = medir()

        pico[0] = max(pico[0], ram_final)
        pico[1] = max(pico[1], privada_final)

        disponible_min[0] = min(disponible_min[0], disponible_final)

        duracion = time.perf_counter() - tiempo_inicio

        log.info("[PERFIL] %s | Tiempo: %.2f s | "
            "RSS: %.1f -> %.1f MiB | Pico RSS: %.1f MiB | "
            "Privada: %.1f -> %.1f MiB | "
            "Pico privada: %.1f MiB | "
            "RAM disponible minima: %.1f MiB",
            nombre,
            duracion,
            ram_inicio,
            ram_final,
            pico[0],
            privada_inicio,
            privada_final,
            pico[1],
            disponible_min[0])

# ---------------------------------------------------------------------------
# Manejo de diccionarios de Terpi
# ---------------------------------------------------------------------------

_servicio_lexico = None
_hover_texto = None

from glosario.hover import HoverLexico
from glosario.servicio import ServicioGlosario, DOMINIOS

def _cancelar_lexico(entrada):
    evento = entrada.pop("lexico_cancelacion", None)
    if evento is not None: evento.set()
    tarea = entrada.pop("lexico_tarea", None)
    if tarea is not None: tarea.cancel()
    entrada.pop("lexico_resultados", None)
    entrada.pop("lexico_contenido", None)

def _contenido_lexico(entrada):
    _, prefijo = _etiqueta_y_prefijo(entrada["idioma_origen"])
    original = entrada["original"]
    return original[len(prefijo):] if original.startswith(prefijo) else original

def _solicitar_lexico(entrada, contenido, reanalisis=False):
    global _servicio_lexico
    if not _entrada_vigente(entrada) or not _config_visual.get("asistencia_lexica", True): return
    idioma = CODIGO_ARGOS[entrada["idioma_origen"]]
    dominios = tuple(k for k in DOMINIOS if _config_visual.get("diccionario_" + k, True))
    if idioma == "en" and not dominios: return
    if idioma == "es" and not (_config_visual.get("diccionario_es", True)
                                or _config_visual.get("diccionario_medico_es", True)): return
    if not contenido or entrada.get("lexico_contenido") == contenido: return
    _cancelar_lexico(entrada)
    evento = threading.Event()
    entrada["lexico_cancelacion"] = evento
    entrada["lexico_contenido"] = contenido
    entrada["lexico_t_solicitud"] = time.perf_counter()
    if reanalisis:
        log.info("[GLOSARIO PERF] idioma=%s origen=reanalisis palabras=%d", idioma, len(contenido.split()))
    else:
        log.info("[GLOSARIO PERF] idioma=%s final_a_solicitud_ms=%.1f palabras=%d", idioma,
                 (entrada["lexico_t_solicitud"]-entrada.get("lexico_t_final", entrada["lexico_t_solicitud"]))*1000,
                 len(contenido.split()))
    ajustes = {"dominios": dominios, "fonetica": _config_visual.get("asistencia_fonetica", True),
               "morfologia": _config_visual.get("morfologia_es", True),
               "anclajes_es": _config_visual.get("anclajes_es", True),
               "regionalismos_es": _config_visual.get("diccionario_es", True),
               "medico_es": _config_visual.get("diccionario_medico_es", True),
               "farmacologia_es_ampliada": _config_visual.get("farmacologia_es_ampliada", False) is True}
    if _servicio_lexico is None: _servicio_lexico = ServicioGlosario(_ruta_asset)
    entrada["lexico_tarea"] = _servicio_lexico.solicitar(contenido, idioma, ajustes, evento,
        lambda resultados: cola_ui.put(("resultado_lexico", entrada, contenido, resultados, evento)),
        texto_crudo=entrada.get("contenido_crudo") if idioma == "es" else None)

def _resultados_lexicos(entrada):
    if not _config_visual.get("asistencia_lexica", True): return []
    if entrada.get("lexico_contenido") != _contenido_lexico(entrada): return []
    return entrada.get("lexico_resultados", [])

def _aplicar_resultado_lexico(entrada, contenido, resultados, evento):
    if (evento.is_set() or not _entrada_vigente(entrada)
            or entrada.get("lexico_cancelacion") is not evento
            or contenido != _contenido_lexico(entrada)): return
    entrada.pop("lexico_tarea", None)
    inicio_dibujo = time.perf_counter()
    entrada["lexico_resultados"] = resultados
    tarjeta = _tarjetas_visuales.get(id(entrada))
    if tarjeta is not None and tarjeta.winfo_exists():
        fuente = _config_visual["fuente_dislexia"] if _config_visual["modo_dislexia"] else _config_visual["fuente_texto"]
        if resultados or tarjeta._hover.datos:
            tarjeta._hover.aplicar("1.0", contenido, resultados, CODIGO_ARGOS[entrada["idioma_origen"]],
                                  (fuente, _config_visual["tamaño_texto"]), "lex_")
            if len(resultados) >= 2:
                tarjeta._programar_altura()
    else:
        _aplicar_lexico_plano(entrada)
        
    log.info("[GLOSARIO PERF] modo=%s solicitud_a_dibujo_ms=%.1f dibujo_ms=%.1f coincidencias=%d",
             "tarjeta" if tarjeta is not None else "clasico",
             (inicio_dibujo-entrada.get("lexico_t_solicitud",inicio_dibujo))*1000,
             (time.perf_counter()-inicio_dibujo)*1000,len(resultados))

def _aplicar_lexico_plano(entrada):
    if _hover_texto is None or not _entrada_vigente(entrada): return
    marca = entrada.get("marca_inicio")
    if not marca or marca not in texto.mark_names(): return
    _, prefijo = _etiqueta_y_prefijo(entrada["idioma_origen"])
    fuente = _config_visual["fuente_dislexia"] if _config_visual["modo_dislexia"] else _config_visual["fuente_texto"]
    _hover_texto.aplicar(f"{marca}+{len(prefijo)}c", _contenido_lexico(entrada),
        _resultados_lexicos(entrada), CODIGO_ARGOS[entrada["idioma_origen"]],
        (fuente, _config_visual["tamaño_texto"]), f"lex_{id(entrada)}_")

def _cambiar_asistencia():
    for entrada in historial:
        _cancelar_lexico(entrada)
    if texto is not None:
        if _hover_texto is not None:
            _hover_texto.limpiar()
        for entrada in historial:
            tarjeta = _tarjetas_visuales.get(id(entrada))
            if tarjeta is not None and tarjeta.winfo_exists() and tarjeta._hover.datos:
                tarjeta._hover.limpiar()
                tarjeta._programar_altura()
        for entrada in historial:
            _solicitar_lexico(entrada, _contenido_lexico(entrada), reanalisis=True)
    guardar_configuracion()

# ---------------------------------------------------------------------------
# Ventana principal y Pantalla de Carga
# ---------------------------------------------------------------------------
ventana = tk.Tk()

_ruta_ico = os.path.join(CARPETA_PROGRAMA, "assets", "Terpicono.ico")
if os.path.exists(_ruta_ico):
    try:
        ventana.iconbitmap(_ruta_ico)
    except Exception as e:
        log.warning("No se pudo cargar el icono: %s", e)

_geo = _config_visual.get("geometria_ventana", "900x650+100+50")
try:
    if "x" in _geo and ("+" in _geo or "-" in _geo):
        ventana.geometry(_geo)
    else:
        ventana.geometry("900x650")
except Exception:
    ventana.geometry("900x650")

ventana.configure(bg=_config_visual["fondo_ventana"])
ventana.title("[EN] Terpi v2")

def _cargar_gif_animado(ruta_gif, label, intervalo_ms=None, tamaño_max=(300, 300)):
    if not os.path.exists(ruta_gif):
        log.warning("GIF no encontrado: %s", ruta_gif)
        return
    try:
        from PIL import Image, ImageTk, ImageSequence

        frames = []
        delays = []
        img = Image.open(ruta_gif)
        for frame in ImageSequence.Iterator(img):
            frame = frame.convert("RGBA")
            if tamaño_max is not None:
                frame.thumbnail(tamaño_max, Image.Resampling.LANCZOS)
            frames.append(ImageTk.PhotoImage(frame))
            delays.append(frame.info.get("duration", intervalo_ms or 100))

        if not frames:
            return

        log.info("GIF cargado: %s (%d frames)",
                 os.path.basename(ruta_gif),
                 len(frames))

        def _animar(indice=0):
            try:
                if not label.winfo_exists():
                    return
                label.config(image=frames[indice])
                label.image = frames[indice]
                delay = delays[indice] if intervalo_ms is None else intervalo_ms
                label.after(max(10, delay), _animar, (indice + 1) % len(frames))
            except Exception:
                pass

        _animar()

    except Exception as e:
        log.warning("No se pudo cargar el GIF animado: %s", e)

_ruta_gif_carga = os.path.join(CARPETA_PROGRAMA, "assets", "ami_carga.gif")
gif_carga = tk.Label(ventana, bg=_config_visual["fondo_ventana"])
gif_carga.pack(pady=(45, 10))
_cargar_gif_animado(_ruta_gif_carga, gif_carga, tamaño_max=(300, 300))

titulo_carga = tk.Label(
    ventana, text="TERPI",
    font=("Jost", 40),
    bg=_config_visual["fondo_ventana"],
    fg="white")
titulo_carga.pack(pady=(10, 10))

mensaje_carga = tk.Label(
    ventana, text="Terpi está iniciando...",
    font=("Jost", 14),
    bg=_config_visual["fondo_ventana"],
    fg="#BBBBBB")
mensaje_carga.pack(pady=(0, 10))

from random import shuffle as _barajar_creditos_carga

_CREDITOS_CARGA = (
    ("Guillermo Ortiz G. (J4three6)", "Contribución técnica al renderizado incremental"),
    ("Andres Hrdez", "Community tester"),
    ("Angel David", "Special Thanks"),
)

_creditos_carga_pendientes = []
_ultimo_credito_carga = None
_creditos_carga_job = None

creditos_carga = tk.Label(ventana,
                          font=("Jost", 11),
                          bg=_config_visual["fondo_ventana"],
                          fg="#BBBBBB",
                          justify="center",
                          anchor="center",)
creditos_carga.pack(side="bottom",
                    fill="x",
                    padx=12,
                    pady=(4, 12))

def _rotar_creditos_carga():
    global _creditos_carga_job, _ultimo_credito_carga
    _creditos_carga_job = None
    if creditos_carga is None or not creditos_carga.winfo_exists():
        return
    if not _creditos_carga_pendientes:
        _creditos_carga_pendientes.extend(_CREDITOS_CARGA)
        _barajar_creditos_carga(_creditos_carga_pendientes)
        if _creditos_carga_pendientes[-1] == _ultimo_credito_carga:
            _creditos_carga_pendientes[0], _creditos_carga_pendientes[-1] = (
                _creditos_carga_pendientes[-1], _creditos_carga_pendientes[0])
    _ultimo_credito_carga = _creditos_carga_pendientes.pop()
    nombre, rol = _ultimo_credito_carga
    creditos_carga.configure(text=f"Gracias, {nombre}\n{rol}")
    _creditos_carga_job = ventana.after(3000, _rotar_creditos_carga)

def _detener_creditos_carga():
    global _creditos_carga_job, creditos_carga
    if _creditos_carga_job is not None:
        ventana.after_cancel(_creditos_carga_job)
        _creditos_carga_job = None
    if creditos_carga is not None:
        creditos_carga.destroy()
        creditos_carga = None

_rotar_creditos_carga()
ventana.update()

def _validar_geometria_en_pantalla():
    try:
        ventana.update_idletasks()
        x = ventana.winfo_x()
        y = ventana.winfo_y()
        w = ventana.winfo_width()
        h = ventana.winfo_height()
        sw = ventana.winfo_screenwidth()
        sh = ventana.winfo_screenheight()

        fuera_x = x + w < 0 or x > sw
        fuera_y = y + h < 0 or y > sh
        if fuera_x or fuera_y:
            ventana.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")
    except Exception as e:
        log.warning("Error validando geometría: %s", e)

import ctypes

def _cargar_fuente_local(ruta_relativa):
    if getattr(sys, 'frozen', False):
        base = sys._MEIPASS
    else:
        base = os.path.dirname(os.path.abspath(__file__))
    
    ruta = os.path.join(base, ruta_relativa)
    
    if not os.path.exists(ruta):
        log.warning("Fuente no encontrada: %s", ruta)
        return False
        
    try:
        add_font = ctypes.windll.gdi32.AddFontResourceExW
        path_buf = ctypes.create_unicode_buffer(ruta)
        if add_font(path_buf, 0x10, 0):
            log.info("Fuente cargada: %s", os.path.basename(ruta))
            return True
    except Exception as e:
        log.warning("Error cargando fuente %s: %s", ruta, e)
    return False


_cargar_fuente_local("assets/fonts/Jost-Regular.ttf")
_cargar_fuente_local("assets/fonts/Jost-Bold.ttf")
_cargar_fuente_local("assets/fonts/Topaz-a500.ttf")
_cargar_fuente_local("assets/fonts/VT323.ttf")
_cargar_fuente_local("assets/fonts/Merriweather-Regular.ttf")
_cargar_fuente_local("assets/fonts/Merriweather-Italic.ttf")
_cargar_fuente_local("assets/fonts/OpenDyslexic-Regular.otf")
_cargar_fuente_local("assets/fonts/OpenDyslexic-Bold.otf")
_cargar_fuente_local("assets/fonts/AtkinsonHyperlegible-Bold.ttf")
_cargar_fuente_local("assets/fonts/AtkinsonHyperlegible-Italic.ttf")
_cargar_fuente_local("assets/fonts/AtkinsonHyperlegible-Regular.ttf")
log.info("Todas las fuentes cargadas. Familias disponibles: %s", 
         [f for f in tkfont.families() if "Dyslexic" in f or "Jost" in f or "Topaz" in f])

ventana.after(100, _validar_geometria_en_pantalla)


# ---------------------------------------------------------------------------
# Estado global
# ---------------------------------------------------------------------------
_reconocedores = {"ESPAÑOL": None, "INGLÉS": None}
SR_ACTUAL = 48000
_puntuador = None
RUTAS_MODELOS = {"ESPAÑOL": MODELO_ES, "INGLÉS": MODELO_EN}
_traducciones = {}
historial = []
_buffer_frase = ""
_ultimo_flush = time.time()
_idioma_buffer = None
_buffer_recuperacion = deque()
_bytes_recuperacion = 0

_generacion_clasificador = 0
_generacion_conversacion = 0
_tareas_postprocesamiento = set()
_tarjetas_visuales = {}
_tareas_por_entrada = {}
_job_ancho_tarjetas = None
_ancho_tarjetas = 0
_intervenciones_trituradas = 0
_autoscroll_activo = True
_job_autoscroll = None

_turno_en_validacion = False
_textos_provisionales = []

_ultimo_parcial = ""
audio_queue = queue.Queue(maxsize=MAX_COLA_AUDIO)
_audio_recibidos = 0
_audio_descartados = 0
_audio_procesados = 0
_audio_pico_cola = 0
cola_ui = queue.Queue()
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=HILOS_PROCESAMIENTO, thread_name_prefix="PostProcesamiento")
_executor_voxlingua = concurrent.futures.ThreadPoolExecutor(max_workers=HILOS_CLASIFICACION, thread_name_prefix="VoxLingua")
stream_actual = {"stream": None,
    "pyaudio": None,
    "device": None,
    "sr": None,
    "canales": 1,
    "ultimo_bloque": time.time()}
_dispositivos_cache = []
_primera_carga = True

_audio_pausado = False
_audio_pausa_lock = threading.Lock()
_fuente_audio_actual = None
_fuente_audio_pausa = None
_aviso_pausa_audio = ""
_audio_reinicio_pendiente = False

_sesion_voxlingua = None
_mapa_idiomas = {}
_buffer_idioma = np.array([], dtype=np.int16)
_ultimo_intento_clasificar = 0.0
_muestras_silencio = 0

_vad_silero = None
_buffer_vad = np.array([], dtype=np.int16)
_umbral_voz = 0.35
_clasificando_idioma = False
_en_intervencion = False

_hotkey_registrado = False
_hotkey_thread = None
_hotkey_thread_id = None

# ---------------------------------------------------------------------------
# Lógica de procesamiento
# ---------------------------------------------------------------------------
def iniciar_turno_provisional():
    global _turno_en_validacion
    global _buffer_idioma
    global _generacion_clasificador
    global _ultimo_intento_clasificar
    _generacion_clasificador += 1
    _flush_buffer(forzar=True)
    _turno_en_validacion = True
    _textos_provisionales.clear()
    limpiar_audio_recuperacion()
    _buffer_idioma = np.array([], dtype=np.int16)
    _ultimo_intento_clasificar = 0.0

    log.info("Inicio de intervención provisional")

def traducir(texto_original, idioma_origen):
    if not TRADUCCION_ACTIVA:
        return None

    from_code =CODIGO_ARGOS.get(idioma_origen)
    if from_code not in ("en", "es"):
        return None

    to_code = "es" if from_code == "en" else "en"

    traductor = _traducciones.get((from_code, to_code))
    if traductor is None:
        return None
    while isinstance(traductor, argostranslate.translate.CachedTranslation):
        traductor = traductor.underlying

    try:
        return traductor.translate(texto_original)
    except Exception:
        log.error("Error durante la traducción.")
        return None


def _seguir_final():
    global _job_autoscroll
    _job_autoscroll = None
    if _autoscroll_activo and texto is not None and texto.winfo_exists():
        texto.yview_moveto(1.0)


def _solicitar_autoscroll():
    global _job_autoscroll
    if _autoscroll_activo and _job_autoscroll is None:
        _job_autoscroll = texto.after_idle(_seguir_final)


def _actualizar_barra_scroll(primero, ultimo):
    scroll_texto.set(primero, ultimo)
    if _autoscroll_activo and float(ultimo) < 1.0:
        _solicitar_autoscroll()


def _desplazamiento_manual(*args):
    global _autoscroll_activo
    _autoscroll_activo = False
    texto.yview(*args)
    _autoscroll_activo = texto.yview()[1] >= 1.0
    if _autoscroll_activo:
        _solicitar_autoscroll()


def _rueda_texto(event):
    delta = getattr(event, "delta", 0)
    num = getattr(event, "num", None)
    if num == 4:
        unidades = -3
    elif num == 5:
        unidades = 3
    elif delta:
        unidades = max(1, round(abs(delta) * 3 / 120))
        if delta > 0:
            unidades = -unidades
    else:
        return "break"
    _desplazamiento_manual("scroll", unidades, "units")
    return "break"


def _tecla_scroll(event):
    if event.keysym == "Home":
        _desplazamiento_manual("moveto", 0.0)
    elif event.keysym == "End":
        _desplazamiento_manual("moveto", 1.0)
    elif event.keysym in ("Prior", "Next"):
        _desplazamiento_manual("scroll", -1 if event.keysym == "Prior" else 1, "pages")
    else:
        _desplazamiento_manual("scroll", -1 if event.keysym == "Up" else 1, "units")
    return "break"


def listar_loopbacks_disponibles():
    resultado = []
    try:
        with pyaudio.PyAudio() as p:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_output = wasapi_info.get("defaultOutputDevice", -1)

            for loopback in p.get_loopback_device_info_generator():
                nombre_altavoz = loopback["name"]
                nombre_visible = nombre_altavoz.replace(" [Loopback]", "").strip()

                es_defecto = False
                try:
                    default_speakers = p.get_device_info_by_index(default_output)
                    if default_speakers["name"] in nombre_altavoz:
                        es_defecto = True
                except Exception:
                    pass

                resultado.append({
                    "indice": loopback["index"],
                    "nombre": nombre_visible,
                    "sr": int(loopback["defaultSampleRate"]),
                    "canales": min(loopback["maxInputChannels"], 2),
                    "es_defecto": es_defecto,
                })
    except Exception as e:
        log.error("Error listando dispositivos de loopback: %s", e)

    resultado.sort(key=lambda d: not d["es_defecto"])
    return resultado

def _remuestrear_a_16k(audio_np, sr_original):
    if sr_original == 16000:
        return audio_np.astype(np.int16)
    try:
        divisor = math.gcd(16000, int(sr_original))
        up = 16000 // divisor
        down = int(sr_original) // divisor

        audio_f32 = audio_np.astype(np.float32)
        audio_16k = resample_poly(audio_f32, up, down)
        return np.clip(audio_16k, -32768, 32767).astype(np.int16)
    except Exception as e:
        log.warning("Error remuestreando audio con resample_poly: %s", e)
        n_salida = int(len(audio_np) * 16000 / sr_original)
        indices = np.linspace(0, len(audio_np) - 1, n_salida)
        return np.interp(indices, np.arange(len(audio_np)), audio_np).astype(np.int16)

def flush_reconocedor_actual():
    rec = _reconocedores.get(IDIOMA)
    if rec is None:
        return ""

    try:
        texto_final = rec.finalizar()
        _monitor_resultado_final()
        rec.reset()
        return texto_final
    except Exception as e:
        log.warning("Error en flush_reconocedor_actual: %s", e)
        return ""

def callback_pyaudio(in_data, frame_count, time_info, status):
    global _audio_recibidos
    global _audio_descartados
    global _audio_pico_cola

    if _audio_pausado:
        return (None, pyaudio.paContinue)

    if status:
        log.warning("Audio status: %s", status)

    stream_actual["ultimo_bloque"] = time.time()

    try:
        audio_np = np.frombuffer(in_data, dtype=np.int16)
        canales = stream_actual.get("canales", 1)

        if canales > 1:
            audio_np = (audio_np.reshape(-1, canales)
                .mean(axis=1)
                .astype(np.int16))
        with _audio_pausa_lock:
            if _audio_pausado:
                return (None, pyaudio.paContinue)
            _audio_recibidos += 1
            audio_queue.put_nowait(audio_np.tobytes())
            _audio_pico_cola = max(_audio_pico_cola, audio_queue.qsize())

    except queue.Full:
        _audio_descartados += 1

    except Exception as e:
        log.warning("Error en callback: %s", e)

    return (None, pyaudio.paContinue)

def cerrar_stream():
    global _fuente_audio_actual
    s = stream_actual.get("stream")
    if s is not None:
        try:
            if s.is_active():
                s.stop_stream()
        except Exception as e:
            log.warning("Error deteniendo stream: %s", e)
        try:
            s.close()
        except Exception as e:
            log.warning("Error cerrando stream: %s", e)
    p = stream_actual.get("pyaudio")
    if p is not None:
        try:
            p.terminate()
        except Exception as e:
            log.warning("Error cerrando PyAudio: %s", e)
    stream_actual["stream"] = None
    stream_actual["pyaudio"] = None
    stream_actual["device"] = None
    stream_actual["sr"] = None
    _fuente_audio_actual = None

def abrir_stream(dispositivo_dict, *, reanudar=False):
    global _fuente_audio_actual
    if _audio_pausado and not reanudar:
        return
    cerrar_stream()
    _flush_buffer(forzar=True)
    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break

    indice = dispositivo_dict["indice"]
    sr = dispositivo_dict["sr"]
    canales = dispositivo_dict.get("canales", 2)
    stream_actual["canales"] = canales
    preparar_reconocedores(sr)
    _monitor_reiniciar()

    p = stream = None
    try:
        p = pyaudio.PyAudio()
        blocksize = int(sr * 0.1)
        stream = p.open(
            format=pyaudio.paInt16, channels=canales, rate=sr,
            frames_per_buffer=blocksize, input=True,
            input_device_index=indice, stream_callback=callback_pyaudio,)
        stream.start_stream()
        stream_actual["stream"] = stream
        stream_actual["pyaudio"] = p
        stream_actual["device"] = indice
        stream_actual["sr"] = sr
        stream_actual["ultimo_bloque"] = time.time()
        _fuente_audio_actual = dict(dispositivo_dict)
    except Exception as e:
        if stream is not None:
            try:
                stream.close()
            except Exception:
                log.exception("Error liberando stream tras fallo de apertura")
        if p is not None:
            try:
                p.terminate()
            except Exception:
                log.exception("Error liberando PyAudio tras fallo de apertura")
        stream_actual.update(stream=None, pyaudio=None, device=None, sr=None)
        _fuente_audio_actual = None
        log.error("Error abriendo stream: %s", e)
        raise

# ---------------------------------------------------------------------------
# Pausado temporal de WASAPI loopback
# ---------------------------------------------------------------------------

def _actualizar_titulo_audio():
    idioma_corto = "EN" if IDIOMA == "INGLÉS" else "ES"
    sufijo = " · Pausado" if _audio_pausado else ""
    if _audio_pausado and "no confirmada" in _aviso_pausa_audio:
        sufijo = " · Pausa de procesamiento"
    ventana.title(f"[{idioma_corto}] Terpi v2{sufijo}")

def _actualizar_ui_pausa():
    _actualizar_titulo_audio()
    if btn_pausa_audio is not None:
        btn_pausa_audio.configure(text="▶ Reanudar (F9)" if _audio_pausado else "⏸ Pausar (F9)")
    if btn_mostrar_flotante is not None:
        btn_mostrar_flotante.configure(text=("👁 Pausa · F9" if _audio_pausado else "👁"))
    if _audio_pausado and label_estado is not None:
        label_estado.configure(text="⏸ " + (_aviso_pausa_audio or "Captación de audio pausada (F9)"))

def _vaciar_cola_pausa():
    n = 0
    while True:
        try:
            audio_queue.get_nowait()
            n += 1
        except queue.Empty:
            return n

def _identidad_fuente(d):
    if d is None:
        return None
    return tuple(d.get(k) for k in ("indice", "nombre", "sr", "canales"))

def _resolver_fuente_pausa():
    if _fuente_audio_pausa is None:
        return None
    identidad = _identidad_fuente(_fuente_audio_pausa)
    exactas = [d for d in _dispositivos_cache if _identidad_fuente(d) == identidad]
    if len(exactas) == 1:
        return exactas[0]
    equivalentes = [d for d in _dispositivos_cache if _identidad_fuente(d)[1:] == identidad[1:]]
    return equivalentes[0] if len(equivalentes) == 1 else None

def _finalizar_turno_pausa():
    global _generacion_clasificador, _turno_en_validacion, _en_intervencion
    global _ultimo_parcial, _buffer_idioma, _buffer_vad
    global _muestras_silencio, _ultimo_intento_clasificar

    _generacion_clasificador += 1
    try:
        rec = _reconocedores.get(IDIOMA)
        pendiente = ""
        if rec is not None:
            pendiente = rec.finalizar()
            rec.reset()
        if pendiente:
            recibir_texto_kroko(pendiente)
        if _turno_en_validacion:
            confirmar_turno_provisional()
        _flush_buffer(forzar=True)
    finally:
        _turno_en_validacion = False
        _en_intervencion = False
        _ultimo_parcial = ""
        _muestras_silencio = 0
        _ultimo_intento_clasificar = 0.0
        _textos_provisionales.clear()
        _buffer_idioma = np.array([], dtype=np.int16)
        _buffer_vad = np.array([], dtype=np.int16)
        limpiar_audio_recuperacion()
        for rec in _reconocedores.values():
            if rec is not None:
                rec.reset()
        if _vad_silero is not None:
            _vad_silero.reset()
        _monitor_reiniciar()
        mostrar_parcial("")

def pausar_audio():
    global _audio_pausado, _fuente_audio_pausa, _aviso_pausa_audio, _audio_reinicio_pendiente
    if _audio_pausado:
        return
    with _audio_pausa_lock:
        _audio_pausado = True
    _fuente_audio_pausa = dict(_fuente_audio_actual) if _fuente_audio_actual else None
    _aviso_pausa_audio = ""
    stream = stream_actual.get("stream")
    try:
        if stream is not None:
            if stream.is_active():
                stream.stop_stream()
            if stream.is_active():
                raise RuntimeError("El stream sigue activo")
    except Exception:
        _aviso_pausa_audio = "Procesamiento pausado; detención WASAPI no confirmada"
        log.exception("[PAUSA] No se pudo confirmar la detención de WASAPI")
    descartados = _vaciar_cola_pausa()
    try:
        _finalizar_turno_pausa()
    except Exception:
        _audio_reinicio_pendiente = True
        log.exception("[PAUSA] Error finalizando intervención previa")
    _actualizar_ui_pausa()
    log.info("[PAUSA] Audio pendiente descartado: %d bloques", descartados)

def reanudar_audio():
    global _audio_pausado, _aviso_pausa_audio, _fuente_audio_pausa, _audio_reinicio_pendiente
    if not _audio_pausado:
        return
    fuente = _resolver_fuente_pausa()
    if fuente is None:
        _aviso_pausa_audio = "Pausa: selecciona una fuente disponible"
        _actualizar_ui_pausa()
        return
    stream = stream_actual.get("stream")
    try:
        _vaciar_cola_pausa()
        if _audio_reinicio_pendiente:
            preparar_reconocedores(fuente["sr"])
            if _vad_silero is not None:
                _vad_silero.reset()
            _audio_reinicio_pendiente = False
        if stream is not None and _identidad_fuente(fuente) == _identidad_fuente(_fuente_audio_actual):
            if not stream.is_active():
                try:
                    stream.start_stream()
                    if not stream.is_active():
                        raise RuntimeError("El stream no se activó")
                except Exception:
                    if stream.is_active():
                        raise
                    log.warning("[PAUSA] No se pudo reutilizar el stream; reabriendo")
                    abrir_stream(fuente, reanudar=True)
                    stream = stream_actual.get("stream")
        else:
            abrir_stream(fuente, reanudar=True)
            stream = stream_actual.get("stream")
        if stream is None or not stream.is_active():
            raise RuntimeError("WASAPI no está activo")
        stream_actual["ultimo_bloque"] = time.time()
        _monitor_reiniciar()
        with _audio_pausa_lock:
            _audio_pausado = False
    except Exception:
        _aviso_pausa_audio = "Pausa: no se pudo reanudar WASAPI; vuelve a intentar"
        log.exception("[PAUSA] Error reanudando captación")
        try:
            stream = stream_actual.get("stream")
            if stream is not None and stream.is_active():
                stream.stop_stream()
            if stream is not None and stream.is_active():
                raise RuntimeError("El stream sigue activo")
        except Exception:
            _aviso_pausa_audio = "Procesamiento pausado; detención WASAPI no confirmada"
            log.exception("[PAUSA] No se pudo confirmar la detención tras fallo")
        _actualizar_ui_pausa()
        return
    _aviso_pausa_audio = ""
    _fuente_audio_pausa = None
    _actualizar_ui_pausa()
    label_estado.configure(text=f"✅ {fuente['nombre']} @ {fuente['sr']} Hz")
    log.info("[PAUSA] Captación reanudada")

def alternar_pausa_audio(event=None):
    if _audio_pausado:
        reanudar_audio()
    else:
        pausar_audio()
    return "break"

# ---------------------------------------------------------------------------
# Tarjetas
# ---------------------------------------------------------------------------

def _etiqueta_y_prefijo(idioma):
    if idioma == "INGLÉS":
        return "ingles", "Rep: "
    return "español", "Lep: "

def _sufijo_traduccion(idioma_origen):
    return "ES" if idioma_origen == "INGLÉS" else "EN"

def _dibujar_contenido_entrada(entrada, posicion):
    tarjeta = ("tarjeta_ingles"
        if entrada["idioma_origen"] == "INGLÉS"
        else "tarjeta_español")

    texto.insert(posicion,
        entrada["original"],
        (entrada["etiqueta"], tarjeta))

    if entrada.get("traduccion"):
        texto.insert(posicion, "\n", (tarjeta,))

        texto.insert(posicion,
            entrada["traduccion"],
            ("traduccion", tarjeta))

class TarjetaIntervencion(tk.Frame):
    def __init__(self, parent, entrada):
        super().__init__(parent, bd=0, highlightthickness=0)
        self.barra = tk.Frame(self, width=4, bd=0)
        self.barra.pack(side="left", fill="y")
        self.cuerpo = tk.Frame(self, bd=0)
        self.cuerpo.pack(side="left", fill="both", expand=True)
        self.cuerpo.grid_columnconfigure(0, weight=1)
        self.cabecera = tk.Label(self.cuerpo, anchor="w", bd=0)
        self.cabecera.grid(row=0, column=0, sticky="ew", padx=12, pady=(8, 3))
        self.original = tk.Text(self.cuerpo, wrap="word", width=1, height=1, bd=0, highlightthickness=0, padx=0, pady=0, cursor="arrow", takefocus=False, exportselection=False)
        self._hover = HoverLexico(ventana, self.original)
        self._ajuste_original = None
        self._ancho_original = None
        self._firma_original = None
        self.original.bind("<Configure>", self._programar_altura, add="+")
        self.original.bind("<Destroy>", self._cancelar_altura, add="+")
        self.original.grid(row=1, column=0, sticky="ew", padx=12, pady=(0, 8))
        self.separador = tk.Frame(self.cuerpo, height=1, bd=0)
        self.traduccion = tk.Label(self.cuerpo, anchor="w", justify="left", bd=0)
        self.actualizar(entrada)
        self.ajustar_ancho(max(100, texto.winfo_width() - 48))
        for w in (self, self.barra, self.cuerpo, self.cabecera, self.original, self.separador, self.traduccion):
            w.bind("<MouseWheel>", self._rueda)
            w.bind("<Button-4>", self._rueda)
            w.bind("<Button-5>", self._rueda)

    def _rueda(self, event):
        return _rueda_texto(event)

    def ajustar_ancho(self, ancho):
        self.cuerpo.grid_columnconfigure(0, minsize=max(80, ancho-4))
        for w in (self.cabecera, self.traduccion):
            w.configure(wraplength=max(50, ancho-32))
        self._programar_altura()

    def _cancelar_altura(self, event=None):
        if self._ajuste_original is not None:
            self.after_cancel(self._ajuste_original)
            self._ajuste_original = None

    def _programar_altura(self, event=None):
        if event is not None:
            if event.width == self._ancho_original: return
            self._ancho_original = event.width
        if self._ajuste_original is None:
            self._ajuste_original = self.after(16, self._ajustar_altura_original)

    def _ajustar_altura_original(self):
        self._ajuste_original = None
        if not self.original.winfo_exists():
            return

        ancho_px = self.original.winfo_width()
        if ancho_px <= 1:
            self._ajuste_original = self.after(16, self._ajustar_altura_original)
            return

        self.original.update_idletasks()
        n = self.original.count("1.0", "end-1c", "displaylines")
        lineas = n[0] if isinstance(n, tuple) else (n or 0)
        alto = max(1, lineas + 1)

        if int(self.original.cget("height")) != alto:
            self.original.configure(height=alto)

    def actualizar(self, entrada):
        en = entrada["idioma_origen"] == "INGLÉS"
        tag = "ingles" if en else "español"
        acento = texto.tag_cget(tag, "foreground") or ("#a5d7f2" if en else "#f2b27a")
        base = texto.cget("background")
        def mezclar(proporcion):
            a, b = texto.winfo_rgb(base), texto.winfo_rgb(acento)
            return "#{:02x}{:02x}{:02x}".format(*(round((x*(1-proporcion)+y*proporcion)/257) for x,y in zip(a,b)))
        fondo = mezclar(0.10)
        self.configure(bg=fondo)
        self.cuerpo.configure(bg=fondo)
        self.barra.configure(bg=acento)
        self.separador.configure(bg=mezclar(0.28))
        fuente = _config_visual["fuente_dislexia"] if _config_visual["modo_dislexia"] else _config_visual["fuente_texto"]
        tam = _config_visual["tamaño_texto"]
        tdah = _config_visual["modo_tdah"]
        self.cabecera.configure(text="REP · EN" if en else "LEP · ES",
                                bg=fondo,
                                fg=acento,
                                font=(fuente,max(8,tam-2),"bold"))
        original = entrada["original"]
        prefijo = "Rep: " if en else "Lep: "
        if original.startswith(prefijo): original = original[len(prefijo):]
        firma = (original, fondo, acento, fuente, tam, tdah)
        if firma != self._firma_original:
            self._hover.limpiar()
            self.original.configure(state="normal", bg=fondo, fg=acento,
                                    font=(fuente,tam,"bold" if tdah else "normal"),
                                    pady=4 if tdah else 0)
            self.original.delete("1.0", "end")
            self.original.insert("1.0", original)
            self._hover.aplicar("1.0", original, _resultados_lexicos(entrada),
                                 CODIGO_ARGOS[entrada["idioma_origen"]], (fuente,tam), "lex_")
            self.original.configure(state="disabled")
            self._firma_original = firma
            self._programar_altura()
        trad = entrada.get("traduccion")
        if trad:
            self.traduccion.configure(text=trad.strip(),
                                      bg=fondo,
                                      fg=texto.tag_cget("traduccion","foreground") or "#999999",
                                      font=(fuente,tam,"normal" if tdah else "italic"),
                                      pady=4 if tdah else 0)
            if not self.separador.winfo_manager():
                self.separador.grid(row=2,
                                    column=0,
                                    sticky="ew",
                                    padx=12,
                                    pady=(0,6))
                self.traduccion.grid(row=3,
                                     column=0,
                                     sticky="ew",
                                     padx=12,
                                     pady=(0,10))
        else:
            self.separador.grid_remove()
            self.traduccion.grid_remove()

def _ajustar_tarjetas(event=None):
    global _job_ancho_tarjetas
    if _job_ancho_tarjetas is not None:
        texto.after_cancel(_job_ancho_tarjetas)
    _job_ancho_tarjetas = texto.after(80, _aplicar_ancho_tarjetas)


def _aplicar_ancho_tarjetas():
    global _job_ancho_tarjetas, _ancho_tarjetas
    _job_ancho_tarjetas = None
    ancho = max(100, texto.winfo_width()-48)
    if ancho == _ancho_tarjetas: return
    _ancho_tarjetas = ancho
    for tarjeta in _tarjetas_visuales.values():
        tarjeta.ajustar_ancho(ancho)

def _entrada_vigente(entrada):
    return entrada.get("vigente", True) and entrada["generacion"] == _generacion_conversacion

def _insertar_entrada_visual(entrada):
    identificador = id(entrada)
    inicio = f"entrada_{identificador}_inicio"
    fin = f"entrada_{identificador}_fin"
    entrada["marca_inicio"] = inicio
    entrada["marca_fin"] = fin
    texto.mark_set(inicio, "end-1c")
    texto.mark_gravity(inicio, tk.LEFT)
    texto.mark_set(fin, inicio)
    texto.mark_gravity(fin, tk.RIGHT)
    if _config_visual.get("modo_tarjetas", True):
        tarjeta = TarjetaIntervencion(texto, entrada)
        _tarjetas_visuales[identificador] = tarjeta
        texto.window_create(fin,
                            window=tarjeta,
                            padx=0,
                            pady=2)
    else:
        texto.insert(fin, entrada["original"],
                     (entrada["etiqueta"],))
        if entrada.get("traduccion"):
            texto.insert(fin, "\n", ())
            texto.insert(fin, entrada["traduccion"],
                         ("traduccion",))
    texto.mark_gravity(fin, tk.LEFT)
    if not _config_visual.get("modo_tarjetas", True): _aplicar_lexico_plano(entrada)
    texto.insert("end-1c", "\n\n", ())

# ---------------------------------------------------------------------------
# Trituradora
# ---------------------------------------------------------------------------

def _destruir_entrada_antigua():
    entrada = historial.pop(0)
    entrada["vigente"] = False
    _cancelar_lexico(entrada)
    if _hover_texto is not None: _hover_texto.limpiar(f'lex_{id(entrada)}_')
    tarea = _tareas_por_entrada.pop(id(entrada), None)
    if tarea is not None:
        tarea.cancel()
        _tareas_postprocesamiento.discard(tarea)
    inicio = entrada.get("marca_inicio")
    fin = entrada.get("marca_fin")
    siguiente = historial[0].get("marca_inicio") if historial else "parcial_inicio"
    texto.config(state="normal")
    try:
        if inicio and siguiente:
            texto.delete(inicio, siguiente)
        for marca in (inicio, fin):
            if marca: texto.mark_unset(marca)
        tarjeta = _tarjetas_visuales.pop(id(entrada), None)
        if tarjeta is not None and tarjeta.winfo_exists(): tarjeta.destroy()
    finally:
        texto.config(state="disabled")
    entrada["original"] = entrada["contenido_crudo"] = ""
    entrada["traduccion"] = None

def _limitar_historial():
    global _intervenciones_trituradas
    if not _config_visual.get("trituradora_automatica", True):
        return

    try:
        limite = max(1, min(200, int(_config_visual.get("limite_intervenciones", 50))))
    except (ValueError, TypeError):
        limite = 50
    eliminadas = 0

    while len(historial) > limite:
        _destruir_entrada_antigua()
        eliminadas += 1
        _intervenciones_trituradas += 1

    if eliminadas:
        log.debug("[TRITURADORA] Automaticas: %d | Historial: %d",
            eliminadas,
            len(historial))

# ---------------------------------------------------------------------------
# Renderizado de texto
# ---------------------------------------------------------------------------

def _renderizar_todo():
    if _hover_texto is not None: _hover_texto.limpiar()
    texto.config(state="normal")
    for marca in texto.mark_names():
        if marca.startswith("entrada_"):
            texto.mark_unset(marca)

    for tarjeta in _tarjetas_visuales.values():
        if tarjeta.winfo_exists(): tarjeta.destroy()
    _tarjetas_visuales.clear()
    texto.delete("1.0", "end-1c")
    for entrada in historial:
        _insertar_entrada_visual(entrada)

    texto.mark_set("parcial_inicio", "end-1c")
    texto.mark_gravity("parcial_inicio", tk.LEFT)

    texto.config(state="disabled")
    _solicitar_autoscroll()
    actualizar_bienvenida()

def mostrar_parcial(contenido):
    texto.config(state="normal")
    texto.delete("parcial_inicio", "end-1c")
    if contenido:
        caracter_anterior = texto.get("parcial_inicio-1c",
                                      "parcial_inicio")
        if caracter_anterior != "\n" and texto.index("parcial_inicio") != "1.0":
            texto.insert("parcial_inicio", "\n")
            texto.mark_set("parcial_inicio", "end-1c")
        _, prefijo = _etiqueta_y_prefijo(IDIOMA)
        texto.insert("end",
                     f"{prefijo}{contenido}…",
                     "parcial")
    texto.config(state="disabled")
    _solicitar_autoscroll()
    actualizar_bienvenida()

def actualizar_texto_parcial():
    if _ultimo_parcial:
        contenido = _ultimo_parcial.strip()
    else:
        partes = []
        if _buffer_frase:
            partes.append(_buffer_frase)
        if _turno_en_validacion:
            partes.extend(_textos_provisionales)
        contenido = " ".join(partes).strip()

    mostrar_parcial(contenido)

def confirmar_turno_provisional():
    global _turno_en_validacion, _ultimo_parcial
    _turno_en_validacion = False

    for contenido in _textos_provisionales:
        _confirmar_con_buffer(contenido)
    _textos_provisionales.clear()

    rec = _reconocedores.get(IDIOMA)
    if rec is not None:
        texto_final = rec.finalizar()
        _monitor_resultado_final()
        if texto_final and not es_alucinacion(texto_final):
            _confirmar_con_buffer(texto_final)
        rec.reset()

    _ultimo_parcial = ""
    limpiar_audio_recuperacion()
    _flush_buffer(forzar=True)
    actualizar_texto_parcial()

def mostrar_final(contenido):
    ocultar_bienvenida()

    _, prefijo = _etiqueta_y_prefijo(IDIOMA)
    etiqueta_orig = "ingles" if IDIOMA == "INGLÉS" else "español"

    entrada = {"original": prefijo + contenido,
        "etiqueta": etiqueta_orig,
        "traduccion": None,
        "idioma_origen": IDIOMA,
        "contenido_crudo": contenido,
        "generacion": _generacion_conversacion, "lexico_t_final": time.perf_counter(),}

    historial.append(entrada)

    texto.config(state="normal")
    texto.delete("parcial_inicio", "end-1c")

    _insertar_entrada_visual(entrada)

    texto.mark_set("parcial_inicio", "end-1c")
    texto.mark_gravity("parcial_inicio", tk.LEFT)

    texto.config(state="disabled")
    _solicitar_autoscroll()

    _tareas_postprocesamiento.difference_update([t for t in _tareas_postprocesamiento if t.done()])

    tarea = _executor.submit(_procesar_entrada, entrada)
    _tareas_postprocesamiento.add(tarea)
    _tareas_por_entrada[id(entrada)] = tarea
    _limitar_historial()
    
def _procesar_entrada(entrada):
    if not _entrada_vigente(entrada):
        return

    try:
        contenido = entrada["contenido_crudo"]
        idioma_origen = entrada["idioma_origen"]

        texto_puntuado = contenido
        if not _entrada_vigente(entrada):
            return

        cola_ui.put(("lexico_iniciar", entrada, texto_puntuado))
        trad = traducir(texto_puntuado, idioma_origen)
        if not _entrada_vigente(entrada):
            return

    except Exception:
        log.error("Error durante el procesamiento de entrada.")
        return

    cola_ui.put(("aplicar_resultado",
        entrada,
        texto_puntuado,
        trad))

def _actualizar_entrada_visual(entrada):
    tarjeta = _tarjetas_visuales.get(id(entrada))
    if tarjeta is not None:
        if tarjeta.winfo_exists():
            tarjeta.actualizar(entrada)
            _solicitar_autoscroll()
        return
    inicio = entrada.get("marca_inicio")
    fin = entrada.get("marca_fin")
    if not inicio or not fin: return
    marcas = texto.mark_names()
    if inicio not in marcas or fin not in marcas: return
    if _hover_texto is not None: _hover_texto.limpiar(f'lex_{id(entrada)}_')
    texto.config(state="normal")
    try:
        texto.delete(inicio, fin)
        texto.mark_gravity(fin, tk.RIGHT)
        texto.insert(fin, entrada["original"], (entrada["etiqueta"],))
        if entrada.get("traduccion"):
            texto.insert(fin, "\n", ())
            texto.insert(fin, entrada["traduccion"], ("traduccion",))
    finally:
        texto.mark_gravity(fin, tk.LEFT)
        texto.config(state="disabled")
    _aplicar_lexico_plano(entrada)
    _solicitar_autoscroll()

def _aplicar_resultado(entrada, texto_puntuado, trad):
    _tareas_por_entrada.pop(id(entrada), None)
    if not _entrada_vigente(entrada):
        return

    _, prefijo = _etiqueta_y_prefijo(entrada["idioma_origen"])

    if entrada["original"] != prefijo + texto_puntuado:
        _cancelar_lexico(entrada)
        entrada["original"] = prefijo + texto_puntuado
        _solicitar_lexico(entrada, texto_puntuado)

    if trad:
        sufijo = _sufijo_traduccion(entrada["idioma_origen"])
        entrada["traduccion"] = f"{' ' * 5}{sufijo}: {trad}"

    _actualizar_entrada_visual(entrada)

# ---------------------------------------------------------------------------
# Buffering y cola
# ---------------------------------------------------------------------------

def _confirmar_con_buffer(texto_nuevo):
    global _buffer_frase, _ultimo_flush, _idioma_buffer
    if _idioma_buffer is not None and _idioma_buffer != IDIOMA:
        _flush_buffer(forzar=True)
    _idioma_buffer = IDIOMA
    if _buffer_frase:
        _buffer_frase = (_buffer_frase + " " + texto_nuevo).strip()
    else:
        _buffer_frase = texto_nuevo.strip()
    _ultimo_flush = time.time()
    palabras = _buffer_frase.split()
    tiene_punto = any(_buffer_frase.rstrip().endswith(p) for p in ".?!")
    if len(palabras) >= MIN_PALABRAS_CONFIRMAR or tiene_punto:
        contenido = _buffer_frase
        _buffer_frase = ""
        mostrar_final(contenido)
    else:
        mostrar_parcial(_buffer_frase)

def _flush_buffer(forzar=False):
    global _buffer_frase, _ultimo_flush
    if not _buffer_frase:
        return
    if not forzar and (time.time() - _ultimo_flush) < TIMEOUT_FLUSH_SEG:
        return
    contenido = _buffer_frase
    _buffer_frase = ""
    _ultimo_flush = time.time()
    if contenido.strip():
        mostrar_final(contenido)

def revisar_buffer():
    try:
        _flush_buffer(forzar=False)
    except Exception as e:
        log.exception("Error en revisar_buffer: %s", e)
    finally:
        ventana.after(TICK_BUFFER_MS, revisar_buffer)

def es_alucinacion(texto_final, resultado_json=None):
    if not texto_final:
        return True

    palabras = texto_final.split()

    if len(palabras) == 1 and palabras[0].lower() in PALABRAS_VACIAS:
        log.info("[FILTRO] Descartado por palabra aislada.")
        return True

    return False

# ---------------------------------------------------------------------------
# Dispositivos de audio
# ---------------------------------------------------------------------------

def _aplicar_dispositivos(dispositivos):
    global _dispositivos_cache, _primera_carga
    _dispositivos_cache = dispositivos

    etiquetas = []
    for d in dispositivos:
        marca = " ⭐" if d["es_defecto"] else ""
        etiquetas.append(f"🔊 [{d['indice']:3d}] {d['nombre']}{marca}  ({d['sr']} Hz, {d['canales']} canales)")
    combo_fuente["values"] = etiquetas

    if _audio_pausado:
        global _fuente_audio_pausa
        if _primera_carga and dispositivos and _fuente_audio_pausa is None:
            _fuente_audio_pausa = dict(dispositivos[0])
        if dispositivos:
            _primera_carga = False
        fuente = _resolver_fuente_pausa()
        if fuente is not None:
            combo_fuente.current(dispositivos.index(fuente))
        else:
            combo_fuente.set("")
        _actualizar_ui_pausa()
        return

    if not dispositivos:
        label_estado.config(text="❌ No se encontraron dispositivos de audio (WASAPI).")
        return

    if _primera_carga:
        _primera_carga = False
        mejor = dispositivos[0]
        combo_fuente.current(0)
        label_estado.config(text=f"✅ {mejor['nombre']} @ {mejor['sr']} Hz")
        try:
            abrir_stream(mejor)
        except Exception as e:
            log.error("Error abriendo stream inicial: %s", e)
            label_estado.config(text=f"❌ Error: {e}")
    else:
        label_estado.config(text=f"🔄 Lista actualizada ({len(dispositivos)} dispositivos).")

def refrescar_lista_dispositivos():
    if not _audio_pausado:
        label_estado.config(text="⏳ Buscando dispositivos de audio... (Espere un segundo)")
    ventana.update()

    def tarea():
        try:
            dispositivos = listar_loopbacks_disponibles()
        except Exception as e:
            log.exception("Error escaneando: %s", e)
            dispositivos = []
        ventana.after(0, lambda: _aplicar_dispositivos(dispositivos))

    threading.Thread(target=tarea, daemon=True).start()

def al_cambiar_fuente(event=None):
    sel = combo_fuente.current()
    if sel < 0 or sel >= len(_dispositivos_cache):
        return
    d = _dispositivos_cache[sel]
    if _audio_pausado:
        global _fuente_audio_pausa, _aviso_pausa_audio
        _fuente_audio_pausa = dict(d)
        if _aviso_pausa_audio.startswith("Pausa:"):
            _aviso_pausa_audio = ""
        _actualizar_ui_pausa()
        return
    try:
        abrir_stream(d)
        label_estado.config(text=f"✅ {d['nombre']} @ {d['sr']} Hz")
    except Exception as e:
        log.error("Error cambiando de fuente: %s", e)
        label_estado.config(text=f"❌ Error: {e}")

# ---------------------------------------------------------------------------
# Control de idiomas automático
# ---------------------------------------------------------------------------

def cambiar_idioma(event):
    global IDIOMA, _ultimo_parcial
    _monitor_reiniciar()
    texto_pendiente = flush_reconocedor_actual()
    _flush_buffer(forzar=True)

    rec_actual = _reconocedores.get(IDIOMA)
    if rec_actual is not None:
        rec_actual.reset()          

    if texto_pendiente:
        _confirmar_con_buffer(texto_pendiente)
        _flush_buffer(forzar=True)
    _ultimo_parcial = ""

    if IDIOMA == "INGLÉS":
        IDIOMA = "ESPAÑOL"
    else:
        IDIOMA = "INGLÉS"
    _actualizar_titulo_audio()

    texto.config(state="normal")
    texto.delete("parcial_inicio", "end-1c")
    texto.config(state="disabled")

def _ruta_asset(relativa):
    ruta_externa = os.path.join(CARPETA_PROGRAMA, relativa)
    if os.path.exists(ruta_externa):
        return ruta_externa
    if getattr(sys, "frozen", False):
        ruta_bundle = os.path.join(sys._MEIPASS, relativa)
        if os.path.exists(ruta_bundle):
            return ruta_bundle
    return ruta_externa

def _cargar_vad():
    global _vad_silero
    ruta = _ruta_asset("assets/voice recon models/silero_vad.onnx")
    if not os.path.exists(ruta):
        log.warning("Silero VAD no encontrado: %s", ruta)
        return
    try:
        _vad_silero = SileroVAD(ruta)
        log.info("Silero VAD cargado")
    except Exception as e:
        log.error("Error cargando Silero VAD: %s", e)
        _vad_silero = None

def _cargar_voxlingua():
    global _sesion_voxlingua, _mapa_idiomas
    if _sesion_voxlingua is not None:
        return
    ruta_modelo = _ruta_asset(os.path.join("assets", "voice recon models", "voxlingua107.onnx"))
    ruta_labels = _ruta_asset(os.path.join("assets", "voice recon models", "lang_map.json"))
    if not os.path.exists(ruta_modelo):
        log.warning("Modelo VoxLingua107 no encontrado: %s", ruta_modelo)
        return
    try:
        opts = ort.SessionOptions()

        opts.intra_op_num_threads = HILOS_VOXLINGUA_ONNX
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        _sesion_voxlingua = ort.InferenceSession(ruta_modelo, sess_options=opts, providers=["CPUExecutionProvider"])
        if os.path.exists(ruta_labels):
            with open(ruta_labels, "r", encoding="utf-8") as f:
                _mapa_idiomas = json.load(f)
        else:
            log.warning("Labels de VoxLingua107 no encontrados: %s", ruta_labels)
        log.info("VoxLingua107 cargado (%d idiomas)", len(_mapa_idiomas))
    except Exception as e:
        log.error("Error cargando VoxLingua107: %s", e)
        _sesion_voxlingua = None

def _clasificar_idioma(audio_np):
    if _sesion_voxlingua is None:
        _cargar_voxlingua()
        if _sesion_voxlingua is None:
            return None, 0.0

    try:
        if audio_np.dtype != np.float32:
            audio_float = audio_np.astype(np.float32) / 32768.0
        else:
            audio_float = audio_np

        input_name = _sesion_voxlingua.get_inputs()[0].name

        salida = _sesion_voxlingua.run(None,
            {input_name: audio_float.reshape(1, -1)})[0]

        logits = salida[0]
        logits_estables = logits - np.max(logits)
        exp_logits = np.exp(logits_estables)
        probabilidades = exp_logits / np.sum(exp_logits)

        indice = int(np.argmax(logits))
        confianza = float(probabilidades[indice])

        entrada = _mapa_idiomas.get(str(indice),
            _mapa_idiomas.get(indice, {}))

        if isinstance(entrada, dict):
            idioma = entrada.get("iso", "unknown")
        else:
            idioma = entrada

        try:
            puntuaciones = {}

            for idx, info in _mapa_idiomas.items():
                codigo = (info.get("iso", "unknown")
                    if isinstance(info, dict)
                    else info)

                if codigo in ("en", "es"):
                    puntuaciones[codigo] = float(
                        probabilidades[int(idx)])

            if "en" not in puntuaciones or "es" not in puntuaciones:
                log.warning("[AUTOID DIAG] Mapa EN/ES incompleto.")
                return idioma, confianza_final

            p_en = puntuaciones["en"]
            p_es = puntuaciones["es"]

            conjunta = p_en + p_es
            preferido = "en" if p_en >= p_es else "es"

            relativa = (max(p_en, p_es) / conjunta
                if conjunta > 0 else 0.0)

            log.info("[AUTOID DIAG] Top1: %s=%.4f | "
                "EN=%.4f | ES=%.4f | "
                "Preferencia: %s=%.4f | "
                "Conjunta EN/ES=%.4f",
                idioma, confianza,
                p_en, p_es,
                preferido, relativa,
                conjunta)

            if (idioma in ("en", "es")
                    and relativa >= VL_CONFIANZA_RELATIVA
                    and conjunta >= VL_CONFIANZA_CONJUNTA):
                confianza_final = max(confianza, relativa)
                log.info("[AUTOID] ACEPTADO DIRECTO | %s", idioma)
                return idioma, confianza
            
            if (relativa >= VL_CONFIANZA_RELATIVA
                    and conjunta >= VL_CONFIANZA_CONJUNTA):
                log.info("[AUTOID] ACEPTADO BINARIO | Top1: %s=%.4f | Seleccionado: %s",
                         idioma, confianza, preferido)
                return preferido, relativa

            if relativa >= 0.98 and conjunta >= 0.001:
                log.info("[AUTOID] ACEPTADO POR DOMINANCIA RELATIVA | Top1: %s=%.4f | Seleccionado: %s (rel=%.4f)",
                         idioma, confianza, preferido, relativa)
                return preferido, relativa

            log.info("[AUTOID] RECHAZADO | Evidencia EN/ES insuficiente.")

        except Exception as e:
            log.warning("[AUTOID DIAG] Error: %s", e)

        return idioma, confianza

    except Exception as e:
        log.warning("Error clasificando idioma: %s", e)
        return None, 0.0
    
def _tarea_clasificar_idioma(audio_np, generacion):
    try:
        inicio = time.perf_counter()
        idioma, confianza = _clasificar_idioma(audio_np)
        duracion = (time.perf_counter() - inicio) * 1000

        log.info("VoxLingua: idioma=%s | confianza=%.2f | inferencia=%.1f ms",
                 idioma,
                 confianza,
                 duracion)

        cola_ui.put(("resultado_clasificacion",
            idioma,
            confianza,
            generacion))

    except Exception:
        log.exception("Error en VoxLingua")

        cola_ui.put(("resultado_clasificacion",
            None,
            0.0,
            generacion))

def _cambiar_idioma_por_clasificador(idioma_detectado):
    global IDIOMA
    nuevo = "INGLÉS" if idioma_detectado == "en" else "ESPAÑOL"
    if nuevo == IDIOMA:
        return
    cambiar_idioma(None)

def gestionar_resultado_clasificacion(idioma, confianza):
    if idioma not in ("en", "es"):
        return
    if confianza < VL_CONFIANZA_MINIMA:
        return
    nuevo_idioma = ("INGLÉS" if idioma == "en" else "ESPAÑOL")

    if nuevo_idioma == IDIOMA:
        if _turno_en_validacion:
            confirmar_turno_provisional()
    else:
        corregir_idioma_automatico(nuevo_idioma)

def corregir_idioma_automatico(nuevo_idioma):
    global IDIOMA, _ultimo_parcial
    global _turno_en_validacion
    global _buffer_idioma
    global _generacion_clasificador

    rec_nuevo = _reconocedores.get(nuevo_idioma)
    if rec_nuevo is None:
        return

    log.info("Corrección automática: %s ➡ %s", IDIOMA, nuevo_idioma)
    _generacion_clasificador += 1

    rec_anterior = _reconocedores.get(IDIOMA)
    if rec_anterior is not None:
        rec_anterior.reset()

    _textos_provisionales.clear()
    _ultimo_parcial = ""
    mostrar_parcial("")

    IDIOMA = nuevo_idioma
    _actualizar_titulo_audio()
    _monitor_final_invalidar()
    rec_nuevo.reset()

    bloques_recuperados = list(_buffer_recuperacion)
    limpiar_audio_recuperacion()
    _turno_en_validacion = False
    _buffer_idioma = np.array([], dtype=np.int16)

    for bloque_bytes in bloques_recuperados:
        audio_rec_16k = np.frombuffer(bloque_bytes, dtype=np.int16)
        procesar_bloque_kroko(rec_nuevo, audio_rec_16k)

# ---------------------------------------------------------------------------
# Control de consumo de RAM + Logging
# ---------------------------------------------------------------------------

def liberar_memoria():
    antes = _proceso_perfil.memory_info()
    inicio = time.perf_counter()

    objetos_liberados = gc.collect(2)

    duracion = time.perf_counter() - inicio
    despues = _proceso_perfil.memory_info()

    rss_liberada = (antes.rss - despues.rss) / (1024 ** 2)
    privada_liberada = (antes.vms - despues.vms) / (1024 ** 2)

    log.info("[GC] Objetos recolectados: %d | "
        "RSS recuperada: %.2f MiB | "
        "Privada recuperada: %.2f MiB | "
        "Duracion: %.3f s",
        objetos_liberados,
        rss_liberada,
        privada_liberada,
        duracion)
        
def renovar_reconocedores_f2(motivo="F2"):
    exitos = 0
    inicio = time.perf_counter()
    antes = _proceso_perfil.memory_info()
    cola_antes = audio_queue.qsize()
    recibidos_antes = _audio_recibidos
    descartados_antes = _audio_descartados
    mib = 1024 ** 2
    log.info("[KROKO-MEM] %s inicio | RSS: %.2f MiB | Privada: %.2f MiB | Cola: %d",
             motivo, antes.rss / mib, antes.vms / mib, cola_antes)
    for idioma, modelo_dir in RUTAS_MODELOS.items():
        if not os.path.isdir(modelo_dir):
            log.warning("[KROKO-MEM] Modelo no encontrado para %s: %s", idioma, modelo_dir)
            continue
        t0 = time.perf_counter()
        try:
            nuevo = MotorKroko(modelo_dir, num_threads=HILOS_PROCESAMIENTO)
        except Exception:
            log.exception("[KROKO-MEM] Error creando %s; se conserva el anterior", idioma)
            anterior = _reconocedores.get(idioma)
            if motivo == "F2" and anterior is not None:
                anterior.reset()
            continue
        t1 = time.perf_counter()
        previo = _proceso_perfil.memory_info()
        _reconocedores[idioma] = nuevo
        del nuevo
        exitos += 1
        t2 = time.perf_counter()
        posterior = _proceso_perfil.memory_info()
        log.info("[KROKO-MEM] %s | Creacion: %.3f s | Sustitucion: %.3f s | "
                 "RSS antes/despues de sustituir: %.2f -> %.2f MiB | "
                 "Privada antes/despues de sustituir: %.2f -> %.2f MiB",
                 idioma, t1-t0, t2-t1, previo.rss/mib, posterior.rss/mib,
                 previo.vms/mib, posterior.vms/mib)
    despues = _proceso_perfil.memory_info()
    log.info("[KROKO-MEM] %s fin | RSS: %.2f -> %.2f MiB | Privada: %.2f -> %.2f MiB | "
             "Duracion: %.3f s | Cola: %d -> %d | Recibidos durante: %d | Descartados durante: %d",
             motivo, antes.rss/mib, despues.rss/mib, antes.vms/mib, despues.vms/mib,
             time.perf_counter()-inicio, cola_antes, audio_queue.qsize(),
             _audio_recibidos-recibidos_antes, _audio_descartados-descartados_antes)
    return exitos

# ---------------------------------------------------------------------------
# Comportamiento shortcuts
# ---------------------------------------------------------------------------

# --- F2 ---

def limpiar_conversacion(event=None):
    global _autoscroll_activo
    _autoscroll_activo = True
    global historial, _buffer_frase, _ultimo_parcial
    global _idioma_buffer, _ultimo_flush
    global _buffer_idioma, _buffer_vad
    global _generacion_clasificador
    global _turno_en_validacion, _en_intervencion
    global _muestras_silencio, _ultimo_intento_clasificar
    global _generacion_conversacion

    _generacion_clasificador += 1
    _generacion_conversacion += 1
    for tarea in _tareas_postprocesamiento:
        tarea.cancel()

    for entrada in historial:
        _cancelar_lexico(entrada)
        entrada["vigente"] = False
        entrada["original"] = ""
        entrada["contenido_crudo"] = ""
        entrada["traduccion"] = None

    _tareas_postprocesamiento.clear()
    _tareas_por_entrada.clear()

    historial.clear()
    _buffer_frase = ""
    _ultimo_parcial = ""
    _idioma_buffer = None
    _ultimo_flush = time.time()

    _turno_en_validacion = False
    _en_intervencion = False
    _muestras_silencio = 0
    _ultimo_intento_clasificar = 0.0
    _textos_provisionales.clear()

    _buffer_idioma = np.array([], dtype=np.int16)
    _buffer_vad = np.array([], dtype=np.int16)
    limpiar_audio_recuperacion()

    while True:
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break

    if _vad_silero is not None:
        _vad_silero.reset()

    for rec in _reconocedores.values():
        if rec is not None:
            rec.reset()

    _monitor_reiniciar()

    for traductor in _traducciones.values():
        while isinstance(traductor,
                         argostranslate.translate.CachedTranslation):
            traductor.cache.clear()
            traductor = traductor.underlying
    for tarjeta in _tarjetas_visuales.values():
        tarjeta._cancelar_altura()

    _renderizar_todo()

    log.info("[TRITURADORA]: Conversacion %d | Historial: %d | "
             "Audio pendiente: %d | Audio recuperacion: %d bytes | "
             "Buffer idioma: %d | Textos provisionales: %d",
             _generacion_conversacion,
             len(historial),
             audio_queue.qsize(),
             _bytes_recuperacion,
             len(_buffer_idioma),
             len(_textos_provisionales))
# --- F6 ---

def alternar_traduccion_teclado(event=None):
    var_traduccion.set(not var_traduccion.get())
    alternar_traduccion()

# ---------------------------------------------------------------------------
# Recuperación de audio
# ---------------------------------------------------------------------------

def guardar_audio_recuperacion(audio_16k):
    global _bytes_recuperacion
    bloque_bytes = audio_16k.tobytes()
    _buffer_recuperacion.append(bloque_bytes)
    _bytes_recuperacion += len(bloque_bytes)

    max_bytes = int(16000 * 2 * BUFFER_RECUPERACION_SEG)
    while _bytes_recuperacion > max_bytes and _buffer_recuperacion:
        bloque = _buffer_recuperacion.popleft()
        _bytes_recuperacion -= len(bloque)

def limpiar_audio_recuperacion():
    global _bytes_recuperacion
    _buffer_recuperacion.clear()
    _bytes_recuperacion = 0

def establecer_deteccion_automatica(activo):
    global _generacion_clasificador
    global _buffer_idioma, _buffer_vad
    global _ultimo_intento_clasificar
    global _turno_en_validacion
    global _muestras_silencio
    global _en_intervencion

    _generacion_clasificador += 1
    _config_visual["deteccion_automatica_idioma"] = activo
    _buffer_idioma = np.array([], dtype=np.int16)
    _buffer_vad = np.array([], dtype=np.int16)
    _ultimo_intento_clasificar = 0.0
    _muestras_silencio = 0
    _en_intervencion = False

    limpiar_audio_recuperacion()

    if _vad_silero is not None:
        _vad_silero.reset()

    if not activo:
        _turno_en_validacion = False
        for contenido in _textos_provisionales:
            _confirmar_con_buffer(contenido)
        _textos_provisionales.clear()

    _monitor_reiniciar()
    guardar_configuracion()
    log.info("Detección automática: %s", "ON" if activo else "OFF")

# Monitor experimental
RENOVACION_AUTOMATICA_KROKO = True  # False: solo observacion
SILENCIO_MONITOR_SEG = 3.0
INTERVALO_MONITOR_SEG = 60.0
_monitor_voz = False
_monitor_final = False
_monitor_reportado = False
_monitor_candidato = False
_monitor_ultimo = time.monotonic()
_monitor_suma = 0.0
_monitor_pico = 0.0
_monitor_n = 0


def _monitor_reiniciar():
    global _monitor_voz, _monitor_final, _monitor_reportado, _monitor_candidato
    global _monitor_ultimo, _monitor_suma, _monitor_pico, _monitor_n
    _monitor_voz = _monitor_final = _monitor_reportado = _monitor_candidato = False
    _monitor_ultimo = time.monotonic()
    _monitor_suma = _monitor_pico = 0.0
    _monitor_n = 0


def _monitor_probabilidad(prob):
    global _monitor_voz, _monitor_final, _monitor_reportado, _monitor_candidato
    global _monitor_suma, _monitor_pico, _monitor_n
    if prob > _umbral_voz:
        if _monitor_n:
            if _monitor_reportado:
                log.info("[SILENCIO] Fin pausa | Duracion: %.2fs", _monitor_n * 512 / 16000)
            _monitor_final = False
        _monitor_voz = True
        _monitor_reportado = _monitor_candidato = False
        _monitor_suma = _monitor_pico = 0.0
        _monitor_n = 0
    else:
        _monitor_n += 1
        _monitor_suma += prob
        _monitor_pico = max(_monitor_pico, prob)


def _monitor_resultado_final():
    global _monitor_final
    _monitor_final = True


def _monitor_evaluar():
    global _monitor_reportado, _monitor_candidato, _monitor_ultimo, _monitor_voz
    segundos = _monitor_n * 512 / 16000
    if not _monitor_voz or segundos < SILENCIO_MONITOR_SEG or _monitor_candidato:
        return
    motivos = []
    if not _monitor_final: motivos.append("sin_final_kroko")
    if _en_intervencion: motivos.append("voz_activa")
    if _turno_en_validacion or _clasificando_idioma: motivos.append("autoid_pendiente")
    if _ultimo_parcial or _buffer_frase or _textos_provisionales: motivos.append("texto_pendiente")
    if _bytes_recuperacion: motivos.append("recuperacion_pendiente")
    if not audio_queue.empty(): motivos.append("cola_audio")
    if time.monotonic() - _monitor_ultimo < INTERVALO_MONITOR_SEG: motivos.append("intervalo")
    if not _monitor_reportado or not motivos:
        log.info("[SILENCIO] %s | Pausa: %.2fs | Voz media: %.3f | Pico: %.3f | Bloqueos: %s",
                 ("CANDIDATO REAL" if RENOVACION_AUTOMATICA_KROKO else "CANDIDATO SIMULADO") if not motivos else "OBSERVADO",
                 segundos, _monitor_suma / max(1, _monitor_n), _monitor_pico,
                 ",".join(motivos) or "ninguno")
        _monitor_reportado = True
    if not motivos:
        anterior_intervalo = _monitor_ultimo
        _monitor_candidato = True
        _monitor_ultimo = time.monotonic()
        _monitor_voz = False
        if RENOVACION_AUTOMATICA_KROKO:
            if not audio_queue.empty():
                _monitor_candidato = False
                _monitor_voz = True
                _monitor_ultimo = anterior_intervalo
                return
            for rec in _reconocedores.values():
                if rec is not None:
                    rec.reset()
            _monitor_ultimo = time.monotonic()
            _monitor_final_invalidar()
            log.info("[SILENCIO] Mantenimiento | Streams reiniciados (sin recarga de modelo)")

def _monitor_final_invalidar():
    global _monitor_final
    _monitor_final = False

# ---------------------------------------------------------------------------
# Procesamiento de audio con Kroko
# ---------------------------------------------------------------------------

def procesar_bloque_kroko(rec, audio_16k):
    global _ultimo_parcial

    rec.accept_waveform(audio_16k)

    parcial = rec.get_partial()
    if parcial and parcial != _ultimo_parcial:
        _ultimo_parcial = parcial
        _monitor_final_invalidar()
    elif not parcial:
        _ultimo_parcial = ""

    actualizar_texto_parcial()  

def procesar_audio():
    global _buffer_idioma, _ultimo_intento_clasificar
    global _buffer_vad, _clasificando_idioma
    global _muestras_silencio, _en_intervencion
    global _audio_procesados

    procesado_nuevo = False
    try:
        if _audio_pausado:
            return
        for _ in range(BLOQUES_POR_CICLO):
            rec = _reconocedores.get(IDIOMA)
            if rec is None:
                break

            try:
                data = audio_queue.get_nowait()
            except queue.Empty:
                break

            audio_np = np.frombuffer(data, dtype=np.int16)
            audio_16k = _remuestrear_a_16k(audio_np, SR_ACTUAL)

            modo_auto = (_config_visual.get("deteccion_automatica_idioma", True)
                         and _sesion_voxlingua is not None and _vad_silero is not None)

            if modo_auto:
                _buffer_vad = np.concatenate([_buffer_vad, audio_16k])

                while len(_buffer_vad) >= 512:
                    chunk_vad = _buffer_vad[:512]
                    _buffer_vad = _buffer_vad[512:]
                    prob_voz = _vad_silero.process(chunk_vad)
                    _monitor_probabilidad(prob_voz)
                    
                    if prob_voz > _umbral_voz:
                        if not _en_intervencion:
                            _en_intervencion = True
                            if not _turno_en_validacion:
                                iniciar_turno_provisional()

                        _muestras_silencio = 0

                        if _turno_en_validacion:
                            _buffer_idioma = np.concatenate([_buffer_idioma, chunk_vad])
                            max_samples = int(16000 * VL_BUFFER_SEG)
                            _buffer_idioma = _buffer_idioma[-max_samples:]

                    else:
                        _muestras_silencio += 512
                        if _muestras_silencio >= int(16000 * SILENCIO_FIN_TURNO_SEG):
                            if _en_intervencion or _ultimo_parcial or _buffer_frase:
                                _en_intervencion = False
                                
                                if _turno_en_validacion:
                                    if _clasificando_idioma:
                                        pass
                                    elif len(_buffer_idioma) >= int(16000 * 1.0):
                                        _ultimo_intento_clasificar = time.monotonic()
                                        _clasificando_idioma = True
                                        log.info("[AUTO ID] clasificando frase corta | Audio: %.2fs | Idioma Actual: %s",
                                                 len(_buffer_idioma) / 16000, IDIOMA)
                                        _executor_voxlingua.submit(
                                            _tarea_clasificar_idioma,
                                            _buffer_idioma.copy(),
                                            _generacion_clasificador)
                                    else:
                                        confirmar_turno_provisional()
                                else:
                                    confirmar_turno_provisional()

                if _turno_en_validacion:
                    guardar_audio_recuperacion(audio_16k)
                    ahora = time.monotonic()
                    limite_bytes_rec = int(16000 * 2 *(BUFFER_RECUPERACION_SEG - 0.2))

                    if (len(_buffer_idioma) >= int(16000 * VL_MIN_AUDIO_SEG)
                        and ahora - _ultimo_intento_clasificar >= VL_INTERVALO_SEG
                        and not _clasificando_idioma
                        and _bytes_recuperacion < limite_bytes_rec):
                        _ultimo_intento_clasificar = ahora
                        _clasificando_idioma = True
                        log.info("[AUTO ID] clasificando | Audio: %.2fs | Idioma Actual: %s",
                            len(_buffer_idioma) / 16000,
                            IDIOMA)

                        _executor_voxlingua.submit(_tarea_clasificar_idioma,
                            _buffer_idioma.copy(),
                            _generacion_clasificador)

            procesar_bloque_kroko(rec, audio_16k)
            _audio_procesados += 1
            procesado_nuevo = True

            if _turno_en_validacion and not _clasificando_idioma:
                limite_bytes_rec = int(16000 * 2 * (BUFFER_RECUPERACION_SEG - 0.2))
                if _bytes_recuperacion >= limite_bytes_rec:
                    log.info("[AUTOID] TIMEOUT | Voz acumulada: %.3fs | "
                             "Audio recuperable %.3fs | "
                             "Conservando idioma: %s",
                             len(_buffer_idioma) / 16000,
                             _bytes_recuperacion / (16000 * 2),
                             IDIOMA)
                    confirmar_turno_provisional()

        if (procesado_nuevo and _config_visual.get("deteccion_automatica_idioma", True)
                and _sesion_voxlingua is not None and _vad_silero is not None):
            _monitor_evaluar()

    except Exception as e:
        log.exception("Error en procesar_audio: %s", e)

    finally:
        ventana.after(TICK_PROCESAR_MS, procesar_audio)
        
def _procesar_cola_ui():
    global _clasificando_idioma
    try:
        for _ in range(20):
            try:
                msg = cola_ui.get_nowait()
            except queue.Empty:
                break
            tipo = msg[0]
            if tipo == "aplicar_resultado":
                _, entrada, texto_puntuado, trad = msg
                try:
                    _aplicar_resultado(entrada, texto_puntuado, trad)
                except Exception as e:
                    log.exception("Error aplicando resultado: %s", e)

            elif tipo == "lexico_iniciar":
                _, entrada, contenido = msg
                if _entrada_vigente(entrada):
                    _, prefijo = _etiqueta_y_prefijo(entrada["idioma_origen"])
                    if entrada["original"] != prefijo + contenido:
                        _cancelar_lexico(entrada)
                        entrada["original"] = prefijo + contenido
                        _actualizar_entrada_visual(entrada)
                    _solicitar_lexico(entrada, contenido)

            elif tipo == "resultado_lexico":
                _aplicar_resultado_lexico(*msg[1:])

            elif tipo == "resultado_clasificacion":
                _, idioma, confianza, generacion = msg
                try:
                    if (not _audio_pausado and generacion == _generacion_clasificador
                            and _config_visual.get("deteccion_automatica_idioma", True)
                            and _turno_en_validacion):
                        gestionar_resultado_clasificacion(idioma, confianza)
                        if not _en_intervencion and _turno_en_validacion:
                            confirmar_turno_provisional()
                finally:
                    _clasificando_idioma = False

            elif tipo == "cambiar_idioma_manual":
                cambiar_idioma(None)
            else:
                log.warning("Mensaje UI desconocido: %r", tipo)

    except Exception as e:
        log.exception(
            "Error en _procesar_cola_ui: %s", e)

    finally:
        ventana.after(50, _procesar_cola_ui)


def recibir_texto_kroko(contenido):
    if (_config_visual.get("deteccion_automatica_idioma", True) and _turno_en_validacion):
        _textos_provisionales.append(contenido)
    else:
        _confirmar_con_buffer(contenido)

# ---------------------------------------------------------------------------
# WATCHDOG + Logging
# ---------------------------------------------------------------------------

_ultimo_reinicio_watchdog = 0.0

def vigilar_stream():
    global _ultimo_reinicio_watchdog
    try:
        if _audio_pausado:
            return
        stream = stream_actual.get("stream")

        if stream is not None:
            if not stream.is_active():
                ahora = time.monotonic()
                if ahora - _ultimo_reinicio_watchdog < WATCHDOG_MIN_INTERVALO_SEG:
                    log.debug("[WATCHDOG] Stream inactivo, pero throttle activo (%.1fs restantes)",
                              WATCHDOG_MIN_INTERVALO_SEG - (ahora - _ultimo_reinicio_watchdog))
                    return
                dev_actual = next((d for d in _dispositivos_cache
                        if d["indice"] == stream_actual["device"]),
                    None)

                if dev_actual:
                    log.warning("[WATCHDOG] Stream inactivo. Reiniciando...")
                    _ultimo_reinicio_watchdog = ahora
                    abrir_stream(dev_actual)

    except Exception as e:
        log.exception("Error en vigilar_stream: %s", e)

    finally:
        ventana.after(TICK_WATCHDOG_MS, vigilar_stream)

def informar_estado_audio():
    try:
        pendientes = audio_queue.qsize()

        porcentaje_perdida = (_audio_descartados / max(1, _audio_recibidos)) * 100
        memoria = _proceso_perfil.memory_info()
        rss = memoria.rss / (1024 ** 2)
        privada = memoria.vms / (1024 ** 2)
        disponible = psutil.virtual_memory().available / (1024 ** 2)

        tareas_pendientes = sum(1 for tarea in _tareas_postprocesamiento
            if not tarea.done())

        log.info("[AUDIO] Recibidos: %d | Procesados: %d | "
            "Descartados: %d | Perdida: %.3f%% | "
            "Cola actual: %d | Pico cola: %d | "
            "Retraso estimado: %.2fs",
            _audio_recibidos,
            _audio_procesados,
            _audio_descartados,
            porcentaje_perdida,
            pendientes,
            _audio_pico_cola,
            pendientes * 0.1)

        log.info("[UI] Historial: %d | Tarjetas: %d | "
            "Trituradas: %d | Tareas pendientes: %d | "
            "Tareas registradas: %d",
            len(historial),
            len(_tarjetas_visuales),
            _intervenciones_trituradas,
            tareas_pendientes,
            len(_tareas_por_entrada))

        log.info("[MEM] RSS: %.1f MiB | Privada: %.1f MiB | "
            "Disponible: %.1f MiB",
            rss,
            privada,
            disponible)

    finally:
        ventana.after(30000, informar_estado_audio)

# ---------------------------------------------------------------------------
# Carga en segundo plano
# ---------------------------------------------------------------------------
def actualizar_mensaje(texto_nuevo):
    ventana.after(0, lambda: mensaje_carga.config(text=texto_nuevo))

def _cargar_modelos_bg():
    for idioma in ("ESPAÑOL", "INGLÉS"):
        ruta = RUTAS_MODELOS[idioma]

        if _reconocedores.get(idioma) is None:
            actualizar_mensaje(f"Ami está comprobando su diccionario en {idioma.lower()}...")

            if not os.path.isdir(ruta):
                raise FileNotFoundError(f"No se encontró el modelo de {idioma.lower()}.")

            try:
                _reconocedores[idioma] = _medir_carga(
                    f"Kroko {idioma}",
                    MotorKroko,
                    ruta,
                    num_threads=HILOS_PROCESAMIENTO,)
            except Exception as e:
                raise RuntimeError(
                    f"No se pudo cargar el modelo de {idioma.lower()}.\n"
                    "Comprueba que todos los archivos se hayan extraído correctamente.") from e

            log.info("Modelo Kroko de %s cargado correctamente.", idioma)

def preparar_reconocedores(sr):
    global SR_ACTUAL
    SR_ACTUAL = sr

    for idioma, modelo_dir in RUTAS_MODELOS.items():
        if _reconocedores.get(idioma) is not None:
            _reconocedores[idioma].reset()
            continue
        if not os.path.isdir(modelo_dir):
            log.warning("Modelo Kroko no encontrado: %s", modelo_dir)
            continue
        log.info("Creando reconocedor Kroko %s (%s)", idioma, modelo_dir)
        _reconocedores[idioma] = _medir_carga(
            f"Kroko {idioma}",
            MotorKroko,
            modelo_dir,
            num_threads=HILOS_PROCESAMIENTO,)

def _cargar_traduccion_bg():
    paquetes_instalados = {(p.from_code, p.to_code): p
        for p in argostranslate.package.get_installed_packages()}

    if os.path.isdir(CARPETA_TRADUCCIONES):
        archivos_locales = [f for f in os.listdir(CARPETA_TRADUCCIONES)
            if f.endswith(".argosmodel")]

        for archivo in archivos_locales:
            ruta = Path(CARPETA_TRADUCCIONES) / archivo

            try:
                with zipfile.ZipFile(ruta, "r") as paquete:
                    ruta_metadata = next(n for n in paquete.namelist()
                        if n.endswith("/metadata.json")
                        or n == "metadata.json")

                    metadata = json.loads(
                        paquete.read(ruta_metadata))

                par = (metadata["from_code"],
                    metadata["to_code"])

                version_local = str(metadata["package_version"])
                instalado = paquetes_instalados.get(par)

                if instalado is not None:
                    ruta_instalada = Path(instalado.package_path)

                    archivos_necesarios = [ruta_instalada / "model" / "model.bin",
                        ruta_instalada / "sentencepiece.model",
                        ruta_instalada / "stanza" / "resources.json",
                        ruta_instalada / "stanza" / par[0]
                        / "tokenize" / "combined.pt",
                        ruta_instalada / "stanza" / par[0]
                        / "mwt" / "combined.pt"]

                    archivos_presentes = all(f.is_file() and f.stat().st_size > 0
                        for f in archivos_necesarios)

                    if (str(instalado.package_version) == version_local
                        and archivos_presentes):
                        log.info("Argos %s→%s v%s: reutilizando paquete instalado.", par[0], par[1], version_local)
                        continue

                actualizar_mensaje(f"Ami está preparando {archivo}...")

                argostranslate.package.install_from_path(ruta)

                log.info("Argos %s→%s v%s: paquete instalado.", par[0], par[1], version_local)

            except Exception as e:
                log.exception("Error preparando paquete %s: %s",
                    archivo, e)

    installed_languages = (argostranslate.translate.get_installed_languages())

    idiomas = {lang.code: lang for lang in installed_languages}

    _traducciones.clear()

    for from_code, to_code in [("en", "es"), ("es", "en")]:
        if from_code in idiomas and to_code in idiomas:
            try:
                traductor = idiomas[from_code].get_translation(
                    idiomas[to_code])

                actualizar_mensaje(f"Ami está practicando {from_code}→{to_code}...")

                traductor.translate("hello" if from_code == "en" else "hola")

                _traducciones[(from_code, to_code)] = traductor

                log.info("Traductor %s→%s preparado correctamente.",
                    from_code, to_code)

            except Exception as e:
                log.exception("Error preparando traducción %s→%s: %s",
                    from_code, to_code, e)
        else:
            log.warning("Paquete de traducción %s→%s no disponible.",
                from_code, to_code)

def proceso_de_carga():
    try:
        log.info("[PERFIL] RAM inicial: %.1f MiB", _ram_mb())

        _cargar_modelos_bg()

        _medir_carga("Argos + Stanza", _cargar_traduccion_bg)
        _medir_carga("VoxLingua", _cargar_voxlingua)
        _medir_carga("Silero VAD", _cargar_vad)

        ventana.after(0,
            lambda: _medir_carga("Interfaz grafica",
                construir_interfaz_principal))

    except Exception as e:
        log.exception("Error fatal durante la carga: %s", e)
        actualizar_mensaje(f"Ami encontró un problema:\n\n{e}")

# ---------------------------------------------------------------------------
# Apariencia
# ---------------------------------------------------------------------------
def _colores_boton_tema():
    bg = _config_visual.get("color_boton", "#2A2A2A")
    fg = _config_visual.get("color_boton_fg", "white")
    active_bg = _config_visual.get("color_boton_active", "#3A3A3A")
    active_fg = _config_visual.get("color_boton_active_fg", fg)
    return bg, fg, active_bg, active_fg

def _recorrer_widgets(widget):
    yield widget
    for hijo in widget.winfo_children():
        yield from _recorrer_widgets(hijo)

def _aplicar_colores_botones(raiz):
    bg, fg, active_bg, active_fg = _colores_boton_tema()
    fondo_ventana = _config_visual.get("fondo_ventana", "#000000")

    try:
        for w in _recorrer_widgets(raiz):
            if not w.winfo_exists():
                continue
            if getattr(w, "_color_fijo", False):
                continue
            if isinstance(w, tk.Button):
                try:
                    w.configure(bg=bg,
                                fg=fg,
                                activebackground=active_bg,
                                activeforeground=active_fg)
                except Exception:
                    pass
            elif isinstance(w, tk.Checkbutton):
                try:
                    w.configure(bg=fondo_ventana,
                                fg=fg,
                                activebackground=fondo_ventana,
                                activeforeground=active_fg,
                                selectcolor=bg)
                except Exception:
                    pass
    except Exception as e:
        log.warning("Error aplicando colores a botones: %s", e)

def _registrar_fuente_ui(widget,
                         tamaño_offset=0,
                         estilo="normal"):

    _widgets_fuente_ui.append({"widget": widget,
        "tamaño_offset": tamaño_offset,
        "estilo": estilo,})
    _aplicar_fuente_ui_widget(widget,
                              tamaño_offset,
                              estilo)
    return widget

def _aplicar_fuente_ui_widget(widget,
                              tamaño_offset,
                              estilo):
    try:
        if not widget.winfo_exists():
            return
        base = _config_visual.get("tamaño_ui", 11)
        tamaño_final = max(6, base + tamaño_offset)
        widget.configure(font=(_config_visual["fuente_ui"],
                               tamaño_final,
                               estilo))
    except Exception:
        pass

def _aplicar_fuente_ui_a_todos():
    vivos = []
    for entrada in _widgets_fuente_ui:
        w = entrada["widget"]
        try:
            if not w.winfo_exists():
                continue
            _aplicar_fuente_ui_widget(w,
                                      entrada["tamaño_offset"],
                                      entrada["estilo"])
            vivos.append(entrada)
        except Exception:
            continue
    _widgets_fuente_ui[:] = vivos

def _label_ui(parent, texto,
              tamaño_offset=0,
              estilo="normal",
              **kwargs):
    lbl = tk.Label(parent,
                   text=texto,
                   **kwargs)
    _registrar_fuente_ui(lbl,
                         tamaño_offset=tamaño_offset,
                         estilo=estilo)
    return lbl

def actualizar_preview_widget():
    global preview_widget, _config_visual
    if preview_widget is None or not preview_widget.winfo_exists():
        return
    try:
        if not preview_widget.winfo_exists():
            return
    except Exception:
        return

    if _config_visual["modo_vision_cansada"]:
        fondo_txt = "#2A2A2A"
        color_txt = "#E0E0E0"
    else:
        fondo_txt = _config_visual["fondo_texto"]
        color_txt = "white"

    preview_widget.configure(bg=fondo_txt)

    fuente = _config_visual["fuente_dislexia"] if _config_visual["modo_dislexia"] else _config_visual["fuente_texto"]
    tamaño = _config_visual["tamaño_texto"]

    estilo = "bold" if _config_visual["modo_tdah"] else "normal"
    if _config_visual["modo_tdah"]:
        preview_widget.configure(spacing1=6, spacing2=6, spacing3=12)
    else:
        preview_widget.configure(spacing1=0, spacing2=0, spacing3=0)

    col_ingles = _config_visual["color_ingles"]
    col_español = _config_visual["color_español"]
    col_trad = _config_visual.get("color_traduccion", "#999999")
    col_parcial = _config_visual.get("color_parcial", "#B8B8B8")

    if _config_visual["modo_daltonismo_rv"]:
        col_ingles = "#0072B2"
        col_español = "#E69F00"
    elif _config_visual["modo_daltonismo_aa"]:
        col_ingles = "#CC79A7"
        col_español = "#009E73"
    elif _config_visual["modo_vision_cansada"]:
        col_ingles = "#8ab4f8"
        col_español = "#f9ab76"
        col_trad = _config_visual.get("color_traduccion", "#999999")
        col_parcial = "#AAAAAA"

    preview_widget.configure(font=(fuente, tamaño, estilo))

    preview_widget.config(state="normal")
    preview_widget.delete("1.0", "end")
    preview_widget.configure(fg=color_txt)

    preview_widget.tag_configure("ingles",
                                 font=(fuente, tamaño, estilo),
                                 foreground=col_ingles)
    preview_widget.tag_configure("español",
                                 font=(fuente, tamaño, estilo),
                                 foreground=col_español)
    estilo_trad = "normal" if _config_visual["modo_tdah"] else "italic"
    preview_widget.tag_configure("traduccion",
                                 font=(fuente, tamaño, estilo_trad),
                                 foreground=col_trad)

    preview_widget.insert("end", "Rep: ", "ingles")
    preview_widget.insert("end", "Hello, how are you?\n", "ingles")
    preview_widget.insert("end", "Lep: ", "español")
    preview_widget.insert("end", "Hola, ¿cómo estás?\n", "español")
    preview_widget.insert("end", "     ES: ", "traduccion")
    preview_widget.insert("end", "Hello, how are you?\n", "traduccion")

    preview_widget.config(state="disabled")

def forzar_redibujado_texto():
    if texto is None:
        return

    _renderizar_todo()
    actualizar_texto_parcial()

def _mezclar_colores(widget, fondo, acento, proporcion=0.08):
    rgb_fondo = widget.winfo_rgb(fondo)
    rgb_acento = widget.winfo_rgb(acento)

    rgb = [        round((a * (1 - proporcion) + b * proporcion) / 257)
        for a, b in zip(rgb_fondo, rgb_acento)    ]

    return "#{:02x}{:02x}{:02x}".format(*rgb)

def aplicar_tema_visual():
    global _config_visual

    _aplicar_fuente_ui_a_todos()
    actualizar_preview_widget()
    
    if texto is None:
        return 

    ventana.configure(bg=_config_visual["fondo_ventana"])
    if frame_fuente_ref:
        frame_fuente_ref.configure(bg=_config_visual["fondo_ventana"])
    if frame_toggles_ref:
        frame_toggles_ref.configure(bg=_config_visual["fondo_ventana"])
    if frame_panel_superior:
        frame_panel_superior.configure(bg=_config_visual["fondo_ventana"])
    if frame_panel_inferior:
        frame_panel_inferior.configure(bg=_config_visual["fondo_ventana"])
    if label_atajos:
        label_atajos.configure(bg=_config_visual["fondo_ventana"],
                               fg=_config_visual["color_boton_fg"])

    if _config_visual["modo_vision_cansada"]:
        fondo_txt = "#2A2A2A"
    else:
        fondo_txt = _config_visual["fondo_texto"]
    
    texto.configure(bg=fondo_txt)

    fuente_texto_actual = _config_visual["fuente_texto"]
    if _config_visual["modo_dislexia"]:
        fuente_texto_actual = _config_visual["fuente_dislexia"]
    tamaño = _config_visual["tamaño_texto"]

    if _config_visual["modo_tdah"]:
        estilo_tdah = "bold"
        texto.configure(spacing1=6,
                        spacing2=6,
                        spacing3=12)
    else:
        estilo_tdah = "normal"
        texto.configure(spacing1=0,
                        spacing2=0,
                        spacing3=0)

    col_ingles = _config_visual.get("color_ingles", "#a5d7f2")
    col_español = _config_visual.get("color_español", "#f2b27a")
    col_trad = _config_visual.get("color_traduccion", "#999999")
    col_parcial = _config_visual.get("color_parcial", "#B8B8B8")

    if _config_visual["modo_daltonismo_rv"]:
        col_ingles = "#0072B2"
        col_español = "#E69F00"
    elif _config_visual["modo_daltonismo_aa"]:
        col_ingles = "#CC79A7"
        col_español = "#009E73"
    elif _config_visual["modo_vision_cansada"]:
        col_ingles = "#8ab4f8"
        col_español = "#f9ab76"
        col_trad = "#CCCCCC"
        col_parcial = "#AAAAAA"

    texto.tag_configure("ingles",
                        font=(fuente_texto_actual, tamaño, estilo_tdah),
                        foreground=col_ingles)
    texto.tag_configure("español",
                        font=(fuente_texto_actual, tamaño, estilo_tdah),
                        foreground=col_español)
    
    estilo_trad = "normal" if _config_visual["modo_tdah"] else "italic"
    texto.tag_configure("traduccion",
                        font=(fuente_texto_actual, tamaño, estilo_trad),
                        foreground=col_trad)
    texto.tag_configure("parcial",
                        font=(fuente_texto_actual, tamaño, "italic"),
                        foreground=col_parcial)

    fondo_tarjeta_en = _mezclar_colores(texto,
                                        fondo_txt,
                                        col_ingles)
    fondo_tarjeta_es = _mezclar_colores(texto,
                                        fondo_txt,
                                        col_español)
    texto.tag_configure("tarjeta_ingles",
                        background=fondo_tarjeta_en,
                        lmargin1=12,
                        lmargin2=12,
                        rmargin=12)
    texto.tag_configure("tarjeta_español",
                        background=fondo_tarjeta_es,
                        lmargin1=12,
                        lmargin2=12,
                        rmargin=12)
    
    texto.configure(font=(fuente_texto_actual, tamaño))

    if frame_bienvenida is not None:
        frame_bienvenida.configure(bg=fondo_txt)

    if label_bienvenida is not None:
        label_bienvenida.configure(bg=fondo_txt,
                                   fg=col_ingles)

    if label_instrucciones is not None:
        label_instrucciones.configure(bg=fondo_txt,
                                      fg=col_parcial)

    _aplicar_colores_botones(ventana)
    if ventana_ajustes_ref is not None and ventana_ajustes_ref.winfo_exists():
        _aplicar_colores_botones(ventana_ajustes_ref)

    forzar_redibujado_texto()
    actualizar_preview_widget()
    guardar_configuracion()

def aplicar_fondo():
    global label_fondo, _imagen_fondo_original, _config_visual, _ultimo_tamaño_fondo
    ruta = _config_visual.get("imagen_fondo")
    if not ruta or not os.path.exists(ruta):
        if label_fondo:
            label_fondo.destroy()
            label_fondo = None
        _ultimo_tamaño_fondo = (0, 0)
        return
    try:
        from PIL import Image, ImageTk, ImageEnhance
        w_ventana = ventana.winfo_width()
        h_ventana = ventana.winfo_height()
        if w_ventana < 100:
            w_ventana = 900
        if h_ventana < 100:
            h_ventana = 650
        tamaño_actual = (w_ventana, h_ventana)
        if (tamaño_actual == _ultimo_tamaño_fondo
                and _imagen_fondo_original is not None
                and getattr(_imagen_fondo_original, "filename", "") == ruta):
            return
        _ultimo_tamaño_fondo = tamaño_actual

        if (_imagen_fondo_original is None
                or getattr(_imagen_fondo_original, "filename", "") != ruta):
            _imagen_fondo_original = Image.open(ruta)
            _imagen_fondo_original.filename = ruta

        img = _imagen_fondo_original.copy()
        ratio_img = img.width / img.height
        ratio_ven = w_ventana / h_ventana

        if ratio_ven > ratio_img:
            nuevo_w = w_ventana
            nuevo_h = int(w_ventana / ratio_img)
        else:
            nuevo_h = h_ventana
            nuevo_w = int(h_ventana * ratio_img)

        img = img.resize((nuevo_w, nuevo_h), Image.Resampling.LANCZOS)
        left = (img.width - w_ventana) / 2
        top = (img.height - h_ventana) / 2
        right = (img.width + w_ventana) / 2
        bottom = (img.height + h_ventana) / 2
        img = img.crop((left, top, right, bottom))
        img = ImageEnhance.Brightness(img).enhance(0.35)
        foto = ImageTk.PhotoImage(img)

        if label_fondo is None:
            label_fondo = tk.Label(ventana,
                                   image=foto,
                                   bd=0)
            label_fondo.image = foto
            label_fondo.place(x=0,
                              y=0,
                              relwidth=1,
                              relheight=1)
            label_fondo.lower()
        else:
            label_fondo.config(image=foto)
            label_fondo.image = foto

    except Exception as e:
        log.error("Error al cargar la imagen de fondo: %s", e)

def _on_resize_ventana(event=None):
    global _job_fondo
    if _job_fondo is not None:
        try:
            ventana.after_cancel(_job_fondo)
        except Exception:
            pass
    _job_fondo = ventana.after(150, aplicar_fondo)

def aplicar_tema_predefinido(nombre_tema):
    global _config_visual
    if nombre_tema in TEMAS_PREDEFINIDOS:
        tema = TEMAS_PREDEFINIDOS[nombre_tema]
        _config_visual.update(tema)
        guardar_configuracion()
        aplicar_tema_visual()

# ---------------------------------------------------------------------------
# Ventana de Ajustes
# ---------------------------------------------------------------------------
def abrir_ventana_ajustes():
    global _config_visual, preview_widget, ventana_ajustes_ref

    _widgets_fuente_ui[:] = [e for e in _widgets_fuente_ui
        if e["widget"].winfo_exists()]
    ventana_ajustes = tk.Toplevel(ventana)
    ventana_ajustes_ref = ventana_ajustes
    ventana_ajustes.title("Ajustes de Terpi")
    ventana_ajustes.geometry("500x650")
    ventana_ajustes.configure(bg="#121212")
    ventana_ajustes.transient(ventana)
    ventana_ajustes.grab_set()

    frame_bottom = tk.Frame(ventana_ajustes,
                            bg="#121212")
    frame_bottom.pack(side="bottom",
                      fill="x",
                      padx=10,
                      pady=10)

    frame_preview = tk.Frame(frame_bottom,
                             bg="#1E1E1E",
                             bd=1,
                             relief="solid")
    frame_preview.pack(fill="x",
                       pady=(0, 10))

    preview_widget = tk.Text(frame_preview,
                             height=4, wrap="word",
                             bg="#1E1E1E",
                             fg="white",
                             padx=10, pady=10,
                             state="disabled")
    preview_widget.pack(fill="both", expand=True)
    ventana_ajustes.after(50, actualizar_preview_widget)

    actualizar_preview_widget()

    notebook = ttk.Notebook(ventana_ajustes)
    notebook.pack(fill="both",
                  expand=True,
                  padx=10,
                  pady=10)

    # -----------------------------------------------------------------------
    # PESTAÑA 1: Apariencia
    # -----------------------------------------------------------------------
    tab_apariencia = tk.Frame(notebook,
                              bg="#121212")
    notebook.add(tab_apariencia,
                 text="🎨 Apariencia")

    contenedor_apariencia = tk.Frame(tab_apariencia,
                                     bg="#121212")
    contenedor_apariencia.pack(fill="both",
                               expand=True,
                               padx=10,
                               pady=10)

    col_izq = tk.Frame(contenedor_apariencia, bg="#121212")
    col_izq.pack(side="left",
                 fill="both",
                 expand=True,
                 padx=(0, 10))

    col_der = tk.Frame(contenedor_apariencia, bg="#121212")
    col_der.pack(side="left",
                 fill="both",
                 expand=True,
                 padx=(10, 0))

        # ===== COLUMNA IZQUIERDA =====
    
    _label_ui(col_izq, "Temas Preestablecidos",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(15, 5))

    combo_temas = ttk.Combobox(col_izq,
                               values=list(TEMAS_PREDEFINIDOS.keys()),
                               state="readonly")
    combo_temas.pack(pady=5)
    combo_temas.set("Terpi Original")

    def cambiar_tema(event):
        aplicar_tema_predefinido(combo_temas.get())

    combo_temas.bind("<<ComboboxSelected>>", cambiar_tema)

    ttk.Separator(col_izq, orient="horizontal").pack(fill="x", padx=20, pady=15)

        # --- Color de fondo (Controles) ---
    _label_ui(col_izq,
              "Color de fondo (Controles)",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(15, 5))

    def elegir_color_fondo():
        color = colorchooser.askcolor(
            title="Elige el color de fondo",
            initialcolor=_config_visual["fondo_ventana"])[1]
        if color:
            _config_visual["fondo_ventana"] = color
            aplicar_tema_visual()

    btn_c_fondo = tk.Button(col_izq,
                            text="Elegir Color de Ventana",
                            command=elegir_color_fondo,
                            bg="#2A2A2A",
                            fg="white",
                            relief="flat")
    _registrar_fuente_ui(btn_c_fondo, tamaño_offset=-1)
    btn_c_fondo.pack(pady=5)

        # --- Color de fondo (Área de texto) ---
    _label_ui(col_izq,
              "Color de fondo (Área de texto)",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(15, 5))

    def elegir_color_texto():
        color = colorchooser.askcolor(
            title="Elige el color del área de texto",
            initialcolor=_config_visual["fondo_texto"])[1]
        if color:
            _config_visual["fondo_texto"] = color

            aplicar_tema_visual()

    btn_c_texto = tk.Button(col_izq,
                            text="Elegir Color del Área de Texto",
                            command=elegir_color_texto,
                            bg="#2A2A2A",
                            fg="white",
                            relief="flat")
    _registrar_fuente_ui(btn_c_texto, tamaño_offset=-1)
    btn_c_texto.pack(pady=5)

    ttk.Separator(col_izq,
                  orient="horizontal").pack(fill="x",
                                            padx=20,
                                            pady=15)

        # --- Colores de los botones ---
    _label_ui(col_izq, "Colores de los Botones",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(15, 5))

    def elegir_color_boton():
        color = colorchooser.askcolor(
            title="Elige el color de fondo de los botones",
            initialcolor=_config_visual.get("color_boton", "#2A2A2A"))[1]
        if color:
            _config_visual["color_boton"] = color
            aplicar_tema_visual()

    btn_cb_fondo = tk.Button(col_izq,
                             text="Color de Fondo",
                             command=elegir_color_boton,
                             bg="#2A2A2A",
                             fg="white",
                             relief="flat")
    _registrar_fuente_ui(btn_cb_fondo,
                         tamaño_offset=-1)
    btn_cb_fondo._color_fijo = True
    btn_cb_fondo.pack(pady=3)

    def elegir_color_boton_fg():
        color = colorchooser.askcolor(
            title="Elige el color del texto de los botones",
            initialcolor=_config_visual.get("color_boton_fg", "white"))[1]
        if color:
            _config_visual["color_boton_fg"] = color
            aplicar_tema_visual()

    btn_cb_fg = tk.Button(col_izq,
                          text="Color del Texto",
                          command=elegir_color_boton_fg,
                          bg="#2A2A2A",
                          fg="white",
                          relief="flat")
    _registrar_fuente_ui(btn_cb_fg, tamaño_offset=-1)
    btn_cb_fg._color_fijo = True
    btn_cb_fg.pack(pady=3)

    def elegir_color_boton_active():
        color = colorchooser.askcolor(
            title="Elige el color del boton al hacer click",
            initialcolor=_config_visual.get("color_boton_active", "#3A3A3A"))[1]
        if color:
            _config_visual["color_boton_active"] = color
            aplicar_tema_visual()

    btn_cb_active = tk.Button(col_izq,
                              text="Color del Click",
                              command=elegir_color_boton_active,
                              bg="#2A2A2A",
                              fg="white",
                              relief="flat")
    _registrar_fuente_ui(btn_cb_active, tamaño_offset=-1)
    btn_cb_active._color_fijo = True
    btn_cb_active.pack(pady=3)

        # ===== COLUMNA DERECHA =====

#TODO: cargar la imágen en el area de texto y no en el fondo
## Reservar para texturas (?)
    _label_ui(col_der, "Imagen de Fondo",
              tamaño_offset=0, estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(15, 5))


    def elegir_imagen_fondo():
        ruta = filedialog.askopenfilename(
            title="Elige una imagen de fondo",
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg")])
        if ruta:
            _config_visual["imagen_fondo"] = ruta
            aplicar_fondo()
            guardar_configuracion()

    btn_img_set = tk.Button(col_der,
                            text="Elegir Imagen",
                            command=elegir_imagen_fondo,
                            bg="#2A2A2A",
                            fg="white",
                            relief="flat")
    _registrar_fuente_ui(btn_img_set, tamaño_offset=-1)
    btn_img_set.pack(pady=3)

    btn_img_quit = tk.Button(col_der,
                             text="Quitar Imagen",
                             command=lambda: [_config_visual.update({"imagen_fondo": None}),
                                 aplicar_fondo(),
                                 guardar_configuracion()
                             ],
                             bg="#2A2A2A",
                             fg="white",
                             relief="flat")
    _registrar_fuente_ui(btn_img_quit, tamaño_offset=-1)
    btn_img_quit.pack(pady=3)

    actualizar_preview_widget()

    # -----------------------------------------------------------------------
    # PESTAÑA 2: Tipografía
    # -----------------------------------------------------------------------
    tab_tipografia = tk.Frame(notebook,
                              bg="#121212")
    notebook.add(tab_tipografia,
                 text="🔤 Tipografía")

    contenedor_tipo = tk.Frame(tab_tipografia,
                               bg="#121212")
    contenedor_tipo.pack(fill="both",
                         expand=True,
                         padx=10,
                         pady=(20, 10))

        # --- Fila superior: slider de tamaño del texto ---
    
    _label_ui(contenedor_tipo,
              "Tamaño del Texto",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(5, 5))

    var_tamaño_texto = tk.IntVar(value=_config_visual["tamaño_texto"])

    def cambiar_tamaño(event=None):
        try:
            _config_visual["tamaño_texto"] = var_tamaño_texto.get()
            aplicar_tema_visual()
        except Exception:
            pass

    tk.Scale(contenedor_tipo,
             from_=8, to=32,
             orient="horizontal",
             variable=var_tamaño_texto,
             bg="#121212",
             fg="white",
             highlightthickness=0,
             troughcolor="#2A2A2A",
             activebackground="#a5d7f2",
             command=cambiar_tamaño,
             length=400).pack(fill="x",
                              padx=40,
                              pady=5)

    ttk.Separator(contenedor_tipo, orient="horizontal").pack(fill="x",
                                                             padx=20,
                                                             pady=(15, 10))

        # --- Fila inferior  ---
    frame_superior = tk.Frame(contenedor_tipo, bg="#121212")
    frame_superior.pack(fill="both",
                        expand=True)

    col_tipo_izq = tk.Frame(frame_superior,
                            bg="#121212")
    col_tipo_izq.pack(side="left",
                      fill="both",
                      expand=True,
                      padx=(0, 10))

    ttk.Separator(frame_superior, orient="vertical").pack(side="left",
                                                          fill="y",
                                                          padx=5)

    col_tipo_der = tk.Frame(frame_superior, bg="#121212")
    col_tipo_der.pack(side="left",
                      fill="both",
                      expand=True,
                      padx=(10, 0))

    todas_las_fuentes = sorted(list(tkfont.families()))

        # ===== COLUMNA IZQUIERDA: Fuentes =====

    _label_ui(col_tipo_izq,
              "Fuente de la Interfaz",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(15, 5))

    combo_ui = ttk.Combobox(col_tipo_izq,
                            values=todas_las_fuentes,
                            state="readonly")
    combo_ui.set(_config_visual["fuente_ui"])
    combo_ui.pack()
    combo_ui.bind("<<ComboboxSelected>>",
                  lambda e: [_config_visual.update({"fuente_ui": combo_ui.get()}),
                      aplicar_tema_visual()])

    _label_ui(col_tipo_izq, "Fuente de la Transcripción",
              tamaño_offset=0, estilo="bold",
              bg="#121212", fg="white").pack(pady=(15, 5))

    combo_texto = ttk.Combobox(col_tipo_izq,
                               values=todas_las_fuentes,
                               state="readonly")
    combo_texto.set(_config_visual["fuente_texto"])
    combo_texto.pack()
    combo_texto.bind("<<ComboboxSelected>>",
                     lambda e: [_config_visual.update({"fuente_texto": combo_texto.get()}),
                         aplicar_tema_visual()])

        # ===== COLUMNA DERECHA: Colores =====

    _label_ui(col_tipo_der,
              "Color de la Transcripción (Inglés)",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(15, 5))

    def elegir_color_ingles():
        color = colorchooser.askcolor(
            title="Elige el color para el Inglés",
            initialcolor=_config_visual["color_ingles"])[1]
        if color:
            _config_visual["color_ingles"] = color
            aplicar_tema_visual()

    btn_ci = tk.Button(col_tipo_der,
                       text="Elegir Color Inglés",
                       command=elegir_color_ingles,
                       bg="#2A2A2A",
                       fg="white",
                       relief="flat")
    _registrar_fuente_ui(btn_ci,
                         tamaño_offset=-1)
    btn_ci.pack(pady=5)

    _label_ui(col_tipo_der, "Color de la Transcripción (Español)",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(15, 5))

    def elegir_color_español():
        color = colorchooser.askcolor(
            title="Elige el color para el Español",
            initialcolor=_config_visual["color_español"])[1]
        if color:
            _config_visual["color_español"] = color
            aplicar_tema_visual()

    btn_ce = tk.Button(col_tipo_der,
                       text="Elegir Color Español",
                       command=elegir_color_español,
                       bg="#2A2A2A",
                       fg="white",
                       relief="flat")
    _registrar_fuente_ui(btn_ce, tamaño_offset=-1)
    btn_ce.pack(pady=5)

    _label_ui(col_tipo_der,
              "Color de la Traducción",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(15, 5))

    def elegir_color_traduccion():
        color = colorchooser.askcolor(
            title="Elige el color para la Traducción",
            initialcolor=_config_visual.get("color_traduccion", "#999999"))[1]
        if color:
            _config_visual["color_traduccion"] = color
            aplicar_tema_visual()

    btn_ct = tk.Button(col_tipo_der,
                       text="Elegir Color Traducción",
                       command=elegir_color_traduccion,
                       bg="#2A2A2A",
                       fg="white",
                       relief="flat")
    _registrar_fuente_ui(btn_ct, tamaño_offset=-1)
    btn_ct.pack(pady=5)

    actualizar_preview_widget()

    
    # -----------------------------------------------------------------------
    # PESTAÑA 3: Accesibilidad
    # -----------------------------------------------------------------------
    tab_accesibilidad = tk.Frame(notebook, bg="#121212")
    notebook.add(tab_accesibilidad, text="♿ Accesibilidad")

        # --- Modo dislexia ---
    var_dislexia = tk.BooleanVar(value=_config_visual["modo_dislexia"])
    fuentes_dislexia = ["OpenDyslexic", "Atkinson Hyperlegible",
                        "Comic Sans MS", "Verdana"]
    combo_dislexia = ttk.Combobox(
        tab_accesibilidad,
        values=fuentes_dislexia,
        state="readonly" if _config_visual["modo_dislexia"] else "disabled")
    combo_dislexia.set(_config_visual["fuente_dislexia"])

    def toggle_dislexia():
        _config_visual["modo_dislexia"] = var_dislexia.get()
        combo_dislexia.config(
            state="readonly" if var_dislexia.get() else "disabled")
        aplicar_tema_visual()

    chk_dislexia = tk.Checkbutton(tab_accesibilidad,
                                  text="Activar Modo Dislexia",
                                  variable=var_dislexia,
                                  command=toggle_dislexia,
                                  bg="#121212",
                                  fg="white",
                                  selectcolor="#2A2A2A",
                                  activebackground="#121212",
                                  activeforeground="white")
    _registrar_fuente_ui(chk_dislexia, tamaño_offset=-1)
    chk_dislexia.pack(pady=(15, 2))

    combo_dislexia.pack(pady=5)
    combo_dislexia.bind("<<ComboboxSelected>>",
                        lambda e: [
                            _config_visual.update(
                                {"fuente_dislexia": combo_dislexia.get()}),
                            aplicar_tema_visual()
                        ])

        # --- Modo TDAH ---
    var_tdah = tk.BooleanVar(value=_config_visual["modo_tdah"])
    chk_tdah = tk.Checkbutton(tab_accesibilidad,
                              text="Modo TDAH (Enfoque)",
                              variable=var_tdah,
                              command=lambda: [_config_visual.update({"modo_tdah": var_tdah.get()}),
                                  aplicar_tema_visual()],
                              bg="#121212",
                              fg="white",
                              selectcolor="#2A2A2A",
                              activebackground="#121212",
                              activeforeground="white")
    _registrar_fuente_ui(chk_tdah, tamaño_offset=-1)
    chk_tdah.pack(pady=2)

        # --- Visión cansada ---
    var_cansada = tk.BooleanVar(value=_config_visual["modo_vision_cansada"])
    chk_cansada = tk.Checkbutton(tab_accesibilidad,
                                 text="Modo Visión Cansada (Bajo Contraste)",
                                 variable=var_cansada,
                                 command=lambda: [_config_visual.update(
                                         {"modo_vision_cansada": var_cansada.get()}),
                                     aplicar_tema_visual()],
                                 bg="#121212",
                                 fg="white",
                                 selectcolor="#2A2A2A",
                                 activebackground="#121212",
                                 activeforeground="white")
    _registrar_fuente_ui(chk_cansada, tamaño_offset=-1)
    chk_cansada.pack(pady=2)

        # --- Daltonismo rojo-verde ---
    var_daltonismo_rv = tk.BooleanVar(value=_config_visual["modo_daltonismo_rv"])
    chk_dalt_rv = tk.Checkbutton(tab_accesibilidad,
                                 text="Daltonismo Rojo-Verde",
                                 variable=var_daltonismo_rv,
                                 command=lambda: [_config_visual.update(
                                         {"modo_daltonismo_rv": var_daltonismo_rv.get()}),
                                     aplicar_tema_visual()],
                                 bg="#121212",
                                 fg="white",
                                 selectcolor="#2A2A2A",
                                 activebackground="#121212",
                                 activeforeground="white")
    _registrar_fuente_ui(chk_dalt_rv, tamaño_offset=-1)
    chk_dalt_rv.pack(pady=2)

        # --- Daltonismo amarillo-azul ---
    var_daltonismo_aa = tk.BooleanVar(value=_config_visual["modo_daltonismo_aa"])
    chk_dalt_aa = tk.Checkbutton(tab_accesibilidad,
                                 text="Daltonismo Amarillo-Azul",
                                 variable=var_daltonismo_aa,
                                 command=lambda: [_config_visual.update(
                                         {"modo_daltonismo_aa": var_daltonismo_aa.get()}),
                                     aplicar_tema_visual()],
                                 bg="#121212",
                                 fg="white",
                                 selectcolor="#2A2A2A",
                                 activebackground="#121212",
                                 activeforeground="white")
    _registrar_fuente_ui(chk_dalt_aa, tamaño_offset=-1)
    chk_dalt_aa.pack(pady=2)

    var_deteccion_idioma = tk.BooleanVar(value=_config_visual.get("deteccion_automatica_idioma", True))
    chk_deteccion = tk.Checkbutton(tab_accesibilidad,
                                   text="Detección automática de idioma",
                                   variable=var_deteccion_idioma,
                                   command=lambda: [_config_visual.update({"deteccion_automatica_idioma": var_deteccion_idioma.get()}),
                                       guardar_configuracion()],
                                   bg="#121212",
                                   fg="white",
                                   selectcolor="#2A2A2A",
                                   activebackground="#121212",
                                   activeforeground="white")
    _registrar_fuente_ui(chk_deteccion, tamaño_offset=-1)
    chk_deteccion.pack(pady=2)

    actualizar_preview_widget()
    guardar_configuracion()

    _aplicar_colores_botones(ventana_ajustes)

    # -----------------------------------------------------------------------
    # PESTAÑA 4: Tarjetas
    # -----------------------------------------------------------------------

    tab_tarjetas = tk.Frame(notebook,
                            bg="#121212")
    notebook.add(tab_tarjetas,
                 text="🗂 Tarjetas")
    var_tarjetas = tk.BooleanVar(value=_config_visual.get("modo_tarjetas", True))
    var_trituradora = tk.BooleanVar(value=_config_visual.get("trituradora_automatica", True))

    var_limite = tk.StringVar(value=str(_config_visual.get("limite_intervenciones", 50)))

    def guardar_tarjetas():
        _config_visual["modo_tarjetas"] = var_tarjetas.get()
        _config_visual["trituradora_automatica"] = var_trituradora.get()
        _config_visual["limite_intervenciones"] = int(var_limite.get())

        _limitar_historial()
        forzar_redibujado_texto()
        guardar_configuracion()

    chk_tarjetas = tk.Checkbutton(tab_tarjetas,
        text="Mostrar tarjetas",
        variable=var_tarjetas,
        command=guardar_tarjetas,
        bg="#121212",
        fg="white",
        selectcolor="#333333",
        activebackground="#121212",
        activeforeground="white")
    chk_tarjetas.pack(anchor="w", padx=16, pady=10)
    _registrar_fuente_ui(chk_tarjetas)

    chk_trituradora = tk.Checkbutton(tab_tarjetas,
        text="Trituradora automática",
        variable=var_trituradora,
        command=guardar_tarjetas,
        bg="#121212",
        fg="white",
        selectcolor="#333333",
        activebackground="#121212",
        activeforeground="white")
    chk_trituradora.pack(anchor="w", padx=16, pady=10)
    _registrar_fuente_ui(chk_trituradora)

    _label_ui(tab_tarjetas,
        "Máximo de intervenciones",
        estilo="bold",
        bg="#121212",
        fg="white").pack(anchor="w", padx=16)

    selector_limite = ttk.Combobox(tab_tarjetas,
        textvariable=var_limite,
        values=(10, 25, 50, 100, 200),
        state="readonly",
        width=10)
    selector_limite.pack(anchor="w", padx=16, pady=8)
    _registrar_fuente_ui(selector_limite)

    selector_limite.bind("<<ComboboxSelected>>",
        lambda e: guardar_tarjetas())

    _label_ui(tab_tarjetas,
        "Las intervenciones antiguas se eliminan de forma irreversible. "
        "F2 limpia toda la conversación.",
        tamaño_offset=-1,
        estilo="normal",
        bg="#121212",
        fg="#aaaaaa",
        wraplength=380,
        justify="left").pack(anchor="w", padx=16, pady=10)
    
    # -----------------------------------------------------------------------
    # PESTAÑA 5: Diccionario
    # -----------------------------------------------------------------------

    tab_lexico = tk.Frame(notebook,
                          bg="#121212")
    notebook.add(tab_lexico, text=" Diccionario")
    var_lexico = tk.BooleanVar(value=_config_visual.get("asistencia_lexica", True))
    var_fonetica = tk.BooleanVar(value=_config_visual.get("asistencia_fonetica", True))
    opciones_en = [
        ("diccionario_medico", "Médico"),
        ("diccionario_seguros", "Seguros y facturación"),
        ("diccionario_legal", "Legal"),
        ("diccionario_gobierno", "Gobierno"),
    ]
    opciones_es = [
        ("diccionario_es", "Regionalismos y expresiones"),
        ("diccionario_medico_es", "Farmacología"),
        ("farmacologia_es_ampliada", "Más sugerencias farmacológicas"),
        ("morfologia_es", "Variantes morfológicas"),
        ("anclajes_es", "Anclajes (experimental)"),
    ]
    vars_glosario = {k: tk.BooleanVar(value=(_config_visual.get(k, False) is True
                 if k == "farmacologia_es_ampliada" else _config_visual.get(k, True)))
                 for k,_ in opciones_en + opciones_es}

    def actualizar_estado_lexico():
        chk_fonetica.configure(state="normal" if var_lexico.get() else "disabled")
        chk_ampliada.configure(state="normal" if var_lexico.get() and vars_glosario["diccionario_medico_es"].get() else "disabled")

    def guardar_lexico():
        _config_visual["asistencia_lexica"] = var_lexico.get()
        _config_visual["asistencia_fonetica"] = var_fonetica.get()
        for k,v in vars_glosario.items(): _config_visual[k] = v.get()
        actualizar_estado_lexico()
        _cambiar_asistencia()

    canvas_lexico = tk.Canvas(tab_lexico, bg="#121212", bd=0, highlightthickness=0)
    scroll_lexico = ttk.Scrollbar(tab_lexico, orient="vertical", command=canvas_lexico.yview)
    canvas_lexico.configure(yscrollcommand=scroll_lexico.set)
    scroll_lexico.pack(side="right", fill="y")
    canvas_lexico.pack(side="left", fill="both", expand=True)
    cuerpo_lexico = tk.Frame(canvas_lexico, bg="#121212")
    ventana_lexico = canvas_lexico.create_window((0, 0), window=cuerpo_lexico, anchor="nw")
    contenido_lexico = tk.Frame(cuerpo_lexico, bg="#121212")
    contenido_lexico.pack(fill="x", padx=12, pady=8)

    controles_columnas = []

    def crear_control_lexico(parent, etiqueta, variable, columna=False, indentado=False):
        chk = tk.Checkbutton(parent, text=etiqueta, variable=variable, command=guardar_lexico,
            bg="#121212", fg="white", selectcolor="#333333", activebackground="#121212",
            activeforeground="white", anchor="w", justify="left", wraplength=160 if columna else 380)
        chk.pack(anchor="w", fill="x", pady=2, padx=(12 if indentado else 0, 0))
        _registrar_fuente_ui(chk)
        if columna: controles_columnas.append((chk, indentado))
        return chk

    chk_lexico = crear_control_lexico(contenido_lexico, "Asistencia léxica", var_lexico)
    ttk.Separator(contenido_lexico, orient="horizontal").pack(fill="x", pady=(6, 10))
    columnas_lexico = tk.Frame(contenido_lexico, bg="#121212")
    columnas_lexico.pack(fill="x")
    columnas_lexico.grid_columnconfigure(0, weight=1, uniform="idiomas")
    columnas_lexico.grid_columnconfigure(1, weight=1, uniform="idiomas")
    col_en = tk.Frame(columnas_lexico, bg="#121212")
    col_es = tk.Frame(columnas_lexico, bg="#121212")
    col_en.grid(row=0, column=0, sticky="nsew", padx=(0, 5))
    col_es.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
    _label_ui(col_en, "Inglés", estilo="bold", bg="#121212", fg="white").pack(anchor="w", pady=(0, 4))
    _label_ui(col_es, "Español", estilo="bold", bg="#121212", fg="white").pack(anchor="w", pady=(0, 4))
    for k, etiqueta in opciones_en:
        crear_control_lexico(col_en, etiqueta, vars_glosario[k], columna=True)
    chk_fonetica = crear_control_lexico(col_en, "Coincidencias aproximadas (experimental)",
                                       var_fonetica, columna=True)
    for k, etiqueta in opciones_es:
        chk = crear_control_lexico(col_es, etiqueta, vars_glosario[k], columna=True,
                                    indentado=k == "farmacologia_es_ampliada")
        if k == "farmacologia_es_ampliada": chk_ampliada = chk
    actualizar_estado_lexico()
    ttk.Separator(contenido_lexico, orient="horizontal").pack(fill="x", pady=(10, 6))
    leyenda_lexico = _label_ui(contenido_lexico,
        "Más sugerencias: puede aumentar el ruido visual.\n"
        "Negrita y subrayado: coincidencia exacta o morfológica.\n"
        "Cursiva y subrayado: sugerencia aproximada.\n"
        "No modifica la transcripción ni la traducción.",
        tamaño_offset=-1, bg="#121212", fg="#aaaaaa", wraplength=380, justify="left", anchor="w")
    leyenda_lexico.pack(anchor="w", fill="x")

    def ajustar_ancho_lexico(event):
        ancho = max(1, event.width)
        canvas_lexico.itemconfigure(ventana_lexico, width=ancho)
        ancho_col = max(45, (ancho - 24)//2 - 48)
        for chk, indentado in controles_columnas:
            chk.configure(wraplength=max(30, ancho_col - (12 if indentado else 0)))
        chk_lexico.configure(wraplength=max(40, ancho - 60))
        leyenda_lexico.configure(wraplength=max(40, ancho - 28))

    def ajustar_region_lexico(event=None):
        canvas_lexico.configure(scrollregion=canvas_lexico.bbox("all"))

    def rueda_lexico(event):
        if canvas_lexico.yview() == (0.0, 1.0):
            return
        if getattr(event, "num", 0) in (4, 5):
            pasos = -1 if event.num == 4 else 1
        else:
            delta = getattr(event, "delta", 0)
            if not delta: return
            pasos = (-1 if delta > 0 else 1) * max(1, abs(delta)//120)
        canvas_lexico.yview_scroll(pasos, "units")
        return "break"

    def ver_control_lexico(event):
        alto = cuerpo_lexico.winfo_height()
        visible = canvas_lexico.winfo_height()
        if alto <= visible: return
        y = event.widget.winfo_rooty() - cuerpo_lexico.winfo_rooty()
        fin = y + event.widget.winfo_height()
        inicio_visible = canvas_lexico.canvasy(0)
        if y < inicio_visible:
            canvas_lexico.yview_moveto(max(0, (y - 4)/alto))
        elif fin > inicio_visible + visible:
            canvas_lexico.yview_moveto(min(1, (fin - visible + 4)/alto))

    def enlazar_rueda_lexico(widget):
        widget.bind("<MouseWheel>", rueda_lexico, add="+")
        widget.bind("<Button-4>", rueda_lexico, add="+")
        widget.bind("<Button-5>", rueda_lexico, add="+")
        for hijo in widget.winfo_children():
            enlazar_rueda_lexico(hijo)

    canvas_lexico.bind("<Configure>", ajustar_ancho_lexico)
    cuerpo_lexico.bind("<Configure>", ajustar_region_lexico)
    enlazar_rueda_lexico(tab_lexico)
    for chk in [chk_lexico] + [w for w,_ in controles_columnas]:
        chk.bind("<FocusIn>", ver_control_lexico, add="+")


    # -----------------------------------------------------------------------
    # PESTAÑA 6: Acerca de
    # -----------------------------------------------------------------------

    tab_acerca = tk.Frame(notebook, bg="#121212")
    notebook.add(tab_acerca, text="ℹ️ Acerca de")

    # Boton de más información y créditos

    frame_info = tk.Frame(tab_acerca,
                          bg="#121212")
    frame_info.pack(side="bottom",
                    fill="x")

    btn_info = tk.Button(frame_info,
                         text="ℹ Más información y créditos",
                         command=abrir_info_completa,
                         bg="#FFA033",
                         fg="#000000",
                         activebackground="#FFA033",
                         activeforeground="#000000",
                         relief="flat",
                         padx=12,
                         pady=5)

    btn_info._color_fijo = True
    _registrar_fuente_ui(btn_info, tamaño_offset=-1)
    btn_info.pack(pady=(5, 10))

    canvas_acerca = tk.Canvas(tab_acerca,
                              bg="#121212",
                              bd=0,
                              highlightthickness=0)
    scroll_acerca = ttk.Scrollbar(tab_acerca,
                                  orient="vertical",
                                  command=canvas_acerca.yview)
    canvas_acerca.configure(yscrollcommand=scroll_acerca.set)
    scroll_acerca.pack(side="right",
                       fill="y")
    canvas_acerca.pack(side="left",
                       fill="both",
                       expand=True)
    cuerpo_acerca = tk.Frame(canvas_acerca,
                             bg="#121212")
    ventana_acerca = canvas_acerca.create_window((0, 0), window=cuerpo_acerca, anchor="nw")
    canvas_acerca.bind("<Configure>", lambda e: canvas_acerca.itemconfigure(ventana_acerca, width=e.width))
    cuerpo_acerca.bind("<Configure>", lambda e: canvas_acerca.configure(scrollregion=canvas_acerca.bbox("all")))

    _label_ui(cuerpo_acerca, "Terpi",
              tamaño_offset=+7,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(12, 0))
    _label_ui(cuerpo_acerca,
              f"Versión {VERSION_TERPI}",
              tamaño_offset=0,
              bg="#121212",
              fg="#BBBBBB").pack(pady=(0, 3))
    _label_ui(cuerpo_acerca,
              f"Licencia {LICENCIA_TERPI}",
              tamaño_offset=0,
              bg="#121212",
              fg="#BBBBBB").pack(pady=(0, 8))

    # Colaboradores de Terpi

    ttk.Separator(cuerpo_acerca,
                  orient="horizontal").pack(fill="x",
                                            padx=40,
                                            pady=7)
    _label_ui(cuerpo_acerca,
              "Colaboradores de Terpi",
              tamaño_offset=+2,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(5, 8))

    enlace_guillermo = _label_ui(cuerpo_acerca,
                                 "Guillermo Ortiz G. (J4three6)",
                                 tamaño_offset=0,
                                 estilo="bold",
                                 bg="#121212",
                                 fg="#8ab4f8")
    enlace_guillermo.configure(cursor="hand2")
    enlace_guillermo.pack(pady=(0, 4))

    def _abrir_fork_guillermo(event=None):
        import webbrowser
        webbrowser.open("https://github.com/J4three6/")
    enlace_guillermo.bind("<Button-1>", _abrir_fork_guillermo)

    _label_ui(cuerpo_acerca,
              "Contribución técnica al renderizado\n"
              "incremental de las transcripciones.",
              tamaño_offset=-1,
              bg="#121212",
              fg="#BBBBBB").pack(pady=(0, 5))

    otros_colab = tk.Frame(cuerpo_acerca, bg="#121212")
    otros_colab.pack(fill="x", padx=24, pady=(4, 6))
    otros_colab.grid_columnconfigure(0, weight=1, uniform="colaboradores")
    otros_colab.grid_columnconfigure(1, weight=1, uniform="colaboradores")
    for i, (nombre, rol) in enumerate((
        ("Andres Hrdez", "Community tester"),
        ("Angel David", "Special Thanks"),
    )):
        columna = tk.Frame(otros_colab, bg="#121212")
        columna.grid(row=0, column=i, sticky="nsew", padx=3)
        _label_ui(columna, nombre, estilo="bold", bg="#121212", fg="white",
                  wraplength=165).pack(pady=(0, 2))
        _label_ui(columna, rol, tamaño_offset=-1, bg="#121212", fg="#BBBBBB",
                  wraplength=165).pack()

    ttk.Separator(cuerpo_acerca,
                  orient="horizontal").pack(fill="x",
                                            padx=40,
                                            pady=7)

    _label_ui(cuerpo_acerca,
              "Comentarios, sugerencias y reportes de bugs:",
              tamaño_offset=0,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(4, 5))

    def _abrir_url_ajustes(url):
        import webbrowser
        webbrowser.open(url)

    frame_soporte = tk.Frame(cuerpo_acerca,
                             bg="#121212")
    frame_soporte.pack(pady=5)

    btn_github = tk.Button(frame_soporte,
                           text="GitHub Issues",
                           command=lambda: _abrir_url_ajustes(URL_GITHUB_ISSUES),
                           bg="#2A2A2A",
                           fg="white",
                           activebackground="#3A3A3A",
                           activeforeground="white",
                           relief="flat",
                           padx=12,
                           pady=5)
    _registrar_fuente_ui(btn_github,
                         tamaño_offset=-1)
    btn_github.pack(side="left",
                    padx=3)

    btn_facebook = tk.Button(frame_soporte,
                             text="Facebook",
                             command=lambda: _abrir_url_ajustes(URL_FACEBOOK),
                             bg="#2A2A2A",
                             fg="white",
                             activebackground="#3A3A3A",
                             activeforeground="white",
                             relief="flat",
                             padx=12,
                             pady=5)
    _registrar_fuente_ui(btn_facebook,
                         tamaño_offset=-1)
    btn_facebook.pack(side="left",
                      padx=3)

    btn_email = tk.Button(frame_soporte,
                          text="Correo electronico",
                          command=lambda: _abrir_url_ajustes(f"mailto:{EMAIL_CONTACTO}?subject=Terpi%20v{VERSION_TERPI}"),
                          bg="#2A2A2A",
                          fg="white",
                          activebackground="#3A3A3A",
                          activeforeground="white",
                          relief="flat",
                          padx=12,
                          pady=5)
    _registrar_fuente_ui(btn_email,
                         tamaño_offset=-1)
    btn_email.pack(side="left",
                   padx=3)

    _label_ui(cuerpo_acerca,
              EMAIL_CONTACTO,
              tamaño_offset=-2,
              bg="#121212",
              fg="#777777").pack(pady=(3, 7))

    ttk.Separator(cuerpo_acerca,
                  orient="horizontal").pack(fill="x",
                                            padx=40,
                                            pady=7)

    def _rueda_acerca(event):
        if canvas_acerca.yview() == (0.0, 1.0): return
        delta = getattr(event, "delta", 0)
        if getattr(event, "num", 0) in (4, 5):
            pasos = -1 if event.num == 4 else 1
        elif delta:
            pasos = (-1 if delta > 0 else 1) * max(1, abs(delta)//120)
        else:
            return
        canvas_acerca.yview_scroll(pasos, "units")
        return "break"

    def _enlazar_rueda_acerca(widget):
        for evento in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            widget.bind(evento, _rueda_acerca, add="+")
        for hijo in widget.winfo_children():
            _enlazar_rueda_acerca(hijo)
    _enlazar_rueda_acerca(canvas_acerca)


def abrir_info_completa():
    global _info_completa_ref

    if _info_completa_ref is not None and _info_completa_ref.winfo_exists():
        _info_completa_ref.lift()
        _info_completa_ref.focus_force()
        return

    info = tk.Toplevel(ventana)
    _info_completa_ref = info
    info.title("Acerca de Terpi")
    info.geometry("620x760")
    info.configure(bg="#121212")
    info.transient(ventana)
    info.grab_set()

    canvas = tk.Canvas(info,
                       bg="#121212",
                       highlightthickness=0,
                       bd=0)
    scroll = ttk.Scrollbar(info,
                           orient="vertical",
                           command=canvas.yview)
    canvas.configure(yscrollcommand=scroll.set)
    scroll.pack(side="right",
                fill="y")
    canvas.pack(side="left",
                fill="both",
                expand=True)

    inner = tk.Frame(canvas,
                     bg="#121212")
    canvas.create_window((0, 0),
                         window=inner,
                         anchor="nw",
                         width=600)

    def _on_inner_configure(event):
        canvas.configure(scrollregion=canvas.bbox("all"))
    inner.bind("<Configure>", _on_inner_configure)

    def _on_mousewheel(event):
        canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_destroy(event):
        canvas.unbind_all("<MouseWheel>")

    canvas.bind_all("<MouseWheel>", _on_mousewheel)
    info.bind("<Destroy>", _on_destroy)

    def _abrir_url(url):
        import webbrowser
        webbrowser.open(url)

    # 1. BIENVENIDA
    
    ruta_bienvenida = os.path.join(CARPETA_PROGRAMA, "assets", "ami_bienvenida.png")
    if os.path.exists(ruta_bienvenida):
        try:
            from PIL import Image, ImageTk
            img = Image.open(ruta_bienvenida)
            img.thumbnail((280, 280), Image.Resampling.LANCZOS)
            foto = ImageTk.PhotoImage(img)
            lbl = tk.Label(inner, image=foto, bg="#121212", bd=0)
            lbl.image = foto
            lbl.pack(pady=(20, 10))
        except Exception as e:
            log.warning("No se pudo cargar ami_bienvenida.png: %s", e)

    _label_ui(inner, "Bienvenido/a a Terpi",
              tamaño_offset=+5,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(5, 15))

    # 2. FILOSOFÍA
    
    ttk.Separator(inner, orient="horizontal").pack(fill="x", padx=40, pady=10)

    _label_ui(inner, "Filosofía", tamaño_offset=+2, estilo="bold",
              bg="#121212", fg="white").pack(pady=(10, 5))

    texto_filosofia = (
        "Terpi es freeware: gratis, para siempre. No hay versión "
        "\"premium\", no hay funciones bloqueadas, no hay trampa, "
        "ni compromiso. Terpi nace libre, para quien lo necesite. \n\n"
        "Es open source: el código está en GitHub y puedes estudiarlo, "
        "modificarlo o mejorarlo. Si haces una versión mejor, sólo pido que "
        "la compartas de manera gratuita, siguiendo el espíritu de Terpi. \n\n"
        "Es de intérpretes, para intérpretes: nació de la necesidad real "
        "de quienes trabajamos con audio en vivo; de mi según mis capacidades, "
        "a todos ustedes, de acuerdo a nuestras necesidades. \n\n"
    )
    _label_ui(inner,
              texto_filosofia,
              tamaño_offset=-2,
              bg="#121212",
              fg="#CCCCCC",
              justify="left",
              wraplength=500).pack(padx=40, pady=5)

    # 3. CRÉDITOS
    
    ttk.Separator(inner, orient="horizontal").pack(fill="x", padx=40, pady=15)

    ruta_pulgar = os.path.join(CARPETA_PROGRAMA, "assets", "ami_pulgar.png")
    if os.path.exists(ruta_pulgar):
        try:
            from PIL import Image, ImageTk
            img = Image.open(ruta_pulgar)
            img.thumbnail((200, 200), Image.Resampling.LANCZOS)
            foto = ImageTk.PhotoImage(img)
            lbl = tk.Label(inner, image=foto, bg="#121212", bd=0)
            lbl.image = foto
            lbl.pack(pady=(10, 5))
        except Exception as e:
            log.warning("No se pudo cargar ami_pulgar.png: %s", e)

    _label_ui(inner,
              "¿Te gustó Terpi?",
              tamaño_offset=+2,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(5, 5))

    _label_ui(inner,
              "Terpi existe gracias a estas herramientas:",
              tamaño_offset=0,
              bg="#121212",
              fg="#CCCCCC").pack(pady=(0, 10))

    for nombre, creador, desc, lic in [
        ("Kroko ASR", "Kroko / Banafo", "Reconocimiento de voz offline (modelos ES/EN)", "Apache 2.0"),
        ("sherpa-onnx", "k2-fsa", "Motor de inferencia para modelos Kroko", "Apache 2.0"),
        ("Argos Translate", "Argos Open Tech", "Traducción offline", "GPL-3.0"),
        ("pyaudiowpatch", "s0d3s", "Captura de audio WASAPI", "MIT"),
        ("Pillow", "Fredrik Lundh / Jeffrey A. Clark", "Procesamiento de imágenes", "HPND"),
        ("NumPy", "NumPy Developers", "Procesamiento numérico", "BSD-3-Clause"),
        ("Python", "Python Software Foundation", "El lenguaje", "PSF License"),
        ("Tkinter", "Python Software Foundation", "Interfaz gráfica", "PSF License"),
        ("Topaz A500", "rewtnull", "Fuente del tema TerpiAmiga", "GPL-FE"),
        ("Jost", "Owen Earl", "Fuente de la interfaz", "OFL"),
        ("VT323", "Peter Hull", "Fuente del tema Cassette Futurism", "OFL"),
        ("Merriweather", "Eben Sorkin", "Fuente del área de texto", "OFL"),
        ("VoxLingua107", "Autores originales: Jörgen Valk y Tanel Alumäe (SpeechBrain)", "Clasificador de voz", "CC BY 4.0"),
        ("VoxLingua107", "Conversion y optimización ONNX: Christopher Thompson (Vernacula)", "Clasificador de voz", "Apache 2.0"),
        ("Silero VAD", "Silero Team", "Modelo de detección de actividad vocal", "MIT"),
        ("ONNX Runtime", "Microsoft y coolaboradores", "Motor de inferencia local para modelos de IA", "MIT"),
        ("Terpi utiliza el modelo ONNX sin modificaciones", "", "", ""),
        ("RapidFuzz", "Max Bachmann y colaboradores", "Comparación léxica y fonética", "MIT"),
        ("eSpeak NG", "Jonathan Duddington y colaboradores", "Fonetización del corpus inglés", "GPL-3.0-or-later"),
        ("conjugate-esp", "Jiri Mracek y colaboradores", "Generación de variantes morfológicas", "MIT"),
        ("Wikidata", "Autores y colaboradores", "Equivalencias terminológicas", "CC0"),
        ("National Cancer Institute (NCI)", "National Institutes of Health", "Terminología médica EN/ES", "Consultar atribuciones"),
        ("RxNorm", "National Library of Medicine", "Terminología farmacológica", "Current Prescribable Content"),
        ("AEMPS - CIMA", "Agencia Española de Medicamentos y Productos Sanitarios", "Consulta farmacológica", "Fuente de consulta"),
        ("HealthCare.gov / CuidadoDeSalud.gov", "Gobierno de Estados Unidos", "Terminología de seguros médicos", "Fuente de consulta"),
        ("CMS / Medicare / Medicaid", "Centers for Medicare & Medicaid Services", "Seguros y facturación médica", "Fuente de consulta"),
        ("U.S. Courts / State Courts", "Tribunales estadounidenses", "Terminología jurídica", "Fuente de consulta"),
        ("DOJ / USCIS / DOL / CFPB / EEOC", "Gobierno de Estados Unidos", "Terminología legal y administrativa", "Fuente de consulta"),
        ("USAGov", "Gobierno de Estados Unidos", "Organismos y programas gubernamentales", "Fuente de consulta"),
        ("Wikcionario", "Autores y colaboradores", "Regionalismos y expresiones en español", "CC BY-SA 4.0"),
        ("Kaikki.org / Wiktextract", "Tatu Ylonen y colaboradores", "Extracción de datos lexicográficos", "CC BY-SA / GFDL (datos)"),
        ("Compendio temático de dichos o refranes", "Samuel Flores-Huerta", "Expresiones populares de México", "Fuente de consulta"),
        ("Muestrario de voces y frases expresivas del habla venezolana", "Alexis Márquez Rodríguez", "Regionalismos de Venezuela", "Referencia de investigación"),
        ("Tesoro.pr", "Academia Puertorriqueña de la Lengua Española / Maia Sherwood Droz", "Regionalismos de Puerto Rico", "Fuente de consulta"),
        ("Diccionario del español dominicano", "Instituto Guzmán Ariza de Lexicografía / Academia Dominicana de la Lengua", "Regionalismos de República Dominicana", "Fuente de consulta"),
        ("Diccionario de americanismos", "ASALE", "Consulta de regionalismos latinoamericanos", "Fuente de consulta"),
    ]:
        fila = tk.Frame(inner,
                        bg="#121212")
        fila.pack(fill="x",
                  padx=40,
                  pady=1)
        _label_ui(fila,
                  f"• {nombre}",
                  tamaño_offset=-2, 
                  bg="#121212",
                  fg="#E0E0E0",
                  anchor="w").pack(side="left")
        _label_ui(fila, f" — {creador}",
                  tamaño_offset=-2, 
                  bg="#121212",
                  fg="#AAAAAA").pack(side="left")
        _label_ui(fila,
                  f" · {desc} ({lic})",
                  tamaño_offset=-2, 
                  bg="#121212",
                  fg="#777777").pack(side="left")

    # 3b. FUENTES DEL GLOSARIO
    ttk.Separator(inner,
                  orient="horizontal").pack(fill="x",
                                            padx=40,
                                            pady=15)
    _label_ui(inner, "Fuentes del glosario",
              tamaño_offset=+2,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(10, 5))
    _label_ui(inner, "Selección, adaptación y traducciones editoriales para Terpi. "
              "Los recursos conservan sus atribuciones y condiciones de uso; "
              "la licencia del programa no sustituye las de los datos.",
              tamaño_offset=-1,
              bg="#121212",
              fg="#CCCCCC",
              justify="left",
              wraplength=500).pack(anchor="w",
                                   padx=40,
                                   pady=5)

    fuentes_glosario = (
        ("Medicina y farmacología", (
            ("National Cancer Institute — Dictionary of Cancer Terms",
             "Terminología médica EN/ES; adaptada para el glosario.",
             "https://www.cancer.gov/publications/dictionaries/cancer-terms"),
            ("U.S. National Library of Medicine — RxNorm Current Prescribable Content",
             "Nombres de medicamentos. Subconjunto de dominio público.",
             "https://www.nlm.nih.gov/research/umls/rxnorm/docs/prescribe.html"),
            ("Wikidata · colaboradores", "Equivalencias terminológicas; datos estructurados CC0.",
             "https://www.wikidata.org/wiki/Wikidata:Licensing"),
            ("AEMPS · CIMA", "Referencia puntual de equivalencias farmacológicas.",
             "https://cima.aemps.es/cima/publico/home.html"),
        )),
        ("Seguros y facturación", (
            ("HealthCare.gov / CuidadoDeSalud.gov", "Glosario de seguros.",
             "https://www.healthcare.gov/glossary/"),
            ("Centers for Medicare & Medicaid Services (CMS)", "Referencias de facturación y cobertura.",
             "https://www.cms.gov/"),
            ("Medicare.gov · Medicaid.gov", "Terminología de programas y prestaciones.",
             "https://www.medicare.gov/"),
        )),
        ("Legal y gobierno de Estados Unidos", (
            ("Tribunales y organismos públicos", "Fuentes federales, estatales y locales; "
             "incluye California Courts, New York Courts, USCIS, DOJ, CFPB, DOL y otras entidades.",
             "https://www.uscourts.gov/"),
            ("USAGov", "Organismos públicos, siglas y programas de asistencia.",
             "https://www.usa.gov/agency-index"),
        )),
        ("Regionalismos y expresiones", (
            ("Wikcionario · sus colaboradores", "Contenido derivado, seleccionado y adaptado; CC BY-SA 4.0. "
             "Consulta las atribuciones por entrada y los avisos específicos de origen.",
             "https://es.wiktionary.org/"),
            ("Kaikki.org / Wiktextract — Tatu Ylonen", "Extracción estructurada de Wikcionario.",
             "https://kaikki.org/eswiktionary/"),
            ("Samuel Flores-Huerta — Compendio temático de dichos o refranes (2016)",
             "Selección de expresiones tradicionales; glosas propias.",
             "https://copitarxives.fisica.unam.mx/CD0006ES/CD0006ES.pdf"),
            ("Tesoro.pr — Academia Puertorriqueña de la Lengua Española",
             "Dirección: Maia Sherwood Droz. Referencia de consulta.",
             "https://tesoro.pr/"),
            ("Diccionario del español dominicano — Instituto Guzmán Ariza de Lexicografía y Academia Dominicana de la Lengua",
             "Referencia de consulta; glosas y equivalencias propias.",
             "https://ded.igalex.org/"),
            ("ASALE — Diccionario de americanismos", "Referencia de consulta.",
             "https://www.asale.org/damer/"),
            ("Alexis Márquez Rodríguez — Muestrario de voces y frases expresivas del habla venezolana",
             "Fundación Empresas Polar. Referencia explorada durante la investigación.",
             "https://bibliofep_2.ikels.com/publicaciones/libros/muestrario-de-voces-y-frases-expresivas-del-habla-venezolana/"),
        )),
        ("Herramientas del glosario", (
            ("eSpeak NG — sus colaboradores y Jonathan Duddington", "Fonetización EN.",
             "https://github.com/espeak-ng/espeak-ng"),
            ("RapidFuzz — Max Bachmann y colaboradores", "Comparación de cadenas.",
             "https://github.com/rapidfuzz/RapidFuzz"),
            ("conjugate-esp — Jiri Mracek y colaboradores", "Generación previa del índice morfológico ES.",
             "https://github.com/jirimracek/conjugate-esp"),
        )),
    )
    for grupo, fuentes in fuentes_glosario:
        _label_ui(inner, grupo, estilo="bold", bg="#121212", fg="white",
                  wraplength=500, justify="left").pack(anchor="w", padx=40, pady=(12, 4))
        for nombre, descripcion, url in fuentes:
            enlace = _label_ui(inner, nombre, tamaño_offset=-1, estilo="bold",
                               bg="#121212", fg="#8ab4f8", wraplength=500, justify="left")
            enlace.configure(cursor="hand2")
            enlace.pack(anchor="w", padx=40, pady=(4, 0))
            enlace.bind("<Button-1>", lambda e, u=url: _abrir_url(u))
            _label_ui(inner, descripcion, tamaño_offset=-1, bg="#121212", fg="#BBBBBB",
                      wraplength=500, justify="left").pack(anchor="w", padx=40, pady=(0, 2))

    def abrir_creditos_glosario():
        ruta = _ruta_asset("assets/dictionaries/CREDITOS_GLOSARIO.txt")
        if os.path.isfile(ruta):
            try:
                os.startfile(ruta)
                return
            except OSError:
                pass
        from tkinter import messagebox
        messagebox.showinfo("Fuentes del glosario",
                            "Consulta CREDITOS_GLOSARIO.txt y los archivos de atribución en assets/dictionaries.",
                            parent=info)

    btn_fuentes = tk.Button(inner, text="Ver atribuciones y avisos de fuentes",
                            command=abrir_creditos_glosario, bg="#2A2A2A", fg="white",
                            activebackground="#3A3A3A", activeforeground="white", relief="flat",
                            padx=12, pady=5)
    _registrar_fuente_ui(btn_fuentes, tamaño_offset=-1)
    btn_fuentes.pack(pady=(12, 8))

    # 4. AGRADECIMIENTOS
    
    ttk.Separator(inner,
                  orient="horizontal").pack(fill="x",
                                            padx=40,
                                            pady=15)

    _label_ui(inner,
              "Agradecimientos",
              tamaño_offset=+2,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(10, 5))

    texto_agradecimientos = (
        "A la comunidad de intérpretes en español, que recibió este "
        "proyecto con los brazos abiertos por lo que es, quienes me expresaron "
        "sus comentarios, y me ayudaron a formar Terpi un paso a la vez. Así"
        "como a los moderadores del grupo Memeline, que no me cerraron la puerta"
        "en la cara cuando publiqué Terpi la primera vez, cuando solo era Transcriptor \n\n"
        "A los desarrolladores de Vosk, Argos, Punctuators, PortAudio "
        "y todos los proyectos de código abierto que hacen posible que "
        "una sola persona, parada en hombros de gigantes, pueda construir algo así. \n\n"
        "A la Commodore Amiga y la cultura freeware de los 90s, que no solo "
        "me dieron programas que usé y disfruté de manera gratuita, si no que me "
        "infundieron el deseo de darle a la comunidad lo que la comunidad "
        "en su momento me dió a mi, así como darme una identidad visual. \n\n"
    )
    _label_ui(inner,
              texto_agradecimientos,
              tamaño_offset=-2,
              bg="#121212",
              fg="#CCCCCC",
              justify="left",
              wraplength=500).pack(padx=40, pady=5)

    # 5. DONACIONES
    def _formatear_clabe(clabe):
        clabe = clabe.replace(" ", "")
        if len(clabe) != 18:
            return clabe
        return f"{clabe[0:4]} {clabe[4:8]} {clabe[8:12]} {clabe[12:16]} {clabe[16:18]}"

    ttk.Separator(inner, orient="horizontal").pack(fill="x", padx=40, pady=15)

    ruta_cajita = os.path.join(CARPETA_PROGRAMA, "assets", "ami_cajita.png")
    if os.path.exists(ruta_cajita):
        try:
            from PIL import Image, ImageTk
            img = Image.open(ruta_cajita)
            img.thumbnail((180, 180), Image.Resampling.LANCZOS)
            foto = ImageTk.PhotoImage(img)
            lbl = tk.Label(inner, image=foto, bg="#121212", bd=0)
            lbl.image = foto
            lbl.pack(pady=(10, 5))
        except Exception as e:
            log.warning("No se pudo cargar ami_cajita.png: %s", e)

    _label_ui(inner,
              "¿Te resultó útil Terpi?",
              tamaño_offset=+2,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(5, 5))
    _label_ui(inner,
              "Es gratis y siempre lo será. Si quieres apoyar el desarrollo:",
              tamaño_offset=-1,
              bg="#121212",
              fg="#CCCCCC").pack(pady=(0, 10))

    frame_don = tk.Frame(inner,
                         bg="#121212")
    frame_don.pack(pady=5)

    _label_ui(inner, "Transferencia directa (SPEI):",
              tamaño_offset=-1,
              bg="#121212",
              fg="#CCCCCC").pack(pady=(15, 3))

    frame_clabe = tk.Frame(inner,
                           bg="#121212")
    frame_clabe.pack(pady=3)

    _label_ui(frame_clabe, (f"CLABE: {_formatear_clabe(CLABE_DONACIONES)}", ...),
              tamaño_offset=-1,
              bg="#121212",
              fg="#E0E0E0"
              ).pack(side="left", padx=5)

    def _copiar_clabe():
        try:
            info.clipboard_clear()
            info.clipboard_append(CLABE_DONACIONES)
            btn_copiar.config(text="✅ Copiado")
            info.after(2000, lambda: btn_copiar.config(text="Copiar"))
        except Exception as e:
            log.warning("Error copiando CLABE: %s", e)

    btn_copiar = tk.Button(frame_clabe,
                           text="Copiar",
                           command=_copiar_clabe,
                           bg="#2A2A2A",
                           fg="white",
                           activebackground="#3A3A3A",
                           activeforeground="white",
                           relief="flat",
                           padx=8,
                           pady=3)
    _registrar_fuente_ui(btn_copiar,
                         tamaño_offset=-2)
    btn_copiar.pack(side="left",
                    padx=5)

    _label_ui(inner, f"Beneficiario: Ivan Santiago Cacho Cordova",
              tamaño_offset=-2,
              bg="#121212",
              fg="#888888").pack(pady=(3, 15))
    frame_don = tk.Frame(inner, bg="#121212")
        
    frame_don.pack(pady=5)

    btn_paypal = tk.Button(frame_don,
                           text="Donar con PayPal",
                           command=lambda: _abrir_url(URL_PAYPAL),
                           bg="#0070BA",
                           fg="#FFFFFF",
                           activebackground="#005EA6",
                           activeforeground="#FFFFFF",
                           relief="flat",
                           font=("Segoe UI", 10, "bold"),
                           padx=20,
                           pady=8)
    btn_paypal._color_fijo = True
    btn_paypal.pack(side="left", padx=3)

    # 6. CIERRE
    
    ttk.Separator(inner, orient="horizontal").pack(fill="x", padx=40, pady=15)

    ruta_cansada = os.path.join(CARPETA_PROGRAMA, "assets", "ami_cansada.png")
    if os.path.exists(ruta_cansada):
        try:
            from PIL import Image, ImageTk
            img = Image.open(ruta_cansada)
            img.thumbnail((320, 320), Image.Resampling.LANCZOS)
            foto = ImageTk.PhotoImage(img)
            lbl = tk.Label(inner, image=foto, bg="#121212", bd=0)
            lbl.image = foto
            lbl.pack(pady=(10, 10))
        except Exception as e:
            log.warning("No se pudo cargar ami_cansada.png: %s", e)

    _label_ui(inner,
              "The horrors persist, but so do we.",
              tamaño_offset=+1,
              estilo="italic",
              bg="#121212",
              fg="#CCCCCC").pack(pady=(5, 15))

    # 7. DESPEDIDA

    _label_ui(inner,
              "¡Gracias por usar Terpi!",
              tamaño_offset=+3,
              estilo="bold",
              bg="#121212",
              fg="white").pack(pady=(10, 20))

    btn_cerrar = tk.Button(inner,
                           text="Cerrar",
                           command=info.destroy,
                           bg="#2A2A2A",
                           fg="white",
                           activebackground="#3A3A3A",
                           activeforeground="white",
                           relief="flat",
                           padx=20, pady=6)
    
    _registrar_fuente_ui(btn_cerrar, tamaño_offset=-1)
    btn_cerrar.pack(pady=(0, 30))



    _aplicar_colores_botones(info)

# ---------------------------------------------------------------------------
# Construcción de la UI
# ---------------------------------------------------------------------------
def mostrar_bienvenida():
    if frame_bienvenida is not None:
        if not frame_bienvenida.winfo_manager():
            frame_bienvenida.place(relx=0.5,
                                   rely=0.5,
                                   anchor="center",
                                   relwidth=0.9)
            
def ocultar_bienvenida():
    if frame_bienvenida is not None:
        frame_bienvenida.place_forget()

def actualizar_bienvenida():
    if frame_bienvenida is None:
        return

    if historial or texto.get("1.0", "end-1c").strip():
        ocultar_bienvenida()
    else:
        mostrar_bienvenida()
def ocultar_panel_superior():
    frame_panel_superior.pack_forget()
    label_estado.pack_forget()
    frame_panel_inferior.pack_forget()
    btn_mostrar_flotante.place(relx=1.0,
                               rely=0.0,
                               x=-10,
                               y=10,
                               anchor="ne")


def mostrar_panel_superior():
    btn_mostrar_flotante.place_forget()
    frame_panel_superior.pack(fill="x",
                              padx=0,
                              pady=0,
                              before=scroll_texto)
    label_estado.pack(anchor="w",
                      padx=20,
                      before=texto)

    frame_panel_inferior.pack(side="bottom",
                              fill="x",
                              padx=20,
                              pady=(0, 8),
                              before=scroll_texto)


def alternar_panel_superior():
    if frame_panel_superior.winfo_ismapped():
        ocultar_panel_superior()
    else:
        mostrar_panel_superior()

# ---------------------------------------------------------------------------
# Comportamiento atajo global F8
# ---------------------------------------------------------------------------

def registrar_atajo_global():
    global _hotkey_thread

    if _hotkey_thread is not None:
        if _hotkey_thread.is_alive():
            return

    _hotkey_thread = threading.Thread(target=_bucle_atajo_global, name="AtajoGlobal", daemon=True)

    _hotkey_thread.start()

def _bucle_atajo_global():
    global _hotkey_registrado
    global _hotkey_thread_id

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    _hotkey_thread_id = (ctypes.windll.kernel32.GetCurrentThreadId())

    mensaje = wintypes.MSG()

    _hotkey_registrado = bool(user32.RegisterHotKey( None, HOTKEY_ID, MOD_NOREPEAT, VK_F8))

    if not _hotkey_registrado:
        log.warning( "No se pudo registrar F8. Error: %d", ctypes.get_last_error())
        _hotkey_thread_id = None
        return

    log.info("Atajo global F8 registrado")

    try:
        while True:
            resultado = user32.GetMessageW( ctypes.byref(mensaje), None, 0, 0)
            if resultado == 0:
                break
            if resultado == -1:
                log.error("Error en GetMessageW")
                break

            if (mensaje.message == WM_HOTKEY and mensaje.wParam == HOTKEY_ID):
                log.info("Pulsación global F8 detectada")
                cola_ui.put(("cambiar_idioma_manual",))

    finally:
        user32.UnregisterHotKey(None, HOTKEY_ID)
        _hotkey_registrado = False
        _hotkey_thread_id = None

        log.info("Atajo global liberado")

def liberar_atajo_global():
    if _hotkey_thread_id is not None:
        ctypes.windll.user32.PostThreadMessageW(_hotkey_thread_id, WM_QUIT, 0, 0)

    if _hotkey_thread is not None:
        _hotkey_thread.join(timeout=1.0)

# ---------------------------------------------------------------------------
# Interfaz principal
# ---------------------------------------------------------------------------

def construir_interfaz_principal():
    global _hover_texto
    global combo_fuente, btn_reiniciar, btn_pausa_audio, var_traduccion, chk_traduccion
    global label_estado, texto, scroll_texto
    global frame_fuente_ref, frame_toggles_ref, frame_panel_superior
    global btn_mostrar_flotante
    global frame_panel_inferior, label_atajos
    global frame_bienvenida
    global label_bienvenida, label_instrucciones
    
    _detener_creditos_carga()
    if titulo_carga is not None:
        titulo_carga.destroy()
    if mensaje_carga is not None:
        mensaje_carga.destroy()
    if gif_carga is not None:
        gif_carga.destroy()

    
    ventana.bind("<Configure>",
                 lambda e: _on_resize_ventana() if e.widget == ventana else None)
    aplicar_fondo()

    frame_panel_superior = tk.Frame(ventana,
                                    bg=_config_visual["fondo_ventana"])
    frame_panel_superior.pack(fill="x",
                              padx=0,
                              pady=0)

    frame_fuente_ref = tk.Frame(frame_panel_superior,
                                bg=_config_visual["fondo_ventana"])
    frame_fuente_ref.pack(fill="x",
                          padx=20,
                          pady=(15, 5))

    lbl_fuente = tk.Label(frame_fuente_ref,
                          text="Fuente:",
                          bg=_config_visual["fondo_ventana"],
                          fg="#BBBBBB")
    _registrar_fuente_ui(lbl_fuente,
                         tamaño_offset=0)
    lbl_fuente.pack(side="left", padx=(0, 8))

    combo_fuente = ttk.Combobox(frame_fuente_ref,
                                state="readonly",
                                width=55,
                                font=(_config_visual["fuente_ui"], 10))
    combo_fuente.pack(side="left", padx=(0, 8))

    btn_reiniciar = tk.Button(frame_fuente_ref,
                              text="🔄 Refrescar (F5)",
                              bg="#2A2A2A",
                              fg="white",
                              activebackground="#3A3A3A",
                              activeforeground="white",
                              relief="flat")
    _registrar_fuente_ui(btn_reiniciar, tamaño_offset=-1)
    btn_reiniciar.pack(side="left")

    btn_ajustes = tk.Button(frame_fuente_ref,
                            text="⚙️",
                            bg="#2A2A2A",
                            fg="white",
                            activebackground="#3A3A3A",
                            activeforeground="white",
                            relief="flat",
                            command=abrir_ventana_ajustes)
    _registrar_fuente_ui(btn_ajustes, tamaño_offset=+1)
    btn_ajustes.pack(side="left", padx=(10, 0))

    btn_ocultar = tk.Button(frame_fuente_ref,
                            text="👁 Ocultar",
                            bg="#2A2A2A",
                            fg="white",
                            activebackground="#3A3A3A",
                            activeforeground="white",
                            relief="flat",
                            command=ocultar_panel_superior)
    _registrar_fuente_ui(btn_ocultar, tamaño_offset=-1)
    btn_ocultar.pack(side="right")

    frame_toggles_ref = tk.Frame(frame_panel_superior,
                                 bg=_config_visual["fondo_ventana"])
    frame_toggles_ref.pack(fill="x",
                           padx=20,
                           pady=(5, 5))

    var_traduccion = tk.BooleanVar(value=True)
    ventana.after(15000, 
                  lambda: log.info("[PERFIL] RAM en reposo %.1f MiB", _ram_mb()))
    ventana.after(30000, informar_estado_audio)

    def alternar_traduccion():
        global TRADUCCION_ACTIVA
        TRADUCCION_ACTIVA = var_traduccion.get()
        chk_traduccion.config(text="🌐 Traducción (F6): ON" if TRADUCCION_ACTIVA else "🌐 Traducción (F6): OFF")

    chk_traduccion = tk.Checkbutton(frame_toggles_ref,
                                    text="🌐 Traducción (F6): ON",
                                    variable=var_traduccion,
                                    command=alternar_traduccion,
                                    bg=_config_visual["fondo_ventana"],
                                    fg="#BBBBBB",
                                    activebackground=_config_visual["fondo_ventana"],
                                    activeforeground="white",
                                    selectcolor="#2A2A2A",
                                    relief="flat",
                                    highlightthickness=0)
    _registrar_fuente_ui(chk_traduccion, tamaño_offset=-1)
    chk_traduccion.pack(side="left", padx=(0, 12))

    var_auto_id = tk.BooleanVar(value=_config_visual.get("deteccion_automatica_idioma", True))

    def alternar_auto_id():
        activo = var_auto_id.get()
        establecer_deteccion_automatica(activo)
        chk_auto_id.config(text="Auto ID: ON" if activo else "Auto ID: OFF")
    chk_auto_id = tk.Checkbutton(frame_toggles_ref,
                                 text="Auto ID: ON" if var_auto_id.get() else "Auto ID: OFF",
                                 variable=var_auto_id,
                                 command=alternar_auto_id,
                                 bg=_config_visual["fondo_ventana"],
                                 fg="#BBBBBB",
                                 activebackground=_config_visual["fondo_ventana"],
                                 activeforeground="white",
                                 selectcolor="#2A2A2A",
                                 relief="flat",
                                 highlightthickness=0)

    _registrar_fuente_ui(chk_auto_id, tamaño_offset=-1)
    chk_auto_id.pack(side="left", padx=(12,0))

    btn_pausa_audio = tk.Button(frame_toggles_ref,
                                text="⏸ Pausar (F9)",
                                bg="#2A2A2A", fg="white",
                                activebackground="#3A3A3A",
                                activeforeground="white",
                                relief="flat",
                                command=alternar_pausa_audio)
    _registrar_fuente_ui(btn_pausa_audio, tamaño_offset=-1)
    btn_pausa_audio.pack(side="right", padx=(8, 0))

    label_estado = tk.Label(ventana,
                            text="",
                            bg=_config_visual["fondo_ventana"],
                            fg="#888888")
    _registrar_fuente_ui(label_estado, tamaño_offset=-1)
    label_estado.pack(anchor="w", padx=20)

    #  Barra inferior

    frame_panel_inferior = tk.Frame(ventana, bg=_config_visual["fondo_ventana"])
    frame_panel_inferior.pack(side="bottom",
        fill="x",
        padx=20,
        pady=(0, 8))
    label_atajos = tk.Label(frame_panel_inferior, text=("F2: Limpiar pantalla | "
                                                        "F5: Refrescar dispositivos | "
                                                        "F6: Traducción | "
                                                        "F8: Cambiar idioma (global)"),
                            bg=_config_visual["fondo_ventana"],
                            fg=_config_visual["color_boton_fg"],
                            anchor="center")
    _registrar_fuente_ui(label_atajos,
                         tamaño_offset=-1)

    label_atajos.pack(fill="x")

    texto = tk.Text(ventana,
                    font=(_config_visual["fuente_texto"],
                          _config_visual["tamaño_texto"]),
                    wrap="word",
                    state="disabled",
                    bg=_config_visual["fondo_texto"],
                    fg="white",
                    padx=15,
                    pady=10)
    
    scroll_texto = tk.Scrollbar(ventana, command=_desplazamiento_manual)
    texto.bind("<MouseWheel>", _rueda_texto)
    texto.bind("<Button-4>", _rueda_texto)
    texto.bind("<Button-5>", _rueda_texto)
    texto.config(yscrollcommand=_actualizar_barra_scroll)
    for tecla in ("Prior", "Next", "Home", "End", "Up", "Down"):
        texto.bind(f"<{tecla}>", _tecla_scroll)
    scroll_texto.pack(side="right",
                      fill="y",
                      padx=(0, 20),
                      pady=(5, 15))
    texto.pack(fill="both",
               expand=True,
               padx=(20, 0),
               pady=(5, 15))

    texto.mark_set("parcial_inicio", "end-1c")
    texto.mark_gravity("parcial_inicio", tk.LEFT)
    texto.bind("<Configure>", _ajustar_tarjetas, add="+")
    _hover_texto = HoverLexico(ventana, texto)

    frame_bienvenida = tk.Frame(texto,
                                bg=_config_visual["fondo_texto"])
    ruta_ami_lista = _ruta_asset("assets/ami_lista.png")

    if os.path.exists(ruta_ami_lista):
        try:
            from PIL import Image, ImageTk

            with Image.open(ruta_ami_lista) as img:
                img = img.convert("RGBA")
                img.thumbnail((180, 180),
                Image.Resampling.LANCZOS)
            foto = ImageTk.PhotoImage(img)

            label_ami = tk.Label(frame_bienvenida,
                                 image=foto,
                                 bg=_config_visual["fondo_texto"],
                                 bd=0)

            label_ami.image = foto
            label_ami.pack(pady=(0 ,15))

        except Exception as e:
            log.warning("No se pudo cargar ami_lista.png  %s", e)

    label_bienvenida = tk.Label(frame_bienvenida,
                                text="¡Ami está lista!",
                                bg=_config_visual["fondo_texto"],
                                fg=_config_visual["color_ingles"])

    _registrar_fuente_ui(label_bienvenida,
                         tamaño_offset=5,
                         estilo="bold")

    label_bienvenida.pack(pady=(0 , 10))

    label_instrucciones = tk.Label(frame_bienvenida,
                                   text=("Reproduce audio en el dispositivo\n"
                                         "para comenzar a transcribir.\n"
                                         "Presiona F8 para cambiar el idioma."),
                                   bg=_config_visual["fondo_texto"],
                                   fg=_config_visual["color_parcial"],
                                   justify="center")

    _registrar_fuente_ui(label_instrucciones,
                         tamaño_offset=0)

    label_instrucciones.pack()
    mostrar_bienvenida()
    aplicar_tema_visual()

    btn_mostrar_flotante = tk.Button(ventana,
                                     text="👁",
                                     bg="#2A2A2A",
                                     fg="white",
                                     relief="flat",
                                     command=mostrar_panel_superior)
    _registrar_fuente_ui(btn_mostrar_flotante, tamaño_offset=-2)

    combo_fuente.bind("<<ComboboxSelected>>", al_cambiar_fuente)
    btn_reiniciar.config(command=refrescar_lista_dispositivos)

    ventana.bind("<space>", cambiar_idioma)
    ventana.bind("<F2>", limpiar_conversacion)
    ventana.bind("<F5>", lambda e: refrescar_lista_dispositivos())
    ventana.bind("<F6>", alternar_traduccion_teclado)
    ventana.bind("<KeyRelease-F9>", alternar_pausa_audio)
    registrar_atajo_global()

    establecer_deteccion_automatica(var_auto_id.get())

    ventana.after(0, refrescar_lista_dispositivos)
    ventana.after(TICK_PROCESAR_MS, procesar_audio)
    ventana.after(TICK_WATCHDOG_MS, vigilar_stream)
    ventana.after(TICK_BUFFER_MS, revisar_buffer)
    ventana.after(50, _procesar_cola_ui)


# ---------------------------------------------------------------------------
# Cierre de app
# ---------------------------------------------------------------------------
def _cerrar_aplicacion():
    log.info("Cerrando Terpi...")
    try:
        try:
            _config_visual["geometria_ventana"] = ventana.geometry()
        except Exception as e:
            log.warning("No se pudo leer la geometría: %s", e)

        try:
            for job in ventana.tk.call("after", "info"):
                ventana.after_cancel(job)
        except Exception:
            pass

        cerrar_stream()

        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                break

        for entrada in historial: _cancelar_lexico(entrada)
        if _servicio_lexico is not None: _servicio_lexico.cerrar()
        _executor.shutdown(wait=False, cancel_futures=True)
        _executor_voxlingua.shutdown(wait=False, cancel_futures=False)

        liberar_atajo_global()
        guardar_configuracion()
    except Exception as e:
        log.exception("Error durante el cierre: %s", e)
    finally:
        try:
            ventana.destroy()
        except Exception:
            pass
        os._exit(0)


ventana.protocol("WM_DELETE_WINDOW", _cerrar_aplicacion)


# ---------------------------------------------------------------------------
# Inicio
# ---------------------------------------------------------------------------

hilo_carga = threading.Thread(target=proceso_de_carga, daemon=True)
hilo_carga.start()

ventana.mainloop()
