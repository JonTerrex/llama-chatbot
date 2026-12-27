"""Verifica la lógica pura de la UI (src/app_ui.py) sin Streamlit ni red real: sesión HTTP inyectada."""
import subprocess
import sys
from pathlib import Path

import pytest
import requests

from src import app_ui

CHAT = "http://127.0.0.1:8002/v1/chat/completions"
BASE = "http://127.0.0.1:8002"


# ---------- Dobles ----------

class RespuestaFalsa:
    def __init__(self, status_code=200, cuerpo=None, json_invalido=False):
        self.status_code = status_code
        self._cuerpo = cuerpo
        self._json_invalido = json_invalido

    def json(self):
        if self._json_invalido:
            raise ValueError("no es JSON")
        return self._cuerpo


class SesionFalsa:
    """Devuelve respuestas (o lanza excepciones) en orden y registra los pedidos."""

    def __init__(self, *respuestas):
        self.respuestas = list(respuestas)
        self.pedidos = []

    def _responder(self, metodo, url, **kwargs):
        self.pedidos.append({"metodo": metodo, "url": url, **kwargs})
        r = self.respuestas.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r

    def get(self, url, **kwargs):
        return self._responder("get", url, **kwargs)

    def post(self, url, **kwargs):
        return self._responder("post", url, **kwargs)


def respuesta_chat(texto="hola", x_metrics=None, x_memory=None, usage=True):
    cuerpo = {"choices": [{"index": 0, "message": {"role": "assistant", "content": texto}, "finish_reason": "stop"}]}
    if usage:
        cuerpo["usage"] = {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}
    if x_metrics is not None:
        cuerpo["x_metrics"] = x_metrics
    if x_memory is not None:
        cuerpo["x_memory"] = x_memory
    return RespuestaFalsa(200, cuerpo)


def error(status, code, message="mensaje del servicio"):
    return RespuestaFalsa(status, {"error": {"message": message, "type": "t", "param": None, "code": code}})


# ---------- Identificador ----------

def test_id_generado_cumple_el_patron_y_es_unico():
    ids = {app_ui.nuevo_conversation_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(app_ui.ID_PATTERN.fullmatch(i) for i in ids)


@pytest.mark.parametrize("valor,valido", [
    ("a", True), ("A" * 64, True), ("cli-ab_12", True),
    ("", False), ("x" * 65, False), ("con espacio", False), ("abc\n", False), ("no/valido", False), (None, False),
])
def test_validacion_del_id(valor, valido):
    assert app_ui.es_id_valido(valor) is valido


# ---------- Payload ----------

def test_payload_lleva_exactamente_un_mensaje_user_y_el_id():
    payload = app_ui.armar_payload("hola", "conv-1")
    assert payload == {"messages": [{"role": "user", "content": "hola"}], "x_conversation_id": "conv-1"}


def test_payload_con_modelo():
    assert app_ui.armar_payload("hola", "conv-1", "mock")["model"] == "mock"


def test_payload_sin_modelo_no_manda_model():
    assert "model" not in app_ui.armar_payload("hola", "conv-1", None)


@pytest.mark.parametrize("modelo", [None, "mock"])
def test_payload_nunca_lleva_user_id_ni_stream(modelo):
    payload = app_ui.armar_payload("hola", "conv-1", modelo)
    assert "user_id" not in payload
    assert "stream" not in payload
    assert set(payload) <= {"messages", "x_conversation_id", "model"}


def test_payload_con_id_invalido_falla_antes_de_la_red():
    with pytest.raises(ValueError):
        app_ui.armar_payload("hola", "con espacio")


# ---------- Turnos ----------

def test_dos_turnos_no_reenvian_el_historial_y_reusan_el_id():
    sesion = SesionFalsa(respuesta_chat("r1"), respuesta_chat("r2"))
    en_pantalla = []
    app_ui.procesar_turno(sesion, CHAT, en_pantalla, "primero", "conv-1", None, 120)
    app_ui.procesar_turno(sesion, CHAT, en_pantalla, "segundo", "conv-1", None, 120)
    c1, c2 = (p["json"] for p in sesion.pedidos)
    assert c1["messages"] == [{"role": "user", "content": "primero"}]
    assert c2["messages"] == [{"role": "user", "content": "segundo"}]
    assert c1["x_conversation_id"] == c2["x_conversation_id"] == "conv-1"
    assert all(p["url"] == CHAT and p["timeout"] == 120 for p in sesion.pedidos)
    # En pantalla sí quedan los cuatro mensajes.
    assert [m["role"] for m in en_pantalla] == ["user", "assistant", "user", "assistant"]


def test_turno_ok_guarda_texto_y_metricas_en_pantalla():
    sesion = SesionFalsa(respuesta_chat("respuesta", x_metrics={"latency_s": 1.2}))
    en_pantalla = []
    resultado = app_ui.procesar_turno(sesion, CHAT, en_pantalla, "hola", "c", "mock", 120)
    assert resultado.error is None
    assert en_pantalla[1]["content"] == "respuesta"
    assert "latency_s=1.2" in en_pantalla[1]["metricas"]
    assert sesion.pedidos[0]["json"]["model"] == "mock"


def test_turno_fallido_no_borra_la_conversacion_en_pantalla():
    sesion = SesionFalsa(respuesta_chat("r1"), error(503, "provider_unavailable"), respuesta_chat("r3"))
    en_pantalla = []
    for texto in ("uno", "dos", "tres"):
        app_ui.procesar_turno(sesion, CHAT, en_pantalla, texto, "c", None, 120)
    assert len(en_pantalla) == 6
    assert en_pantalla[1]["content"] == "r1"
    assert en_pantalla[2] == {"role": "user", "content": "dos"}
    assert en_pantalla[3]["error"].startswith("HTTP 503 provider_unavailable")
    assert en_pantalla[5]["content"] == "r3"
    # El error no se reenvía: el tercer pedido sigue teniendo un solo mensaje.
    assert sesion.pedidos[2]["json"]["messages"] == [{"role": "user", "content": "tres"}]


# ---------- Errores de la especificación (punto 5) ----------

@pytest.mark.parametrize("status,code", [
    (400, "context_length_exceeded"),
    (503, "provider_unavailable"),
    (503, "insufficient_vram"),
    (503, "memory_unavailable"),
    (502, "provider_error"),
])
def test_error_del_orquestador_en_una_linea(status, code):
    sesion = SesionFalsa(error(status, code, "Texto del servicio."))
    resultado = app_ui.enviar_turno(sesion, CHAT, app_ui.armar_payload("hola", "c"), 120)
    assert resultado.texto is None
    assert resultado.error == f"HTTP {status} {code}: Texto del servicio."
    assert "\n" not in resultado.error


def test_orquestador_inalcanzable():
    sesion = SesionFalsa(requests.ConnectionError("detalle interno http://orchestrator:8000"))
    resultado = app_ui.enviar_turno(sesion, CHAT, app_ui.armar_payload("hola", "c"), 120)
    assert resultado.error == "No se pudo conectar con el orquestador. ¿Está levantado?"
    # Sin URL interna ni detalle de la excepción.
    assert "orchestrator" not in resultado.error and "http" not in resultado.error


def test_timeout_del_orquestador():
    sesion = SesionFalsa(requests.ReadTimeout())
    resultado = app_ui.enviar_turno(sesion, CHAT, app_ui.armar_payload("hola", "c"), 30)
    assert resultado.error == "El orquestador no respondió en 30 s."


def test_error_sin_cuerpo_reconocible_no_vuelca_el_cuerpo():
    sesion = SesionFalsa(RespuestaFalsa(500, {"detail": "CUERPO-CRUDO"}))
    resultado = app_ui.enviar_turno(sesion, CHAT, app_ui.armar_payload("hola", "c"), 120)
    assert resultado.error == "HTTP 500: el orquestador respondió sin un error reconocible."
    assert "CUERPO-CRUDO" not in resultado.error


def test_error_con_cuerpo_no_json():
    sesion = SesionFalsa(RespuestaFalsa(502, json_invalido=True))
    resultado = app_ui.enviar_turno(sesion, CHAT, app_ui.armar_payload("hola", "c"), 120)
    assert resultado.error.startswith("HTTP 502:")


def test_message_con_saltos_queda_en_una_linea():
    sesion = SesionFalsa(error(400, "invalid_request", "linea uno\nlinea dos"))
    resultado = app_ui.enviar_turno(sesion, CHAT, app_ui.armar_payload("hola", "c"), 120)
    assert resultado.error == "HTTP 400 invalid_request: linea uno linea dos"


@pytest.mark.parametrize("respuesta", [
    RespuestaFalsa(200, json_invalido=True),
    RespuestaFalsa(200, {"object": "chat.completion"}),
    RespuestaFalsa(200, {"choices": [{"message": {"content": None}}]}),
])
def test_respuesta_2xx_mal_formada_es_error(respuesta):
    resultado = app_ui.enviar_turno(SesionFalsa(respuesta), CHAT, app_ui.armar_payload("hola", "c"), 120)
    assert resultado.texto is None
    assert resultado.error.startswith("HTTP 200:")


# ---------- Métricas ----------

def test_metricas_solo_las_presentes():
    data = respuesta_chat(x_metrics={"latency_s": 1.5, "tokens_per_s": 30.1, "vram_peak_mb": 6000, "otra": 1},
                          x_memory={"status": "saved"}).json()
    assert app_ui.linea_de_metricas(2.0, data) == (
        "total 2.00 s · prompt_tokens 12, completion_tokens 3 · "
        "latency_s=1.5 tokens_per_s=30.1 vram_peak_mb=6000 · memoria saved"
    )


def test_metricas_sin_usage_ni_extras():
    assert app_ui.linea_de_metricas(0.5, respuesta_chat(usage=False).json()) == "total 0.50 s"


# ---------- Modelos ----------

def test_modelos_del_orquestador():
    sesion = SesionFalsa(RespuestaFalsa(200, {"object": "list", "data": [{"id": "mock"}, {"id": "llama3-8b-local"}]}))
    assert app_ui.obtener_modelos(sesion, BASE) == (["mock", "llama3-8b-local"], None)
    assert sesion.pedidos[0]["url"] == BASE + "/v1/models"
    assert sesion.pedidos[0]["timeout"] == app_ui.TIMEOUT_CONSULTA_S


@pytest.mark.parametrize("respuesta", [
    requests.ConnectionError(),
    error(500, "internal_error"),
    RespuestaFalsa(200, json_invalido=True),
    RespuestaFalsa(200, {"data": "no es lista"}),
    RespuestaFalsa(200, {"data": []}),
])
def test_modelos_si_falla_devuelve_lista_vacia_y_aviso(respuesta):
    modelos, aviso = app_ui.obtener_modelos(SesionFalsa(respuesta), BASE)
    assert modelos == []
    assert aviso


# ---------- Estado ----------

@pytest.mark.parametrize("respuesta,esperado", [
    (RespuestaFalsa(200, {"status": "ready"}), "ready"),
    (RespuestaFalsa(200, {"status": "loading"}), "loading"),
    (RespuestaFalsa(200, json_invalido=True), None),
    (requests.ConnectionError(), None),
])
def test_estado_del_orquestador(respuesta, esperado):
    assert app_ui.estado_del_orquestador(SesionFalsa(respuesta), BASE) == esperado


# ---------- Configuración ----------

def test_urls_por_defecto_y_desde_api_url():
    assert app_ui.urls_desde_entorno({}) == (CHAT, BASE)
    assert app_ui.urls_desde_entorno({"API_URL": "http://orchestrator:8000/v1/chat/completions"}) == (
        "http://orchestrator:8000/v1/chat/completions", "http://orchestrator:8000")


def test_timeout_por_defecto_y_configurable():
    assert app_ui.timeout_desde_entorno({}) == 120.0
    assert app_ui.timeout_desde_entorno({"DEFAULT_TIMEOUT": "130"}) == 130.0


@pytest.mark.parametrize("valor", ["mucho", "0", "-5"])
def test_timeout_invalido_es_error_de_configuracion(valor):
    with pytest.raises(ValueError):
        app_ui.timeout_desde_entorno({"DEFAULT_TIMEOUT": valor})


# ---------- Import ----------

def test_importar_la_ui_no_importa_streamlit_ni_la_levanta():
    # En un proceso aparte: con None en sys.modules, un "import streamlit" de nivel de módulo falla.
    codigo = "import sys\nsys.modules['streamlit'] = None\nimport src.app_ui\n"
    raiz = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, cwd=raiz)
    assert r.returncode == 0, r.stderr
