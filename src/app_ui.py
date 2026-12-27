"""
UI de chat (Streamlit) sobre el orquestador, el único punto de entrada (OpenAI-compatible).

Cada turno manda SOLO el mensaje nuevo con x_conversation_id: el historial lo pone el
orquestador desde la memoria (contrato de memoria, 4.1). La UI no conoce ni manda user_id.
st.session_state guarda solo lo que se muestra en pantalla.

Arriba, lógica pura (testeable sin Streamlit, ver tests/test_app_ui.py); abajo, main() con la
parte visual. Streamlit ejecuta el script como "__main__"; importarlo como módulo no levanta
la UI ni importa streamlit. Todo en un archivo porque Dockerfile.client copia solo este.
Sin logs: ni contenido de mensajes ni URLs internas.
"""
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Optional

import requests

API_URL_DEFAULT = "http://127.0.0.1:8002/v1/chat/completions"
TIMEOUT_DEFAULT_S = 120.0
# /health y /v1/models: respuestas inmediatas del orquestador, no pasan por el modelo.
TIMEOUT_CONSULTA_S = 5.0

# Mismo patrón que src/cli.py y el orquestador (x_conversation_id). fullmatch, sin anclas.
ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")
# Métricas de x_metrics que informan los proveedores, en este orden; solo se muestran las presentes.
METRICAS = ("latency_s", "tokens_per_s", "vram_peak_mb", "vram_reserved_mb")


@dataclass
class Resultado:
    """Resultado de un turno: texto y línea de métricas, o un error de una línea."""
    texto: Optional[str] = None
    metricas: Optional[str] = None
    error: Optional[str] = None


# ---------- Configuración ----------

def urls_desde_entorno(entorno: dict[str, str]) -> tuple[str, str]:
    """(URL de chat, URL base del orquestador). API_URL es la URL completa de /v1/chat/completions."""
    chat_url = entorno.get("API_URL") or API_URL_DEFAULT
    base = chat_url.rsplit("/v1/", 1)[0]
    return chat_url, base


def timeout_desde_entorno(entorno: dict[str, str]) -> float:
    """DEFAULT_TIMEOUT en segundos (default 120). Inválido o <= 0 es un error de configuración."""
    valor = entorno.get("DEFAULT_TIMEOUT")
    if not valor:
        return TIMEOUT_DEFAULT_S
    try:
        timeout = float(valor)
    except ValueError:
        raise ValueError("DEFAULT_TIMEOUT no es un número de segundos.")
    if timeout <= 0:
        raise ValueError("DEFAULT_TIMEOUT debe ser mayor que 0.")
    return timeout


# ---------- Identificador de conversación ----------

def nuevo_conversation_id() -> str:
    """uuid4 en hex: 32 caracteres [0-9a-f], dentro del patrón."""
    return uuid.uuid4().hex


def es_id_valido(valor: Any) -> bool:
    return isinstance(valor, str) and ID_PATTERN.fullmatch(valor) is not None


# ---------- Pedido ----------

def armar_payload(texto: str, conversation_id: str, modelo: Optional[str] = None) -> dict[str, Any]:
    """Exactamente un mensaje user y x_conversation_id. Nunca user_id, historial ni stream."""
    if not es_id_valido(conversation_id):
        raise ValueError("Identificador de conversación inválido.")
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": texto}],
        "x_conversation_id": conversation_id,
    }
    if modelo:
        payload["model"] = modelo
    return payload


# ---------- Respuestas ----------

def describir_error(resp: Any) -> str:
    """HTTP status + error.code + error.message en una línea. Nunca el cuerpo crudo."""
    try:
        data = resp.json()
    except ValueError:
        data = None
    error = data.get("error") if isinstance(data, dict) else None
    if not isinstance(error, dict):
        return f"HTTP {resp.status_code}: el orquestador respondió sin un error reconocible."
    code = error.get("code") or "sin code"
    message = error.get("message") or "sin mensaje"
    # Una línea: el message lo arma el servicio, pero por las dudas sin saltos.
    return " ".join(f"HTTP {resp.status_code} {code}: {message}".split())


def describir_fallo_de_conexion(exc: BaseException, timeout: float) -> str:
    """Sin URL: puede ser interna (DNS de Docker)."""
    if isinstance(exc, requests.Timeout):
        return f"El orquestador no respondió en {timeout:g} s."
    if isinstance(exc, requests.ConnectionError):
        return "No se pudo conectar con el orquestador. ¿Está levantado?"
    return f"Falló el pedido al orquestador ({type(exc).__name__})."


def linea_de_metricas(latencia_s: float, data: dict[str, Any]) -> str:
    """Tiempo total, usage y las x_metrics presentes; solo lo que exista."""
    partes = [f"total {latencia_s:.2f} s"]
    usage = data.get("usage")
    if isinstance(usage, dict):
        tokens = [f"{k} {usage[k]}" for k in ("prompt_tokens", "completion_tokens") if k in usage]
        if tokens:
            partes.append(", ".join(tokens))
    metricas = data.get("x_metrics")
    if isinstance(metricas, dict):
        presentes = [f"{k}={metricas[k]}" for k in METRICAS if k in metricas]
        if presentes:
            partes.append(" ".join(presentes))
    memoria = data.get("x_memory")
    if isinstance(memoria, dict) and "status" in memoria:
        partes.append(f"memoria {memoria['status']}")
    return " · ".join(partes)


def interpretar_respuesta(resp: Any, latencia_s: float) -> Resultado:
    if not 200 <= resp.status_code < 300:
        return Resultado(error=describir_error(resp))
    try:
        data = resp.json()
    except ValueError:
        return Resultado(error=f"HTTP {resp.status_code}: la respuesta no es JSON.")
    try:
        texto = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return Resultado(error=f"HTTP {resp.status_code}: la respuesta no trae choices[0].message.content.")
    if not isinstance(texto, str):
        return Resultado(error=f"HTTP {resp.status_code}: choices[0].message.content no es texto.")
    return Resultado(texto=texto, metricas=linea_de_metricas(latencia_s, data))


# ---------- Llamadas HTTP (sesión inyectable) ----------

def enviar_turno(session: Any, chat_url: str, payload: dict[str, Any], timeout: float) -> Resultado:
    inicio = time.perf_counter()
    try:
        resp = session.post(chat_url, json=payload, timeout=timeout)
    except requests.RequestException as e:
        return Resultado(error=describir_fallo_de_conexion(e, timeout))
    return interpretar_respuesta(resp, time.perf_counter() - inicio)


def obtener_modelos(session: Any, base_url: str) -> tuple[list[str], Optional[str]]:
    """(ids, None) o ([], aviso). Sin nombres hardcodeados."""
    try:
        resp = session.get(base_url + "/v1/models", timeout=TIMEOUT_CONSULTA_S)
    except requests.RequestException as e:
        return [], describir_fallo_de_conexion(e, TIMEOUT_CONSULTA_S)
    if not 200 <= resp.status_code < 300:
        return [], describir_error(resp)
    try:
        data = resp.json()
    except ValueError:
        return [], f"HTTP {resp.status_code}: /v1/models no devolvió JSON."
    modelos = data.get("data") if isinstance(data, dict) else None
    if not isinstance(modelos, list):
        return [], "/v1/models no trae una lista en 'data'."
    ids = [m["id"] for m in modelos if isinstance(m, dict) and isinstance(m.get("id"), str)]
    if not ids:
        return [], "El orquestador no informa ningún modelo."
    return ids, None


def estado_del_orquestador(session: Any, base_url: str) -> Optional[str]:
    """status del cuerpo de /health, o None si no responde."""
    try:
        cuerpo = session.get(base_url + "/health", timeout=TIMEOUT_CONSULTA_S).json()
    except (requests.RequestException, ValueError):
        return None
    estado = cuerpo.get("status") if isinstance(cuerpo, dict) else None
    return estado if isinstance(estado, str) else None


def procesar_turno(
    session: Any,
    chat_url: str,
    en_pantalla: list[dict[str, Any]],
    texto: str,
    conversation_id: str,
    modelo: Optional[str],
    timeout: float,
) -> Resultado:
    """
    Manda el turno y agrega a en_pantalla el mensaje del usuario y la respuesta (o el error).
    en_pantalla es solo para mostrar: nunca se reenvía. Un turno fallido no borra lo anterior.
    """
    en_pantalla.append({"role": "user", "content": texto})
    resultado = enviar_turno(session, chat_url, armar_payload(texto, conversation_id, modelo), timeout)
    if resultado.error is not None:
        en_pantalla.append({"role": "assistant", "error": resultado.error})
    else:
        en_pantalla.append({"role": "assistant", "content": resultado.texto, "metricas": resultado.metricas})
    return resultado


# ---------- Parte Streamlit ----------

def mostrar(st: Any, mensaje: dict[str, Any]) -> None:
    with st.chat_message(mensaje["role"]):
        if "error" in mensaje:
            st.error(mensaje["error"])
        else:
            st.markdown(mensaje["content"])
            if mensaje.get("metricas"):
                st.caption(mensaje["metricas"])


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Chat multi-modelo", page_icon="💬", layout="centered")
    st.title("💬 Chat multi-modelo")
    st.caption("Habla con el orquestador, que enruta cada pedido al modelo elegido y guarda la conversación.")

    chat_url, base_url = urls_desde_entorno(dict(os.environ))
    try:
        timeout = timeout_desde_entorno(dict(os.environ))
    except ValueError as e:
        st.error(str(e))
        st.stop()

    if "session" not in st.session_state:
        st.session_state.session = requests.Session()
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = nuevo_conversation_id()
    if "en_pantalla" not in st.session_state:
        st.session_state.en_pantalla = []
    session = st.session_state.session

    with st.sidebar:
        st.header("⚙️ Configuración")
        estado = estado_del_orquestador(session, base_url)
        if estado == "ready":
            st.info("Orquestador: **listo**")
        elif estado:
            st.warning(f"Orquestador: **{estado}**")
        else:
            st.error("Orquestador no disponible")

        modelos, aviso = obtener_modelos(session, base_url)
        if aviso:
            st.warning(f"No se pudo obtener la lista de modelos: {aviso}")
        # Sin modelos el selector queda deshabilitado y el pedido va sin "model" (DEFAULT_MODEL del orquestador).
        modelo = st.selectbox("Modelo", modelos, disabled=not modelos)

        if st.button("🆕 Nueva conversación", use_container_width=True):
            st.session_state.conversation_id = nuevo_conversation_id()
            st.session_state.en_pantalla = []
            st.rerun()
        st.caption(f"Conversación: `{st.session_state.conversation_id}`")

    for mensaje in st.session_state.en_pantalla:
        mostrar(st, mensaje)

    if texto := st.chat_input("Escribí tu mensaje aquí..."):
        en_pantalla = st.session_state.en_pantalla
        # El mensaje del usuario se ve antes de esperar la respuesta.
        mostrar(st, {"role": "user", "content": texto})
        with st.spinner("Generando respuesta..."):
            procesar_turno(session, chat_url, en_pantalla, texto, st.session_state.conversation_id, modelo, timeout)
        mostrar(st, en_pantalla[-1])


if __name__ == "__main__":
    main()
