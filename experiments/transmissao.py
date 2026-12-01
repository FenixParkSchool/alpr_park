"""Servidor local do vídeo e do status da demo da portaria (tela do vigilante com ?camera=local).

A webcam USB só abre em um programa por vez, então quem lê a câmera continua sendo o Python
(experiments/demo_portaria.py). Este módulo só republica o que a demo já desenhou:

  GET /video.mjpg    vídeo MJPEG (multipart/x-mixed-replace), direto num <img> do site
  GET /status.json   última leitura e a resposta da API, com o idEventoAlpr gravado no banco

Escuta só em 127.0.0.1 (nunca 0.0.0.0) e usa apenas a biblioteca padrão. O CORS libera só as
origens do site (publicado e local); o <img> do vídeo não precisa de CORS.
"""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

ORIGENS_PADRAO = (
    "https://front-park.felipesantosten.workers.dev",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
FPS_MAX = 15
QUALIDADE_JPEG = 80


class _Servidor(ThreadingHTTPServer):
    daemon_threads = True
    # No Windows, SO_REUSEADDR deixa dois programas abrirem a mesma porta sem erro: aí a 2ª demo
    # "funcionaria" sem receber nada. Sem ele, porta ocupada vira OSError na hora.
    allow_reuse_address = sys.platform != "win32"


class Transmissao:
    """Guarda o último quadro (JPEG) e o último status e os serve por HTTP numa thread própria.

    `porta=0` escolhe uma porta livre (testes); a porta real fica em `self.porta`.
    """

    def __init__(self, porta: int = 8765, origens: tuple[str, ...] = ORIGENS_PADRAO, fps_max: int = FPS_MAX):
        self.origens = frozenset(origens)
        self.intervalo = 1 / fps_max
        self._cond = threading.Condition()
        self._jpeg: bytes | None = None
        self._n_quadro = 0  # cresce a cada quadro: cada cliente sabe se já mandou o atual
        self._status = json.dumps({"online": True, "ultimo": None}).encode()
        self._aberta = True

        handler = type("Handler", (_Handler,), {"transmissao": self})
        self._servidor = _Servidor(("127.0.0.1", porta), handler)  # OSError se a porta estiver ocupada
        self.porta = self._servidor.server_address[1]
        self._thread = threading.Thread(target=self._servidor.serve_forever, name="transmissao", daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.porta}"

    def publicar_quadro(self, bgr: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, QUALIDADE_JPEG])
        if not ok:
            return
        with self._cond:
            self._jpeg = buf.tobytes()
            self._n_quadro += 1
            self._cond.notify_all()

    def publicar_status(self, status: dict) -> None:
        # Serializa aqui: o handler só copia bytes, e quem publicou pode mexer no dict depois.
        dados = json.dumps(status, ensure_ascii=False, default=str).encode("utf-8")
        with self._cond:
            self._status = dados

    def status_atual(self) -> bytes:
        with self._cond:
            return self._status

    def esperar_quadro(self, visto: int, timeout: float) -> tuple[bool, bytes | None, int]:
        """Espera um quadro diferente de `visto`. Devolve (aberta, jpeg, numero)."""
        with self._cond:
            self._cond.wait_for(lambda: not self._aberta or (self._jpeg is not None and self._n_quadro != visto), timeout)
            return self._aberta, self._jpeg, self._n_quadro

    def fechar(self) -> None:
        with self._cond:
            self._aberta = False
            self._cond.notify_all()  # libera os clientes do vídeo que estão esperando quadro
        self._servidor.shutdown()
        self._servidor.server_close()
        self._thread.join(timeout=2)


class _Handler(BaseHTTPRequestHandler):
    transmissao: Transmissao  # preenchido pela subclasse criada em Transmissao.__init__

    def log_message(self, format, *args):  # noqa: A002 - assinatura da classe base
        pass  # não poluir o terminal da demo

    def _cors(self) -> None:
        origem = self.headers.get("Origin")
        if origem and origem in self.transmissao.origens:
            self.send_header("Access-Control-Allow-Origin", origem)
            self.send_header("Vary", "Origin")
            # Chrome (acesso à rede local): site público pedindo algo em 127.0.0.1
            if self.headers.get("Access-Control-Request-Private-Network"):
                self.send_header("Access-Control-Allow-Private-Network", "true")

    def do_OPTIONS(self):  # noqa: N802 - nome exigido pelo http.server
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET")
        self.end_headers()

    def do_GET(self):  # noqa: N802
        rota = self.path.split("?", 1)[0]
        if rota == "/status.json":
            self._status()
        elif rota == "/video.mjpg":
            self._video()
        else:
            self.send_error(404)

    def _status(self) -> None:
        corpo = self.transmissao.status_atual()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        self.wfile.write(corpo)

    def _video(self) -> None:
        t = self.transmissao
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=quadro")
        self.send_header("Cache-Control", "no-store")
        self._cors()
        self.end_headers()
        visto = -1
        try:
            while True:
                aberta, jpeg, n = t.esperar_quadro(visto, timeout=2)
                if not aberta:
                    break
                if jpeg is None or n == visto:
                    continue  # 2 s sem quadro novo (vídeo parado): segue esperando
                visto = n
                enviado = time.perf_counter()
                self.wfile.write(
                    b"--quadro\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg) + jpeg + b"\r\n"
                )
                self.wfile.flush()
                folga = t.intervalo - (time.perf_counter() - enviado)
                if folga > 0:
                    time.sleep(folga)  # no máximo ~15 quadros/s por cliente
        except (ConnectionError, TimeoutError):
            pass  # o navegador fechou a aba ou trocou o src: encerra só este cliente
