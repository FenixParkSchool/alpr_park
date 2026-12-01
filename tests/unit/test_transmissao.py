import http.client
import json
import socket

import numpy as np
import pytest

from experiments.transmissao import Transmissao

ORIGEM = "http://localhost:5173"


@pytest.fixture
def transmissao():
    t = Transmissao(porta=0, origens=(ORIGEM,))
    yield t
    t.fechar()


def _get(t: Transmissao, rota: str, origem: str | None = None) -> http.client.HTTPResponse:
    conn = http.client.HTTPConnection("127.0.0.1", t.porta, timeout=3)
    conn.request("GET", rota, headers={"Origin": origem} if origem else {})
    return conn.getresponse()


def test_status_publicado_com_cors_para_origem_permitida(transmissao):
    transmissao.publicar_status({"online": True, "ultimo": {"seq": 1, "placa": "SNC1A23", "idEventoAlpr": 123}})
    r = _get(transmissao, "/status.json", ORIGEM)
    assert r.status == 200
    assert r.getheader("Access-Control-Allow-Origin") == ORIGEM
    assert r.getheader("Cache-Control") == "no-store"
    assert json.loads(r.read())["ultimo"]["idEventoAlpr"] == 123


def test_status_antes_da_primeira_placa(transmissao):
    assert json.loads(_get(transmissao, "/status.json").read()) == {"online": True, "ultimo": None}


def test_origem_fora_da_lista_nao_recebe_cors(transmissao):
    r = _get(transmissao, "/status.json", "https://outro-site.example")
    assert r.status == 200 and r.getheader("Access-Control-Allow-Origin") is None


def test_video_mjpeg_entrega_jpeg(transmissao):
    transmissao.publicar_quadro(np.zeros((10, 10, 3), np.uint8))
    r = _get(transmissao, "/video.mjpg")
    assert r.status == 200
    assert r.getheader("Content-Type").startswith("multipart/x-mixed-replace")
    inicio = r.read(200)
    assert inicio.startswith(b"--quadro\r\nContent-Type: image/jpeg")
    assert b"\xff\xd8" in inicio  # marcador de início do JPEG
    r.close()


def test_rota_desconhecida_404(transmissao):
    assert _get(transmissao, "/qualquer").status == 404


def test_porta_ocupada_da_erro(transmissao):
    with pytest.raises(OSError):
        Transmissao(porta=transmissao.porta)


def test_fechar_libera_a_porta():
    t = Transmissao(porta=0)
    t.publicar_quadro(np.zeros((10, 10, 3), np.uint8))
    r = _get(t, "/video.mjpg")  # cliente do vídeo conectado não pode travar o fechamento
    r.read(50)
    porta = t.porta
    t.fechar()
    with socket.socket() as s:
        s.bind(("127.0.0.1", porta))
