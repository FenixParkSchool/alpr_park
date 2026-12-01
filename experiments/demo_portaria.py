"""Demonstração da portaria: webcam -> reconhecimento da placa -> API (Back_park) -> resposta na tela.

Feito para apresentar o projeto sem câmera de rede: a webcam do notebook lê placas IMPRESSAS
(experiments/folha_placas.py --placas ...), cada leitura votada vai para o POST /eventos-alpr e a
janela mostra o que o sistema respondeu: funcionário, visita com reserva, não cadastrada...
A mesma leitura também aparece na tela do vigilante do site (painel "Leituras da câmera").
Com --stream, o vídeo e o status também vão para o site: tela-vigilante.html?camera=local mostra a
câmera ao vivo e confere no banco o evento que a API gravou (experiments/transmissao.py).

Usa o mesmo caminho do serviço (app/main.py): detector + OCR do modo fpo, limiares, votação
entre quadros, deduplicação e BackendClient. Só a janela e o envio em segundo plano são daqui.

Uso (com BACKEND_URL e BACKEND_API_KEY no .env):
  .venv\\Scripts\\python.exe -m experiments.demo_portaria                 (webcam 0)
  .venv\\Scripts\\python.exe -m experiments.demo_portaria 1 --dshow --largura 1280 --altura 720
  .venv\\Scripts\\python.exe -m experiments.demo_portaria --backend-url http://localhost:3000
  .venv\\Scripts\\python.exe -m experiments.demo_portaria video.mp4 --sem-janela   (teste sem tela)
  .venv\\Scripts\\python.exe -m experiments.demo_portaria 0 --dshow --largura 1280 --altura 720 --stream --sem-janela
      (vídeo só no site: abra tela-vigilante.html?camera=local; Ctrl+C encerra)
Teclas: q/Esc (ou o X da janela) sai, s salva o quadro em experiments/webcam/.

Mostra a placa completa de propósito (ferramenta de demonstração; use placas impressas).
"""

import argparse
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.camera.source import CameraSource
from app.config import get_settings
from app.recognition.fpo_reader import FastPlateReader
from app.recognition.plate_format import normalize_plate
from app.recognition.tf_models import TfPlateDetector
from app.schemas.events import PlateEvent
from app.schemas.recognition import PlateObservation
from app.services.backend_client import BackendClient, BackendError, BackendRejected
from app.services.deduplicator import Deduplicator
from app.services.pipeline import RecognitionPipeline
from app.services.voter import PlateVoter
from experiments.transmissao import ORIGENS_PADRAO, Transmissao
from experiments.webcam_placas import abrir_captura

SAIDA = Path("experiments/webcam")
# Limiar do OCR medido na webcam com placas impressas (18/11: 0 leituras erradas aceitas com 0.97).
OCR_MIN_DEMO = 0.97
JANELA = "ParkSchool - portaria (q sai, s salva)"

VERDE, AMBAR, VERMELHO, CINZA, AZUL = (22, 150, 70), (215, 140, 0), (200, 40, 40), (90, 90, 90), (40, 90, 170)
FONTES = (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf")


@dataclass
class Resultado:
    """Uma placa enviada e o que a API respondeu. Preenchido pela thread de envio."""

    placa: str
    instante: datetime
    seq: int  # cresce a cada envio: o site percebe leitura nova mesmo com a placa repetida
    pronto: bool = False
    autorizado: bool = False
    cadastrada: bool = False
    erro: bool = False
    mensagem: str = "consultando a API..."
    id_evento: int | None = None  # idEventoAlpr gravado no banco (prova de que a API recebeu)

    def como_dict(self) -> dict:
        """Formato do campo `ultimo` do /status.json (camelCase, como o site espera)."""
        pronto = self.pronto  # lido antes: a thread de envio marca `pronto` por último
        return {
            "seq": self.seq,
            "placa": self.placa,
            "instante": self.instante.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "pronto": pronto,
            "erro": self.erro,
            "titulo": self.titulo,
            "mensagem": self.mensagem,
            "autorizado": self.autorizado,
            "cadastrada": self.cadastrada,
            "idEventoAlpr": self.id_evento,
        }

    @property
    def titulo(self) -> str:
        if not self.pronto:
            return "CONSULTANDO..."
        if self.erro:
            return "SEM RESPOSTA"
        if self.autorizado:
            return "AUTORIZADO"
        return "ATENÇÃO" if self.cadastrada else "NÃO CADASTRADA"

    @property
    def cor(self) -> tuple[int, int, int]:
        if not self.pronto:
            return AZUL
        if self.erro:
            return CINZA
        if self.autorizado:
            return VERDE
        return AMBAR if self.cadastrada else VERMELHO


def consultar(client: BackendClient, event: PlateEvent, r: Resultado) -> None:
    """Roda na thread de envio: a janela não trava esperando a rede (a Azure leva ~1-2 s)."""
    try:
        resposta = client.send(event)
        r.id_evento = resposta.id_evento_alpr
        ident = resposta.identificacao
        if ident is None:
            r.mensagem = "A API gravou a leitura, mas não devolveu identificação (Back_park desatualizado?)"
            r.erro = True
        else:
            r.autorizado, r.cadastrada, r.mensagem = ident.autorizado, ident.cadastrada, ident.mensagem
    except BackendRejected as exc:
        r.erro = True
        texto = str(exc)
        if texto.startswith("HTTP 401"):
            r.mensagem = "API recusou a chave: confira BACKEND_API_KEY (= ALPR_API_KEY do servidor)"
        elif texto.startswith("HTTP 503"):
            r.mensagem = "API sem ALPR_API_KEY configurada no servidor"
        else:
            r.mensagem = f"API recusou a leitura ({texto[:60]})"
    except BackendError:
        r.erro = True
        r.mensagem = "API fora do ar ou sem rede"
    except Exception as exc:  # demo: nunca derrubar a janela por causa do envio
        r.erro = True
        r.mensagem = f"Erro no envio: {type(exc).__name__}"
    finally:
        r.pronto = True


def fonte(tamanho: int, negrito: bool = False):
    try:
        return ImageFont.truetype(FONTES[negrito], tamanho)
    except OSError:  # fora do Windows
        return ImageFont.load_default(tamanho)


def desenhar(frame: np.ndarray, leituras: list[PlateObservation], resultados: deque, cabecalho: str) -> np.ndarray:
    """Caixas das leituras do quadro + faixa com a última resposta da API + histórico curto."""
    vista = frame.copy()
    for obs in leituras:
        b = obs.bbox
        if b is not None:
            cv2.rectangle(vista, (b.x, b.y), (b.x + b.width, b.y + b.height), (255, 255, 255), 2)
            cv2.putText(vista, obs.plate_text, (b.x, max(18, b.y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(vista, obs.plate_text, (b.x, max(18, b.y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1)

    # Texto com acento (Funcionário, não...) só com PIL: o putText do OpenCV é só ASCII.
    alt, larg = vista.shape[:2]
    k = max(larg / 1280, 0.55)
    img = Image.fromarray(cv2.cvtColor(vista, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle((0, 0, larg, int(34 * k)), fill=(0, 0, 0, 160))
    d.text((int(10 * k), int(5 * k)), cabecalho, font=fonte(int(19 * k)), fill="white")

    itens = list(resultados)[:4]
    if itens:
        ultimo = itens[0]
        h = int(96 * k)
        d.rectangle((0, alt - h, larg, alt), fill=(*ultimo.cor, 230))
        d.text((int(16 * k), alt - h + int(6 * k)), f"{ultimo.placa}   {ultimo.titulo}", font=fonte(int(38 * k), True), fill="white")
        d.text((int(16 * k), alt - h + int(54 * k)), ultimo.mensagem, font=fonte(int(24 * k)), fill="white")
        y = alt - h - int(4 * k)
        for r in itens[1:]:
            lh = int(28 * k)
            y -= lh
            d.rectangle((0, y, int(larg * 0.75), y + lh - 2), fill=(0, 0, 0, 150))
            d.ellipse((int(8 * k), y + lh // 2 - int(6 * k), int(20 * k), y + lh // 2 + int(6 * k)), fill=r.cor)
            linha = f"{r.instante.astimezone():%H:%M:%S}  {r.placa}  {r.titulo.lower()} · {r.mensagem}"
            d.text((int(28 * k), y + int(3 * k)), linha, font=fonte(int(18 * k)), fill="white")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def main() -> None:
    cfg = get_settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", nargs="?", default="0", help="índice da webcam (padrão 0) ou arquivo de vídeo")
    ap.add_argument("--dshow", action="store_true", help="usar DirectShow (se a câmera não abrir)")
    ap.add_argument("--largura", type=int, help="largura pedida à câmera (ex.: 1280)")
    ap.add_argument("--altura", type=int, help="altura pedida à câmera (ex.: 720)")
    ap.add_argument("--fpo-model", default=cfg.fpo_model, help=f"OCR (padrão do .env: {cfg.fpo_model})")
    ap.add_argument("--backend-url", default=cfg.backend_url, help=f"API (padrão do .env: {cfg.backend_url})")
    ap.add_argument("--ocr-min", type=float, default=cfg.ocr_min_confidence or OCR_MIN_DEMO,
                    help="limiar do OCR (padrão: OCR_MIN_CONFIDENCE do .env ou 0.97)")
    ap.add_argument("--repetir-apos", type=float, default=10.0,
                    help="segundos até a mesma placa poder ser enviada de novo (padrão 10)")
    ap.add_argument("--sem-janela", action="store_true",
                    help="sem janela do OpenCV (teste com vídeo, ou vídeo só no site com --stream)")
    ap.add_argument("--stream", action="store_true",
                    help="transmitir vídeo e status para o site (tela-vigilante.html?camera=local)")
    ap.add_argument("--porta", type=int, default=8765, help="porta local da transmissão (padrão 8765)")
    ap.add_argument("--origem", action="append",
                    help="origem do site liberada no CORS (pode repetir; substitui as padrão)")
    args = ap.parse_args()

    if not cfg.backend_api_key.strip():
        sys.exit("Configure BACKEND_API_KEY no .env (o mesmo valor de ALPR_API_KEY do Back_park).")

    print("Carregando modelos (até ~1 min na 1ª vez)...")
    detector = TfPlateDetector.from_file(Path(cfg.detector_model_path), threshold=cfg.detector_threshold)
    reader = FastPlateReader.from_model(args.fpo_model)
    pipeline = RecognitionPipeline(
        detector, reader, cfg.camera_id, cfg.min_confidence,
        Deduplicator(args.repetir_apos),
        ocr_min_confidence=args.ocr_min,
        voter=PlateVoter(max_reads=cfg.vote_max_reads, gap_frames=cfg.vote_gap_frames),
    )
    # 1 nova tentativa só: na demo, melhor mostrar "sem resposta" logo do que travar a fila
    client = BackendClient(args.backend_url, cfg.backend_api_key, timeout=cfg.backend_timeout, max_retries=1)
    envios = ThreadPoolExecutor(max_workers=2, thread_name_prefix="envio")
    resultados: deque[Resultado] = deque(maxlen=8)
    enviadas: list[Resultado] = []  # todas, para o resumo no fim
    host = urlparse(args.backend_url).netloc or args.backend_url
    print(f"API: {args.backend_url} | câmera {cfg.camera_id} | limiares det {cfg.min_confidence} ocr {args.ocr_min}")

    transmissao = None
    if args.stream:
        try:
            transmissao = Transmissao(args.porta, tuple(args.origem or ORIGENS_PADRAO))
        except OSError:
            sys.exit(f"Porta {args.porta} ocupada. Use --porta 8766 e abra o site com ?camera=local:8766.")
        sufixo = "" if args.porta == 8765 else f":{args.porta}"
        print(f"Vídeo no site: abra tela-vigilante.html?camera=local{sufixo} (servidor em {transmissao.url})")

    def enviar(obs: PlateObservation) -> None:
        placa = normalize_plate(obs.plate_text)
        if not placa.is_valid:  # mesmo filtro do worker: só Mercosul/antiga vão para a API
            return
        r = Resultado(placa.text, obs.captured_at, seq=len(enviadas) + 1)
        resultados.appendleft(r)
        enviadas.append(r)
        futuro = envios.submit(consultar, client, PlateEvent.from_observation(obs), r)
        futuro.add_done_callback(lambda _: print(f"{r.instante.astimezone():%H:%M:%S}  {r.placa}  {r.titulo}: {r.mensagem}"))

    fonte_video = CameraSource(args.camera, sample_interval_s=0,
                               capture_factory=abrir_captura(args.dshow, args.largura, args.altura))
    salvos = 0
    try:
        for frame in fonte_video.frames():
            inicio = time.perf_counter()
            leituras, prontas = pipeline.step(frame, datetime.now(timezone.utc))
            for obs in prontas:
                enviar(obs)
            if args.sem_janela and transmissao is None:
                continue
            ms = (time.perf_counter() - inicio) * 1000
            vista = desenhar(frame, leituras, resultados, f"API {host}  ·  câmera {cfg.camera_id}  ·  {ms:.0f} ms/quadro")
            if transmissao is not None:
                transmissao.publicar_quadro(vista)
                transmissao.publicar_status({
                    "online": True,
                    "cameraId": cfg.camera_id,
                    "api": host,
                    "enviadas": len(enviadas),
                    "ultimo": resultados[0].como_dict() if resultados else None,
                })
            if args.sem_janela:
                continue
            cv2.imshow(JANELA, vista)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27) or cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                break
            if tecla == ord("s"):
                SAIDA.mkdir(parents=True, exist_ok=True)
                salvos += 1
                destino = SAIDA / f"demo_{datetime.now():%Y%m%d_%H%M%S}_{salvos:02d}.png"
                cv2.imwrite(str(destino), vista)
                print("Salvo:", destino)
        for obs in pipeline.finish():  # fim do vídeo: o veículo que ainda estava em votação
            enviar(obs)
    except KeyboardInterrupt:
        pass
    finally:
        fonte_video.stop()
        fonte_video.close()
        envios.shutdown(wait=True)  # espera as respostas que ainda estão a caminho
        if transmissao is not None:
            transmissao.fechar()
        client.close()
        cv2.destroyAllWindows()

    autorizadas = sum(r.autorizado for r in enviadas)
    print(f"\n{len(enviadas)} placa(s) enviada(s) à API; {autorizadas} autorizada(s).")


if __name__ == "__main__":
    main()
