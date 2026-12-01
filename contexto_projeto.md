# Contexto do projeto: Microserviço ALPR (reconhecimento de placas)

> Arquivo de handoff para outra conversa do Claude. Descreve o que já foi construído, as decisões tomadas e o que falta. Baseado no estado dos arquivos do repositório até 06/11/2026 (seção 8 resume o que mudou nesta data). Os testes citados existem; a contagem de testes passando está na seção 8 e foi reportada pela execução do usuário/agente, não reverificada aqui. **Para retomar, ler as últimas seções: a mais recente é a 28 (01/12/2026, noite).**

## 1. Objetivo e fronteira

Este repositório contém **somente o microserviço Python de visão computacional** de um sistema de estacionamento. Ele lê um vídeo/câmera, detecta a placa, lê os caracteres, aplica qualidade e deduplicação e (futuramente) envia o evento a um backend Node.js/Express de **outra equipe**.

Não pertence a este repo: CRUD de visitantes, banco/ORM, regras de reserva/autorização, implementação do backend, nem inventar o contrato (rota, payload) do backend.

Stack declarada: Python 3.11, FastAPI, Uvicorn, Pydantic, pydantic-settings, HTTPX, OpenCV, NumPy, TensorFlow, Pytest.

## 2. Método de trabalho (skills.md)

O repo tem um `skills.md` (guia para assistentes de IA). Pontos principais:
- Trabalhar em fatias pequenas e testáveis, explicando o código no ponto de uso (o aluno quer entender, não só receber tudo pronto).
- Inspecionar o repo antes de propor mudanças; nunca afirmar que rodou/testou algo sem ter rodado.
- Perguntar no máximo uma coisa objetiva se houver bloqueio; senão, assumir de forma reversível e documentar.
- Não converter incógnitas em fatos (modelo de detecção/OCR, contrato do backend, limiares).
- Valores de limiares são provisórios até serem medidos com dados reais.
- Marcos sugeridos: 1 fundações, 2 fonte de frames, 3 contrato de resultado, 4 detecção e OCR, 5 pipeline, 6 deduplicação, 7 backend, 8 API/worker, 9 validação ponta a ponta.
- Resposta preferida: Objetivo, Código/design atual, Passos, Explicação, Verificação, Próximo passo.

## 3. Estado atual do código

### Concluído (código + testes unitários existentes)

**`app/config.py`**: `Settings` (pydantic-settings, lê `.env`, `extra="ignore"`) com `camera_source="data/teste.mp4"`, `camera_id="portaria-1"`, `backend_url="http://localhost:3000"`, `backend_api_key=""`, `min_confidence=0.6` (0..1), `dedup_seconds=30` (>0), `sample_interval_seconds=1.0` (>0). `get_settings()` com `lru_cache`. Valores são padrões de desenvolvimento, não validados. Testes: `tests/unit/test_config.py`.

**`app/camera/source.py`**: Milestone 2.
- Exceções: `CameraError`, `CameraOpenError`, `CameraReadError`.
- `parse_source`: só texto formado por dígitos vira índice de webcam; vazio levanta `ValueError`; caminho/URL ficam texto.
- `describe_source`: descrição segura para log, sem usuário/senha de URL.
- `compute_stride(fps, interval_s)`: `max(1, round(fps*interval))`; FPS inválido (0, negativo, NaN) cai em `DEFAULT_FPS=30` com warning. Amostragem por contagem de frames.
- `CameraSource(source, sample_interval_s, capture_factory=cv2.VideoCapture)`: `open()`, `frames()` (gerador, libera no `finally`), `stop()` (via `threading.Event`), `close()` idempotente, `is_live`, `fps`. Fim de arquivo termina normalmente; fonte ao vivo que para de entregar levanta `CameraReadError`.
- Testes: `test_camera_funcoes.py`, `test_camera_source.py` (com `FakeCapture`), `tests/integration/test_camera_source_video.py` (gera vídeo MJPG real).

**`app/schemas/recognition.py`**: Milestone 3.
- `BoundingBox` (frozen; x,y >= 0; width,height > 0; pixels absolutos, (x,y) = canto superior esquerdo).
- `PlateObservation` (frozen): `camera_id`, `plate_text` (como o OCR leu, sem normalizar), `detection_confidence`, `ocr_confidence` (0..1), `captured_at` (`AwareDatetime`, sem default), `bbox` opcional. Ainda **não** é o payload do backend. Testes: `test_schemas_recognition.py`.

**`app/recognition/base.py`**: `PlateDetection(bbox, confidence)`, `PlateReading(text, confidence)`, Protocols `PlateDetector.detect(frame)` e `PlateReader.read(crop) -> PlateReading | None`.

**`app/recognition/fakes.py`**: `FakePlateDetector` e `FakePlateReader` (este guarda os recortes recebidos em `.crops`).

**`app/recognition/preprocessing.py`**: `crop_region(frame, bbox)` recorta cortando o que passa da borda; devolve `None` se a caixa está totalmente fora. Testes: `test_preprocessing.py`.

**`app/services/deduplicator.py`**: Milestone 6 (política inicial).
- `Deduplicator(window_s, clock=time.monotonic)`, chave `(camera_id, plate)`.
- Janela deslizante: cada nova visão renova o prazo; no instante exato `window_s` já é nova; entradas expiradas são removidas (memória limitada); `window_s <= 0` levanta `ValueError`.
- Limitações documentadas: estado só em memória, perdido ao reiniciar, não compartilhado entre processos.
- Testes: `test_deduplicator.py` (relógio falso).

**`app/services/pipeline.py`**: Milestone 5.
- `RecognitionPipeline(detector, reader, camera_id, min_confidence, deduplicator=None)`.
- `process_frame(frame, captured_at)`: ordena detecções por confiança desc; descarta abaixo de `min_confidence`; recorta (descarta se fora do frame); lê; descarta leitura `None`/vazia/só espaços ou abaixo do limiar; monta `PlateObservation`. Falha do detector **propaga** (não vira "sem placa").
- `process_stream(frames)`: `captured_at = datetime.now(UTC)` tomado ao chegar o frame (antes da inferência); aplica o deduplicador se houver.
- O mesmo `min_confidence` vale para detecção e OCR (provisório).
- Testes: `test_pipeline.py` (inclui limiar abaixo/igual/acima e deduplicação em stream).

**`training/rds.py`**: leitor do dataset **RodoSol-ALPR** (imagens `.jpg` + `.txt` com `type`, `plate`, `layout`, `corners`).
- `parse_annotation` (4 cantos -> `BoundingBox` envolvente; erros claros), `PlateAnnotation`, `Sample`, `find_images` (rglob ordenado), `load_sample` (erro se faltar ou for inválido, citando o arquivo).
- Testes: `test_rds_parser.py`, `test_rds_loader.py`.

**Experimentos (`experiments/`)**: `ler_imagem.py` (conceitos de shape/BGR/resize), `testar_fonte.py` (lê vídeo e salva frames em `experiments/frames`), `testar_pipeline.py` (pipeline com detector falso e `CAIXA` chutada, salva recortes), `varrer_dataset.py` (conta layouts/tipos/erros do RodoSol em `data/rodosol`), `medir_recortes.py` (estatísticas de largura/altura das placas por pasta e salva alguns recortes em `experiments/crops`).

**`app/schemas/events.py`** (06/11): `PlateEvent` = evento enviado ao backend. Campos em snake_case no Python e camelCase no JSON (`alias_generator=to_camel`, `populate_by_name`). `from_observation(obs, event_id=None)` gera `event_id` (`uuid4().hex`, 32 caracteres) e normaliza a placa só para o que o backend aceita (maiúsculas, apenas A-Z e 0-9; vazio levanta `ValidationError`). `to_payload()` usa `model_dump(by_alias=True, mode="json")`. Não leva `bbox`. Isso **não** é a validação Mercosul/antiga (continua pendente).

**`app/services/backend_client.py`** (06/11): `BackendClient(base_url, api_key, timeout, max_retries, backoff_s, transport, sleep)` com um `httpx.Client` reutilizado e header `X-API-Key`. `send(event) -> bool` (True se o backend respondeu `duplicado`). Sucesso: 200/201. Repete (mesmo `eventId`, backoff exponencial 0.5s, 1s, 2s) em erro de transporte/timeout, 409, 429 e 5xx exceto 503. Não repete em 400, 401, 503 (`BackendRejected`). Esgotadas as tentativas: `BackendUnavailable`. Chave vazia levanta `ValueError`. `Retry-After` do 429 não é tratado. Testes: `tests/unit/test_backend_client.py` (`httpx.MockTransport`).

**`app/services/worker.py`** (06/11, criado pelo agente `alpr-implementador`): worker em thread própria que abre a câmera, consome `camera.frames()`, passa pelo pipeline, converte em `PlateEvent` e envia pelo `BackendClient`. Falha de envio é logada (sem chave nem placa completa) e **não derruba** o worker; o evento é perdido (sem fila). `CameraReadError`/`CameraOpenError` ou erro de detector/leitor param o worker e deixam `ready` falso. `stop()` chama `camera.stop()`, faz join com timeout e `camera.close()`. Expõe estado (running, ready, last_error) e contadores (frames, enviados, duplicados informados pelo backend, falhas de envio). Fim de vídeo gravado termina sem erro e `ready` fica falso. Testes: `test_worker.py`.

**`app/main.py`** (reescrito em 06/11): lifespan cria `CameraSource`, `BackendClient`, `Deduplicator`, pipeline (via `build_pipeline(settings, deduplicator)`, **ainda com detector/OCR fake**, com TODO para trocar pelos reais) e worker; sobe o worker no startup e encerra tudo no shutdown. `GET /health/live` (sempre 200) e `GET /health/ready` (200 só com worker rodando e câmera aberta; 503 com motivo). Sem `BACKEND_API_KEY`: nenhum worker sobe e `ready` devolve 503 "BACKEND_API_KEY não configurada". O mock `/reconhecer` e o `GET /` foram removidos. Testes: `test_main_health.py` (TestClient).

### Ferramental
- `iniciar.py` (Windows): cria `.venv` com `uv venv --python 3.11`, instala via `uv pip sync requirements.lock` (ou compila a partir de `requirements-dev.txt`) e sobe `uvicorn app.main:app --reload`.
- Dependências em `requirements.txt` / `requirements-tf.txt` / `requirements-dev.txt` + `requirements.lock` (gerado por `uv pip compile`). `pytest.ini`: `pythonpath = .`, `testpaths = tests`.
- `.gitignore` ignora `.venv/`, `.env`, `models/`, `data/`, `*.keras`, `*.h5`, `experiments/crops/`.
- `.env.example` com as variáveis de `Settings` (sem prefixo `VISION_`).

## 4. Decisões já tomadas
- Amostragem de frames por contagem (`round(fps*intervalo)`), sem `sleep` no processamento de arquivo.
- Webcam só se o texto for puramente numérico.
- Detecção e OCR separados atrás de Protocols, com fakes para teste sem modelo e sem câmera.
- Observação interna (`PlateObservation`) separada do evento do backend (ainda não definido).
- `plate_text` guardado cru; normalização ainda não existe.
- Deduplicação por (câmera, placa), janela deslizante, em memória.
- Timestamps com fuso (UTC); `captured_at` = chegada do frame ao pipeline.

- (06/11) Fonte de vídeo é **câmera USB** (`CAMERA_SOURCE=0`); sem RTSP, sem reconexão de rede. Vídeo gravado só para testes/desenvolvimento.
- (06/11) Evento de saída (`PlateEvent`) separado de `PlateObservation`; `bbox` não é enviado (o backend rejeita campo extra com 400).
- (06/11) Idempotência por `event_id` gerado no microsserviço; reenvios reutilizam o mesmo id.
- (06/11) Política de perda: falha definitiva de envio descarta o evento (sem fila/banco), registrando log sem dados sensíveis.
- (06/11) Dataset RodoSol (+9 GB) e modelos ficam fora do git e **apenas no computador do Senac**; treino, medições e avaliação com imagens reais são feitos lá (ou aqui depois que o usuário baixar os arquivos). Testes automatizados nunca podem depender dessas imagens.

## 5. Desvios e pontos de atenção observados no repo
- O `skills.md` manda usar `pyproject.toml` + `uv.lock`; o repo usa `requirements*.txt` + `requirements.lock` com `uv pip`. Não há `pyproject.toml` nos arquivos vistos. Decidir se isso é intencional.
- Nomes de variáveis de ambiente sem prefixo `VISION_` (o guia sugere, mas manda manter nomes existentes).
- `training/rds.py` tem `from anyio import Path` seguido de `from pathlib import Path`; o primeiro import é desnecessário e deve ser removido.
- `numpy` aparece apenas em `requirements-tf.txt`; `requirements.txt` não o lista, embora o código de câmera/pipeline dependa de NumPy.
- Em `tests/unit/test_pipeline.py`, `RelogioFalso` é definido no meio do arquivo (funciona, mas fica melhor junto dos helpers).
- Imports de `.env` carregam `data/teste.mp4` por padrão; `data/` está no `.gitignore`, então o vídeo de teste não vem com o repo.
- `Deduplicator` é aplicado em `process_stream`, não em `process_frame`.

## 6. O que falta (ordem sugerida)
Já feitos em 06/11: contrato com o backend, evento de saída, `backend_client.py`, worker, lifespan e health (ver seção 8).

1. **Milestone 4, treino e medição no Senac**: o código já existe (`tf_models.py`, `training/train_detector.py`, `train_ocr.py`, `evaluate.py`) e está ligado ao `build_pipeline` por `RECOGNITION_MODE=tf`. Falta só rodar o roteiro de [docs/senac.md](docs/senac.md) com o dataset, trazer `models/` (fora do git) com as fichas e `avaliacao.json`, e registrar as métricas aqui. A nota antiga de que não havia código TensorFlow estava desatualizada.
2. Normalização e validação de formato de placa (Mercosul e formato antigo brasileiro), sem "corrigir" caracteres ambíguos à força; guardar texto cru para diagnóstico. A limpeza atual em `PlateEvent.from_observation` é só para não tomar 400 do backend.
3. Limiares separados para detecção e OCR, escolhidos com dados reais; avaliação repetível em imagens rotuladas (no Senac).
4. Tratamento de falha da câmera USB: desconexão já para o worker e deixa `ready` falso; falta decidir se haverá reabertura com backoff curto (só se necessário) e validar com a webcam real (talvez `cv2.CAP_DSHOW` via `capture_factory`; registrar resolução usada).
5. Opcional no cliente HTTP: respeitar `Retry-After` do 429; avaliar o limite do backend (300 req/15 min por IP) ao medir o volume real de eventos.
6. README, `.env.example` atualizado (incluir `BACKEND_TIMEOUT` e `BACKEND_MAX_RETRIES`, conferir se já foram adicionados), documentação do contrato e da política de perda de eventos.
7. **Milestone 9**: teste ponta a ponta com clipe curto aprovado (poucos MB, versionável ou guardado fora do git) e depois câmera real; medir latências por etapa.
8. Limpezas pendentes do repo (seção 5): import `anyio.Path` em `training/rds.py`, `numpy` em `requirements.txt`, decisão `pyproject.toml` vs `requirements*.txt`.
9. Backend/Front (outra equipe, só com autorização do usuário): testes da rota `/eventos-alpr`, `.env.example` no Back_park; o Front_Park não referencia `eventos-alpr`.

## 7. Regras para continuar
- Ler os arquivos atuais antes de editar; o repo é a fonte da verdade.
- Uma fatia por vez, com teste e comando de verificação (`pytest tests/unit -q` ou similar; confirmar o comando real do projeto).
- Não adicionar fila, banco, Redis ou outro framework sem necessidade demonstrada.
- Não logar credenciais RTSP, frames completos nem placas completas por padrão.
- Responder em português, de forma direta, explicando o código novo no ponto onde aparece.
- Usar os agentes e a skill de `.claude/` (`alpr-dev`, `alpr-implementador`, `alpr-modelo`, `alpr-integrador`). Rodar testes com `.venv\Scripts\python -m pytest ... -q` (o `pytest` não está no PATH do terminal).

## 8. Registro de 06/11/2026

**Feito hoje**
- Contrato do backend levantado (somente leitura) no Back_park pelo `alpr-integrador`; o backend **já está pronto** e não precisou mudar.
- Passo 2 (cliente HTTPX): `PlateEvent`, `BackendClient`, `Settings.backend_timeout` (padrão 5) e `Settings.backend_max_retries` (padrão 3); 10 testes em `test_backend_client.py` passaram (rodados pelo usuário).
- Passo 3 (worker, lifespan, health): `worker.py`, `main.py` reescrito, `test_worker.py`, `test_main_health.py`. O agente reportou 9 testes novos passando e suíte completa `132 passed, 1 warning` (warning do TestClient/Starlette sobre httpx).
- Nada foi commitado ainda nesta data (conferir `git status`).

**Contrato do backend (Back_park, fonte da verdade)**
- `POST {BACKEND_URL}/eventos-alpr` (sem prefixo `/api`; `routes/index.ts`, `app.ts`).
- Autenticação: header `X-API-Key` comparado a `ALPR_API_KEY` do servidor (mínimo de 32 caracteres; sha256 + `timingSafeEqual`). Sem a variável no servidor: 503. Chave errada ou ausente: 401.
- Body JSON camelCase, schema `.strict()` (campo extra = 400): `eventId` (8-64), `cameraId` (1-64), `plateText` (1-20, o backend normaliza para A-Z0-9 maiúsculo), `detectionConfidence` e `ocrConfidence` (0..1), `capturedAt` (ISO 8601 com offset; `Z` serve).
- Idempotência por `eventId` (`@unique`): novo = 201; repetido = 200 com `duplicado:true`; corrida = 409 (reenviar devolve 200).
- Outros: 400 `{errors:[{path,message}]}`, 413 acima de 16kb, 429 acima de 300 req/15 min por IP, 500 inesperado. Sem deduplicação por placa/câmera no backend (cabe ao microsserviço).

**Estado atual em uma frase**: o encanamento ponta a ponta existe (câmera -> pipeline -> evento -> backend), mas com detector/OCR fake, então nada é detectado de verdade até o Milestone 4 ser feito.

**Próximo passo imediato**: ver a seção 10 (retomada no Senac).


## 9. Registro de 09/11/2026 (itens que não dependem do dataset/Senac)

**Feito**
- Normalização/validação de placa (`plate_format.py`, já existente) agora está **ligada ao worker**: leitura fora de Mercosul/antigo não é enviada, vira `invalid_plates` (exposto em `/health/ready`) e não loga o texto. Teste novo em `test_worker.py`.
- Cliente HTTP respeita `Retry-After` do 429 (usa o maior entre ele e o backoff; teto 30s; header inválido é ignorado). 2 testes novos.
- Limpezas: removido `from anyio import Path` de `training/rds.py` (era sombreado por `pathlib.Path`); `numpy>=1.26` adicionado a `requirements.txt`. Decisão: **sem `pyproject.toml`**, o projeto usa `requirements*.txt`.
- `.env.example` já tinha `BACKEND_TIMEOUT` e `BACKEND_MAX_RETRIES` (conferido).
- `README.md` criado (rodar, variáveis, health, contrato, políticas de perda de evento).
- Suíte: `.venv\Scripts\python -m pytest tests/unit -q` -> 133 passed (+ teste de `invalid_plates` no health ainda não escrito).

**Continua pendente (depende do Senac/hardware)**: Milestone 4 (modelo real), limiares de detecção/OCR com dados reais, webcam USB real (reabertura com backoff e `CAP_DSHOW` só se necessário), Milestone 9 (ponta a ponta), medir volume real versus limite 300 req/15 min.
**Commitado** em 09/11/2026 (ver `git log`).

### Atualização (mesmo dia): preparação para o Senac
- `RECOGNITION_MODE` (`fake` padrão | `tf`), `DETECTOR_MODEL_PATH`, `OCR_MODEL_PATH`, `DETECTOR_THRESHOLD`, `OCR_MIN_CONFIDENCE` em `Settings` e `.env.example`. `build_pipeline` carrega `TfPlateDetector`/`TfPlateReader` no modo `tf`; modelo ausente ou corrompido vira `startup_error` e `/health/ready` 503 (worker nem sobe). Teste novo.
- Pipeline com limiar de OCR separado (`ocr_min_confidence`, padrão = `min_confidence`). Teste novo. Item 3 de 6 fica só dependente de dados.
- `app/recognition/model_card.py`: ficha JSON ao lado do modelo (sha256, data, versões TF/Keras, params, métricas, tamanho dos conjuntos). Os dois scripts de treino gravam a ficha; o serviço loga sha256/data ao subir. Testes novos.
- `training/evaluate.py`: avalia no conjunto de teste por tipo/layout (detecção IoU>=0.5, OCR isolado, ponta a ponta, formato válido, ms por etapa) e grava `models/avaliacao.json`. Parte pura (iou, contagens) testada; a parte com modelo roda só no Senac.
- `docs/senac.md`: roteiro de instalação, treino, avaliação, retorno dos arquivos e uso.
- Bug achado e corrigido: `OCR_MIN_CONFIDENCE=` vazio no `.env.example` quebrava `Settings`; agora `env_ignore_empty=True` (teste novo).
- Suíte completa: 143 passed. O código de treino/avaliação com TensorFlow real **não foi executado** aqui (sem dataset/modelo).
- Pendência: o treino não mede métricas do detector além da perda de validação; `evaluate.py` cobre isso.


## 10. Retomada no Senac (ponto de partida)

**Estado**: todo o código que não depende do dataset está pronto, testado (143 passed) e commitado. O que **nunca foi executado** é o código com TensorFlow real: `training/train_detector.py`, `training/train_ocr.py` (com a gravação da ficha adicionada em 09/11) e `training/evaluate.py`. Pode aparecer erro na primeira rodada; corrigir com teste.

**Passo a passo** (detalhes em [docs/senac.md](docs/senac.md)):
1. `git pull`, criar `.venv`, `pip install -r requirements-dev.txt`, rodar `pytest tests/unit -q` antes de qualquer treino. Anotar versões de Python/TensorFlow/Keras.
2. Dataset em `data/rodosol/` (fora do git). Treinar: `python -m training.train_detector` e `python -m training.train_ocr` (saem em `models/` com ficha `.json`).
3. Avaliar: `python -m training.evaluate` -> `models/avaliacao.json` (por carro/moto e Brazilian/Mercosul).
4. Registrar aqui os números reais (detecção, OCR por placa e por caractere, % formato válido, ms por etapa) e as versões usadas.
5. Trazer `models/*.keras`, as fichas e `avaliacao.json` para a máquina de desenvolvimento (fora do git); conferir o sha256.

**Decisões que dependem desses números**
- `MIN_CONFIDENCE`, `DETECTOR_THRESHOLD`, `OCR_MIN_CONFIDENCE` (hoje 0.6 / 0.5 / vazio, provisórios).
- Se `e2e_formato_valido` ficar baixo em algum grupo (moto de duas linhas, Mercosul): decidir se treina mais, ajusta o recorte/pré-processamento ou aceita a perda. **Não** corrigir caracteres ambíguos à força.
- O detector foi treinado com frames 1280x720 reduzidos a 384 de largura; a webcam real pode ter outra resolução e proporção.

**Depois do Senac** (nesta ordem): trocar `RECOGNITION_MODE=tf` e rodar com um clipe curto aprovado (Milestone 9); webcam USB real (reabertura com backoff e `cv2.CAP_DSHOW` só se necessário; registrar a resolução); medir volume de eventos contra o limite de 300 req/15 min do backend; medir latência por etapa.

**Pendências de outras equipes (só com autorização)**: testes da rota `/eventos-alpr` e `.env.example` no Back_park; o Front_Park não referencia `eventos-alpr`.

**Commits**: sem `Co-Authored-By` (pedido do usuário); autor é o usuário (`dasilva-thiago`).


## 11. Backend: integração ALPR restaurada (09/11/2026, branch, ainda sem merge)
- Diagnóstico: os merges de 06/11 do Back_park (commit `c8c33ba`, Alice-Oliveira-22, e conflitos em `544b2b6`) removeram a rota `/eventos-alpr` de `routes/index.ts`, tiraram `ALPR_API_KEY` do `env.ts` e deixaram marcadores de conflito em `contract.prisma` (`contract.json`/`.d.ts` sem `EventoAlpr`). Resultado: POST dava 404 e o build quebrava.
- Correção no Back_park, branch `fix/integracao-alpr` (commit `a54ed8d`, **pushada, sem PR nem merge na main**): conflitos resolvidos (EventoAlpr e Movimentacao, mantendo índices/check), `npm run contract:emit` ok (storageHash igual ao da pasta `migrations/snapshots`), `ALPR_API_KEY` opcional com mínimo 32 em `env.ts`, rota e middleware religados. `npm run typecheck` passa.
- Verificado com o servidor real (porta 3099): sem chave 401, chave errada 401, corpo inválido com chave correta 400 com os erros do zod. **Não testado**: POST válido 201/200 (grava no banco de `DATABASE_URL`) e se a tabela `evento_alpr` existe no banco. Fazer com autorização do usuário.
- Pendências: abrir PR da branch e avisar a equipe (Alice) para não reverter de novo; rodar `npm test` no Back_park; criar teste da rota `/eventos-alpr`; `.env.example` no Back_park com `ALPR_API_KEY`. Front_Park: nada a fazer.

### Verificação completa do backend (09/11/2026, commit `20c906f` na branch `fix/integracao-alpr`)
- **Tabela `evento_alpr` existe** no banco (Neon, sa-east-1, o mesmo do `.env`).
- **Bug real achado pelo POST válido**: dava 500 porque a coluna TIMESTAMP exige `Temporal.PlainDateTime`, e o service passava `Date`. Corrigido com `toPlainDateTimeUtc` em `src/lib/temporal.ts` (grava em UTC).
- **Teste novo** `Back_park/tests/evento-alpr.test.mjs`: 401 sem chave/chave errada, 400 (corpo inválido, campo extra, confiança > 1, data fora do ISO), 201, 200 duplicado com o mesmo id, placa normalizada `abc-1d23` -> `ABC1D23`. Grava no banco real com `eventId` `teste-alpr-*` e apaga tudo no final (conferido: nenhuma sobra). 4/4 passam.
- `Back_park/.env.example` criado com `ALPR_API_KEY`; valor vazio é aceito (equivale a não configurada, 503).
- **`npm test` completo**: o `rbac.test.mjs` já falhava por motivo não relacionado: o banco tem os tipos `Administrador`/`Funcionario`/`Vigilante` e o teste procura `ADMIN`/`VIGILANTE`/`FUNCIONARIO`. O conserto provável é `npm run rbac:init`, que **escreve no banco compartilhado**; não rodei sem autorização. Abrir PR e combinar com a equipe.
- Falta ainda: PR da branch para a main do Back_park e um teste ponta a ponta do py_vision_park contra o backend real (com `BACKEND_API_KEY` = `ALPR_API_KEY`).

### Pendências da seção 11, resolução (09/11/2026)
- **Teste ponta a ponta feito**: `tests/integration/test_backend_real.py` (só roda com `E2E_BACKEND_URL` e `E2E_BACKEND_API_KEY`). Contra o Back_park real (porta 3099 com o banco do `.env`): `BackendClient` criou o evento (201), reenviou e recebeu `duplicado` (200), e chave errada foi rejeitada sem retry. 2 passed. Conferi no banco: placa `abc-1d23` virou `ABC1D23`, câmera e confianças corretas, `capturedAt` em UTC. Apaguei o evento de teste (tabela voltou a 0 linhas).
- **rbac.test.mjs, só em parte**: o teste agora acha os tipos por `normalizeRole` (aceita `Administrador`/`Vigilante`), e subiu de 12 falhas para só 1 subteste: `PATCH /admin/users/:id/role` devolve 503 `Catálogo RBAC não inicializado`, porque a rota busca o tipo pelo nome exato `VIGILANTE`. O banco só tem `Administrador`, `Funcionario`, `Vigilante`.
- **Decisão pendente do usuário**: `npm run rbac:init` resolveria, mas cria os tipos canônicos e **move os 35 usuários reais** (31 Funcionario, 2 Administrador, 2 Vigilante) para eles, no banco compartilhado. Foi bloqueado como mudança em recurso compartilhado e **não foi executado**. Alternativa sem tocar nos dados: a rota `/admin/users/:id/role` procurar o tipo com `normalizeRole` em vez de nome exato (mudança de código no Back_park).

### rbac:init executado (09/11/2026) - rbac.test.mjs fechado
- Com autorização do usuário, rodei `npm run rbac:init` no Back_park (banco do `.env`). Backup antes: lista de tipos e de usuário->tipo em arquivo local temporário (35 usuários, 3 tipos; não versionado).
- Resultado: criados `ADMIN` (id 7), `VIGILANTE` (8) e `FUNCIONARIO` (9). Usuários movidos: 2, 2 e 31 (total 35 conferido). Os tipos antigos (`Administrador` 2, `Funcionario` 1, `Vigilante` 3) continuam na tabela, **sem usuários**; podem ser apagados depois. Para desfazer: mover os usuários de volta para os ids 2, 1 e 3.
- `npm test` do Back_park: 13/13 passam; nenhum usuário de teste sobrou.
- Pendências restantes do ALPR: treino/avaliação no Senac; depois webcam e latências.


## 12. Registro de 10/11/2026 (Senac): treino iniciado, restante para 11/11

**Ambiente**: Python 3.11.17, TensorFlow 2.21.0, Keras 3.15.1, CPU (sem GPU), 8 núcleos. Dataset em `data/rodosol/` completo: 4 pastas x 5000 imagens (cars-br, cars-me, motorcycles-br, motorcycles-me). `pytest tests/unit -q`: **141 passed** (a seção 9 citava 143; diferença não investigada).

**Feito hoje**
- Modelos antigos de 05/11 (sem ficha `.json`, origem de um treino exploratório) movidos para `models/anteriores_05-11/` (fora do git). Não usar como resultado oficial.
- Detector: `python -m training.train_detector --per-folder 600 --epochs 12`, log em `logs/train_detector.log` (ignorado pelo git). Cerca de 100 s por época. Resultado: ver "Resultado do detector" abaixo.

**Falta (fazer em 11/11, nesta ordem, no mesmo computador do Senac)**
1. Se o detector não gravou `models/detector.keras` + ficha `.json`, repetir o passo (ver log).
2. OCR: `.venv\Scripts\python -m training.train_ocr --per-folder 1500 --epochs 15 > logs\train_ocr.log` (tempo ainda desconhecido; esperar pelo menos o equivalente ao detector, ~20 min ou mais). Para um teste rápido antes: `--per-folder 400 --epochs 8`.
3. Avaliar: `.venv\Scripts\python -m training.evaluate` (ou `--limit 500` primeiro) -> `models/avaliacao.json`.
4. Registrar aqui os números reais (detecção IoU>=0.5, OCR por placa e por caractere, % formato válido, ms por etapa; por carro/moto e Brazilian/Mercosul) e decidir `MIN_CONFIDENCE`, `DETECTOR_THRESHOLD`, `OCR_MIN_CONFIDENCE` com base neles.
5. `RECOGNITION_MODE=tf` no `.env` e rodar com um clipe curto (Milestone 9); depois webcam USB real, volume de eventos vs limite de 300 req/15 min, latência por etapa.
6. Backend: o `BACKEND_API_KEY` do `.env` do py_vision_park deve ser igual ao `ALPR_API_KEY` do Back_park.

**Atenção**: o código de treino/avaliação com TensorFlow real é rodado pela primeira vez nesta data; erros na primeira execução do OCR ou do `evaluate` são esperados e devem ser corrigidos com teste.

### Resultado do detector (10/11/2026, concluído às 21:46)
- Comando: `python -m training.train_detector --per-folder 600 --epochs 12`, 12 épocas, ~100 s cada (~20 min no total, CPU). Saída: `models/detector.keras` + `models/detector.json` (fora do git).
- sha256: `57be8512298ca18b755e2eb53213442db8beb13419e84dcc82f8ddb2e0076673`. Conjuntos: 4800 treino / 200 validação. Largura de entrada 384.
- Perda final: treino 0.0105, validação 0.0090 (a menor validação vista foi 0.0079, na época 9). **Isso é só perda de treino, não é taxa de detecção**: a taxa real (IoU>=0.5) só sai do `training.evaluate`, ainda não rodado.
- Tempo de referência para o OCR: o detector levou ~20 min com 2400 imagens por época-base; o OCR (`--per-folder 1500 --epochs 15`) usa mais imagens e épocas, então reservar bem mais que isso (não medido).

### OCR rápido e avaliação rápida (10/11/2026, 21:49 a 22:00)
**Isto é só teste de funcionamento do pipeline; o OCR NÃO está bom e não deve ser apresentado como resultado.**
- OCR: `python -m training.train_ocr --per-folder 400 --epochs 8` (3200 treino / 400 validação). **9 min**, ~39 s por época. Acurácia por caractere: treino 0.299, **validação 0.152** (chance ao acaso ≈ 0.03). sha256 `9aaccac3eb53da06bd490a2baf7c7f260ae7baa3840401fc3cfd3a35f6418ca6` (`models/ocr.keras` + `models/ocr.json`). Ainda estava aprendendo (a acurácia subia a cada época); o treino foi curto demais.
- Avaliação: `python -m training.evaluate --limit 500` (125 imagens por grupo). **1,5 min**. Resultado em `models/avaliacao.json` e `logs/evaluate_rapido.log`.

| Grupo | Detecção (IoU>=0.5) | OCR por caractere | Placa inteira |
|---|---|---|---|
| car/Brazilian | 0.936 | 0.103 | 0.0 |
| car/Mercosur | 0.984 | 0.128 | 0.0 |
| motorcycle/Brazilian | 0.984 | 0.136 | 0.0 |
| motorcycle/Mercosur | 0.992 | 0.162 | 0.0 |
| **todos (500)** | **0.974** | **0.132** | **0.0** |

- Tempo por imagem (CPU): detector 47,7 ms, OCR 38,8 ms.
- **Detector: bom** (97,4% com IoU>=0.5 em 500 imagens do conjunto de teste; só 500 de 20 000, então a margem de erro é ampla).
- **OCR: ruim, esperado para 8 épocas.** Nenhuma placa inteira acertada.
- Cuidado ao ler `e2e_formato_valido` (0.974, igual à detecção): ele só diz que o texto tem a forma de uma placa (3 letras + dígitos). O OCR é um classificador por posição e aprende cedo "letra ou dígito" em cada posição, então o formato sai válido mesmo com caracteres errados. **Formato válido não significa leitura correta.** (Explicação plausível, não verificada.)

**Próximo passo (11/11)**: OCR completo `--per-folder 1500 --epochs 15`. Estimativa revisada com o tempo medido: 12 000 imagens de treino -> ~146 s por época -> **~35 a 40 min**. Depois `training.evaluate` completo (500 imagens levaram 1,5 min; o conjunto inteiro de teste, ainda não medido, deve levar bem mais). Se a acurácia do OCR continuar baixa com o treino completo, considerar mais dados/épocas ou trocar a arquitetura para CTC (decisão a tomar com os números, não antes).


## 13. Guia para a próxima sessão (escrito em 10/11/2026, 22:xx)

**Onde estamos em uma frase**: encanamento ponta a ponta pronto e testado; detector treinado e bom (97,4% de detecção em 500 imagens); **OCR ainda ruim** (modelo rápido de teste, 13% por caractere). Falta treinar o OCR completo, avaliar tudo, decidir limiares e testar com webcam.

**Ao abrir a sessão (computador do Senac, onde estão o dataset e `models/`)**
1. `cd py_vision_park`; `git status -sb` (este repo está **2 commits à frente** da origem: `987fae1`, `785c3c8`; nenhum push feito).
2. `.venv\Scripts\python -m pytest tests/unit -q` -> esperado 141 passed.
3. Conferir `models/`: `detector.keras/.json` (sha256 `57be8512...`), `ocr.keras/.json` (modelo **rápido**, sha256 `9aaccac3...`, será sobrescrito), `avaliacao.json` (da avaliação rápida), `anteriores_05-11/` (modelos antigos sem ficha; descartáveis).
4. OCR completo: `.venv\Scripts\python -m training.train_ocr --per-folder 1500 --epochs 15 > logs\train_ocr.log` (estimativa 35-40 min, ~146 s/época; confirmar na 1ª época).
5. Avaliação completa: `.venv\Scripts\python -m training.evaluate` (sem `--limit`; tempo ainda não medido, 500 imagens levaram 1,5 min).
6. Registrar números aqui (substituir a tabela "rápida" por uma completa) e decidir `MIN_CONFIDENCE`, `DETECTOR_THRESHOLD`, `OCR_MIN_CONFIDENCE`.
7. Se o OCR completo ainda for fraco (por exemplo < 80% por caractere): decidir entre mais dados/épocas ou trocar para CTC. Não corrigir caracteres ambíguos à força.
8. Depois: `RECOGNITION_MODE=tf` no `.env` (ver `.env.example`; variáveis `CAMERA_SOURCE`, `BACKEND_URL`, `BACKEND_API_KEY`, `DETECTOR_MODEL_PATH`, `OCR_MODEL_PATH`), clipe curto, webcam USB (`CAMERA_SOURCE=0`; `cv2.CAP_DSHOW` e reabertura com backoff só se necessário; registrar resolução), volume vs limite de 300 req/15 min do backend, latência por etapa (referência: detector 48 ms + OCR 39 ms por imagem em CPU).

**Backend (Back_park, outra equipe)**
- `POST /eventos-alpr` com `X-API-Key` existe e foi verificado em 09/11 (seção 11). O `BACKEND_API_KEY` do py_vision_park deve ser **igual** ao `ALPR_API_KEY` do Back_park (mínimo 32 caracteres; nunca commitar nem colar em chat).
- Em 10/11 o Back_park local estava em `main`, **1 commit atrás** da origem (`git pull` antes de testar). A tabela `evento_alpr` existe no Neon.
- Aviso à equipe (resolvido em 05/11): login/cadastro davam 500 por `contract.json` desatualizado (`usuario.status` inexistente no banco). Regra: após mudar `contract.prisma` ou rodar `contract infer`, rodar `npx prisma contract emit`, reiniciar e commitar os três arquivos `contract.*` juntos. Quem não conseguir rodar o servidor: conferir `.env` (copiar de `.env.example`), `git pull`, `npm install`.
- Diferença conhecida entre o banco e o contrato antigo: tabela `movimentacao` existe; `visitante.telefone` e `veiculo_visitante.placa` sem unicidade; `reserva_vaga.placa_reserva` aceita nulo. Alinhar com a equipe.
- Não editar backend/frontend sem autorização do usuário.

**Apresentação do PI (Senac)**: versão curta e formatada para celular foi entregue no chat (OpenCV captura/prepara a imagem; TensorFlow detecta a placa e faz o OCR; Python valida e envia por HTTPX). Atualizar com os números reais depois da avaliação completa; **não apresentar números do OCR rápido como resultado**. Dataset: 20 000 imagens (4 pastas x 5 000: cars-br, cars-me, motorcycles-br, motorcycles-me).

**Regras de trabalho do usuário (manter)**: explicar conceitos novos de forma curta; marcar `DEPENDE DO BACKEND` e `SUPOSIÇÃO` quando couber; commits e push só com as credenciais do usuário (`dasilva-thiago`), **sem Co-Authored-By**; nunca afirmar que testou o que não rodou; modelos e dataset ficam fora do git.


## 14. Registro de 12/11/2026: OCR completo e avaliação completa (Senac)

**Treino do OCR**: `python -m training.train_ocr --per-folder 1500 --epochs 15` (12 000 treino / 400 validação), 19:09 a 19:49, **~40 min** (144 s por época), confirmando a estimativa. Acurácia por caractere na validação: 0.13 -> 0.81 (época 15), ainda subindo devagar (0.77 na época 10, 0.81 na 15). sha256 `2c7e6c51d94147a398f63a0253d37ad2897cfbd9cf33ea3eb77fd71cf19e96f9` (`models/ocr.keras` + `ocr.json`). O OCR rápido de 10/11 foi guardado em `models/anteriores_05-11/ocr_rapido.*`.

**Avaliação completa**: `python -m training.evaluate` em **4 000 imagens** (1 000 por grupo), ~10 min (19:50 a 20:00). Arquivo: `models/avaliacao.json`, log `logs/evaluate.log` (a avaliação rápida de 10/11 está em `models/anteriores_05-11/avaliacao_rapida.json`).

| Grupo | n | Detecção | OCR por caractere | OCR placa inteira | Ponta a ponta (placa inteira) |
|---|---|---|---|---|---|
| car/Brazilian | 1000 | 0.926 | 0.759 | 0.203 | 0.149 |
| car/Mercosur | 1000 | 0.986 | 0.837 | 0.337 | 0.278 |
| motorcycle/Brazilian | 1000 | 0.986 | 0.855 | 0.379 | 0.361 |
| motorcycle/Mercosur | 1000 | 0.967 | 0.846 | 0.293 | 0.229 |
| **todos** | **4000** | **0.966** | **0.824** | **0.303** | **0.254** |

- Tempo médio por imagem (CPU): detector 50,6 ms, OCR 41,2 ms (~92 ms no total, ~11 imagens/s no máximo).
- **Leitura**: o detector está bom (96,6%; o pior grupo é carro brasileiro, 92,6%). O **OCR ainda não é bom o bastante**: 82% por caractere, mas só **30% da placa inteira** acertada (e **25% ponta a ponta**). Isso é coerente com a conta: 7 posições com ~82% cada dão ~0.82^7 ≈ 25% de placa inteira. Acertar a placa inteira exige acurácia por caractere bem mais alta (95% por caractere daria ~70%).
- `e2e_formato_valido` (0.966) continua igual à detecção e **não mede leitura correta** (ver seção 12). Não usar como métrica de qualidade.
- Em produção, com webcam, a condição será mais difícil que o dataset (resolução, ângulo, luz); esperar números piores.

**Decisões pendentes (dependem desses números)**
1. **Melhorar o OCR** antes de apresentar como "lê placas": mais dados (`--per-folder` maior, até 5000 por pasta = 20 000), mais épocas (a curva ainda subia), e/ou trocar a arquitetura para CTC. Ordem sugerida: primeiro dados + épocas (mesma arquitetura, ~1 h+), medir de novo; só trocar para CTC se não chegar perto de 95% por caractere. Reservar o `evaluate` completo depois (~10 min).
2. **Limiares** (`MIN_CONFIDENCE`, `DETECTOR_THRESHOLD`, `OCR_MIN_CONFIDENCE`): ainda provisórios (0.6 / 0.5 / vazio). O `evaluate` não mede acerto por faixa de confiança; para escolher o corte com dados, é preciso estender o `evaluate` para gravar a confiança de cada leitura e se estava certa (curva acerto x cobertura). Não escolher no chute.
3. Como a política do serviço é enviar só placas com formato válido e confiança suficiente, vale medir quantas leituras **erradas** passam pelo filtro (placas erradas gravadas no banco são pior que placas não lidas).


## 15. Diagnóstico do OCR (12/11/2026, 20:08; `experiments/diagnostico_ocr.py`, ~1 min)
Lê o recorte do **gabarito** (só o OCR), 800 imagens de treino e 800 de teste, sem augmentação. Saída em `logs/diagnostico_ocr.json`; mosaico do que o OCR enxerga em `logs/mosaico_ocr.png`.

**Medido**
- **Treino 88,0% por caractere (50% placa inteira) x teste 82,4% (31,6%)**. A diferença é pequena: o modelo **ainda não aprendeu nem o treino** (subajuste). Mais treino/capacidade deve subir os dois; mais dados sozinho ajuda menos.
- O split tem 12 000 treino / 4 000 val / 4 000 teste; o treino usou só **6 000** (`--per-folder 1500`) x 2 recortes. Há mais 6 000 disponíveis.
- **Erros não são de tipo** (letra no lugar de dígito: 3 de 987). São **confusões entre formas parecidas**: 4/1, 7/1, L/M, H/M, K/M, N/M, D/O, Q/O, I/J, E/F.
- **Posição 3 (índice 2) é a pior: 53,5% no teste** (69% no treino); as demais ficam entre 79% e 95%. Causa **não confirmada** (hipótese: caractere ao lado do hífen nas placas brasileiras e corte do recorte de moto).
- Placas por nº de erros (teste): 0 erros 253, **1 erro 275**, 2 erros 157, 3+ 115 (de 800). Um terço das placas erra só 1 caractere.
- Confiança mínima média: placa certa 0,49 x placa errada 0,33 (há separação, mas fraca; não escolher limiar sem curva acerto x cobertura).
- Por grupo (caractere, teste): car/Brazilian 76,6%, car/Mercosur 85,1%, moto/Brazilian 85,3%, moto/Mercosur 82,5%.

**Observado nas imagens**: os recortes são **muito borrados** (placa pequena no frame; letras como E/F e 1/4/7 ficam quase indistinguíveis a olho). Em moto, o pré-processamento junta as duas linhas lado a lado e parte das letras da linha de cima aparece cortada. Há um teto de qualidade imposto pela resolução da fonte.

**Estimativa (NÃO medida) para treino maior** (12 000 imagens, ~35 épocas, mesma arquitetura): por caractere teste ~88-90%, placa inteira isolada ~40-50%, ponta a ponta ~35-45%. Chegar a 95% por caractere (placa inteira ~70%) provavelmente exige mudar entrada/arquitetura (mais resolução, mais capacidade) e não é garantido pela qualidade das imagens. Placa inteira ≈ (acerto por caractere)^7, com um pouco de folga pela correlação dos erros.

**Mitigação de maior alavanca (hipótese a medir): votação entre vários frames.** Um carro aparece em vários frames da webcam; combinar as leituras (voto por posição ou maior confiança) tende a corrigir erros aleatórios de borrão. **Atenção ao desenho atual**: a deduplicação deixa passar a **primeira** leitura e bloqueia o mesmo (câmera, placa) por 30 s; se a primeira leitura estiver errada, vira a placa errada gravada. Como a leitura errada gera outra "placa" diferente, ela também passa; o resultado é eventos duplicados e errados. Revisar isso (agregar leituras por veículo antes de enviar) é decisão de projeto pendente.


## 16. Diagnóstico aprofundado e decisão (12/11/2026, Opus 5.5)

**Medido**
- **Viés regional**: posições 1 e 2 têm poucas letras dominantes (pos1: O/Q/M = 72%; pos2: R/P/D = 63%; placas do ES). A pos3 é uniforme (26 letras, 4,57 bits). Acerto por posição no teste (recorte do gabarito): pos3 = **0.48 / 0.62 / 0.57 / 0.46** (car-BR / car-ME / moto-BR / moto-ME). Ou seja, a **capacidade real de ler letras é ~55%**; pos1/pos2 parecem boas porque o modelo decorou o viés. Em outra região (fora do ES) pos1/pos2 devem cair.
- **Resolução não é o gargalo principal**: placa de carro tem ~125x42 px no original (p10 95x32), quase o tamanho da entrada do OCR (128x48). Moto ~103x89.
- **Ruído de rótulo no treino**: o palpite carro/moto por proporção (`CAR_MIN_ASPECT=2.0`) acerta 100% com a caixa do gabarito, mas erra **~5% dos carros** com a caixa tremida usada no treino (`jitter_box`), que viram "moto" e são cortados ao meio com o rótulo certo. Proporção: carro p5 2,53; moto p95 1,33.
- O treino salva a **última** época, não a melhor; não há parada antecipada.

**Referência externa** (não medido por nós): no artigo original do RodoSol-ALPR (Laroca et al., 2022, arXiv 2201.00267), 12 modelos de OCR tiveram **média ~50,8%** de reconhecimento neste dataset (divisão tradicional; números por modelo não conferidos). Um artigo de 2026 (arXiv 2601.07671) reporta OpenALPR 69,3% e Sighthound 57,0% no RodoSol. O dataset é difícil de propósito. **Alvo realista: 50-70% de placa inteira**, não 95%.

**Decisão (ordem)**
1. Correções baratas: no treino usar o tipo de veículo do gabarito (não o palpite); `CAR_MIN_ASPECT` revisto com dados para a inferência; parada antecipada e salvar a melhor época (val_loss).
2. Medir honesto: `evaluate` passa a mostrar acerto por posição (pos3 = leitura real de letra).
3. Trocar o OCR por **CRNN com CTC** (convolucional, sem LSTM para caber em CPU), mantendo o atual como `--arch positions` para comparação. Motivo: o atual (Flatten + Dense, 7 saídas fixas) precisa decorar onde cada caractere fica, e carro/moto têm posições diferentes; CTC lê da esquerda para a direita sem posição fixa e é o padrão para texto em imagem.
4. Teste rápido do CTC (400/pasta, 8 épocas, ~10 min) para garantir que aprende; depois treino com todas as 12 000 imagens de treino e parada antecipada; `evaluate` completo e comparação com a seção 14.
5. Adiado: votação entre frames (só mede com vídeo/webcam; o RodoSol tem uma imagem por veículo) e modelo pré-treinado de terceiros (ex.: fast-plate-ocr; licença e cobertura de placas brasileiras **não verificadas**).

### Resultado do CTC (12/11/2026, 20:28 a 21:04) - descartado por ora
- Implementado por agente Sonnet (commit `029b926`): `--arch {positions,ctc}`, `--copies`, parada antecipada (val_loss, paciência 4, melhor época), tipo de veículo do gabarito no treino, `decode_ctc`, `TfPlateReader` reconhece os dois formatos, `ocr_por_posicao`/`e2e_por_posicao` no `evaluate`. 151 testes passaram.
- Treino `--arch ctc --per-folder 3000 --copies 2` (24 000 recortes), ~200 s/época. Validação por caractere: 0.10, 0.30, 0.48, 0.53, 0.53, 0.57, 0.57, 0.57, **0.59** (época 9); placa inteira só **5%**. O positions antigo tinha ~0.70 na época 7 e terminou em 0.81.
- **Parado manualmente na época 9** (val_loss estabilizado em ~9.37; ia perder para o positions). Nenhum modelo CTC completo foi salvo. A métrica por caractere compara posição a posição e penaliza leituras com comprimento errado, mas a placa inteira (5%) confirma o resultado.
- Hipótese (não testada): CRNN só convolucional não tem contexto suficiente entre as fatias; um CTC com BiLSTM poderia ir melhor, mas é mais lento em CPU. Fica como opção futura.
- Em seguida: `--arch positions --per-folder 3000 --copies 1 --epochs 30` (correções aplicadas, todas as 12 000 de treino) -> `models/ocr_pos_v2.keras`, log `logs/train_ocr_pos_v2.log`.


## 17. Encerramento de 12/11/2026 (21:40, computador do Senac desligado)
- **OCR positions v2**, validação por época (caractere / placa inteira): 1: 0.136/0.000; 2: 0.184/0.005; 3: 0.380/0.008; 4: 0.492/0.020; 5: 0.562/0.040; 6: 0.580/0.058; 7: 0.650/0.105; 8: 0.599/0.075; 9: 0.725/0.158; 10: 0.731/0.163; 11: 0.766/0.210; 12: 0.747/0.193; 13: 0.775/0.238; 14: **0.806/0.330** (último visto antes de desligar; val com só 400 recortes, oscila). ~2,6 min/época. Praticamente empatado com o v1 época a época. **Interrompido pelo desligamento; nenhum modelo foi salvo** (o script só salva no fim do treino).
- Conclusão: com a arquitetura atual, a projeção (não medida) é ~85-88% por caractere e ~35-45% de placa inteira, o que é **insatisfatório**. Melhorias pequenas de treino não bastam.
- **Plano definitivo em [docs/plano_ocr.md](docs/plano_ocr.md)** (para Opus 5.5 / Fable): checkpoint por época, cache e GPU (WSL2/Colab, conferindo a licença do dataset); retificação pelos 4 cantos; nova arquitetura; augmentação e placas sintéticas contra o viés regional; modelo pré-treinado como linha de base; filtro de confiança, votação entre frames e redesenho do deduplicador; critérios de sucesso fixados antes de treinar.
- **Arquivos fora do git que só existem no computador do Senac** (copiar para pendrive/nuvem se possível): `models/detector.keras` + `.json` (bom, 96,6%), `models/ocr.keras` + `.json` (v1), `models/avaliacao.json`, `models/anteriores_05-11/`, `logs/`. Se forem perdidos, o detector precisa ser retreinado (~20 min).


## 18. Decisão de 13/11/2026: priorizar OCR pronto + treino definitivo na RTX 3060
- O RodoSol foi escolhido só por estar disponível; o objetivo é ler placas brasileiras, não treinar do zero. **Prioridade: achar um OCR pronto compatível com placas brasileiras** (sem treinar por horas no Senac) e adequar o projeto a ele. O detector (96,6%), pipeline, deduplicação e backend continuam.
- Em andamento (agentes Sonnet, 13/11): (a) passos 0 e 0b do `docs/plano_ocr.md`; (b) avaliação rápida (`--limit 500`) de OCRs prontos com o nosso detector e o nosso `evaluate`: fast-plate-ocr (MIT; cobertura do Brasil não confirmada), platerec (licença a confirmar), AccessALPR (GPL-2.0, só se os outros forem ruins). Ambiente separado `.venv-pretrained/` (ignorado no git).
- Depois, **em casa**: baixar o dataset completo e rodar o ajuste fino/treino completo na **RTX 3060 via WSL2** (guia em [docs/gpu_wsl2.md](docs/gpu_wsl2.md)) para o número definitivo. GTX 745 do Senac não vale a pena (antiga; TF no Windows nativo não usa GPU desde a 2.11).
- **Licença (decisão do usuário, 13/11)**: GPL é aceitável; se o melhor modelo exigir, o projeto será aberto sob licença compatível. Modelo/código **sem licença** continua vetado (exigiria permissão do autor). Pesos podem ter licença diferente do código: conferir os dois. O RodoSol é para pesquisa (uso não comercial).

### fast-plate-ocr x RodoSol: possível vazamento (verificação de 13/11)
- **Brasil está no treino do `cct-s-v2-global-model`**: o arquivo oficial de validação do autor (`cct_s_v2_global_val_results.json`, release `arg-plates` no GitHub do fast-plate-ocr) tem 66 grupos por país, incluindo **"Brazil": plate_acc 0.961**, region_acc 0.993.
- **Quais datasets foram usados não está documentado**: a documentação, o README e a página de modelos não citam RodoSol, UFPR nem outro dataset acadêmico. Um cartão de terceiros (Hugging Face, pesos v1) menciona um dataset privado "GlobalPlates" (74 países, 5M+ imagens, CC-BY-NC-ND-4.0); não há confirmação para o v2.
- **Não é possível afirmar nem descartar que o RodoSol esteja no treino.** Sinal de alerta: no artigo do RodoSol, nenhum modelo dos autores nem os dois comerciais passaram de 70% no teste; o `cct-s-v2` fez 80,6% ponta a ponta em 500 imagens. Isso pode ser um modelo muito melhor (treinado com muito mais dados) **ou** vazamento.
- **Teste definitivo**: avaliar em imagens que o modelo certamente não viu: fotos/vídeo da webcam de placas reais (Senac/estacionamento, com cuidado de privacidade) e, se disponível, outro dataset. Para isso, rotular manualmente ~50-100 placas (texto) basta para uma estimativa.
- Fontes: docs https://ankandrew.github.io/fast-plate-ocr/latest/inference/model_zoo/ ; repo https://github.com/ankandrew/fast-plate-ocr ; arXiv 2601.07671 e 2201.00267.

### Resultado da avaliação de OCRs prontos (13/11, agente Sonnet) - **vencedor: fast-plate-ocr `cct-s-v2`**
Mesmo detector (o nosso, 96,6%) em todos; `experiments/avaliar_ocr_pronto.py` (ambiente `.venv-pretrained`).

| Leitor | Imagens | OCR isolado (placa) | Por caractere | Ponta a ponta |
|---|---|---|---|---|
| Nosso positions v1 | 4000 | 30,3% | 82,4% | 25,4% |
| **fast-plate-ocr cct-s-v2** (MIT) | **4000** | **88,4%** | **96,3%** | **78,9%** |
| fast-plate-ocr cct-xs-v2 | 500 | 84,6% | 94,5% | 74,6% |
| fast-plate-ocr mobilevit-v2 | 500 | 59,0% | 80,7% | 48,6% |
| AccessALPR (GPL) | 500 | 20,0% | 46,8% | 16,0% |

- cct-s-v2 ponta a ponta por grupo: car/BR 84,7%; car/ME 97,7%; moto/BR **58,8%**; moto/ME 74,3%. Ponto fraco: moto (2 linhas), principalmente antiga. OCR ~21-25 ms por recorte em CPU (cct-xs-v2: 4,6 ms, alternativa mais rápida com -4 pontos).
- platerec descartado: **sem licença** (PyPI e GitHub). AccessALPR descartado pelo desempenho (moto 0%).
- Licença fast-plate-ocr MIT confirmada no METADATA/LICENSE do pacote; pesos vêm de release do GitHub do autor (conferir texto da licença dos pesos no repositório antes de distribuir).
- Curva de confiança (cct-s-v2, 4000): limiar 0.0 -> envia 96,6%, precisão 81,7%; 0.8 -> 92,3% / 85,4%; **0.9 -> 87,3% / 89,3%**. A confiança separa pouco abaixo de 0.9; falta medir 0.95-0.99 (em andamento).
- Ajuste fino possível com a CLI `fast-plate-ocr train` (`pip install fast-plate-ocr[train]`; CSV `image_path,plate_text[,plate_region]`); falta descobrir os pesos Keras do cct-s-v2 para `--weights-path` (o zoo distribui ONNX). Fazer em casa, na RTX 3060, focando em moto.
- **Decisão**: integrar o cct-s-v2 como OCR do serviço (`RECOGNITION_MODE=fpo`), mantendo nosso detector; nosso OCR vira plano B. Integração delegada a agente Sonnet (13/11).

### Integração do cct-s-v2 no serviço (13/11, agente Sonnet)
- `RECOGNITION_MODE=fpo` (recomendado; padrão continua `fake`), `FPO_MODEL=cct-s-v2-global-model`. `build_pipeline` usa `TfPlateDetector` + `FastPlateReader` (`app/recognition/fpo_reader.py`); falha ao carregar -> `startup_error` e `/health/ready` 503. Dependência `fast-plate-ocr[onnx]==1.1.0` + `onnxruntime` no `requirements.txt` (o `requirements.lock` **não** foi regenerado: falta `uv` no PATH do Senac).
- Confiança da leitura = média das probabilidades dos caracteres. Pesos em `~/.cache/fast-plate-ocr/<modelo>/` (1ª vez precisa de internet; README explica como copiar para máquina offline).
- Avaliação integrada (4000, `experiments/avaliar_fpo.py`): **78,9%** ponta a ponta (igual ao experimento); detector 45,8 ms + OCR 21,0 ms por imagem.
- Curva de confiança (cobertura / precisão de placa inteira): 0.9 -> 87,3% / 89,3%; **0.95 -> 81,0% / 93,0%**; **0.97 -> 75,6% / 95,3%**; 0.98 -> 72,2% / 96,4%; 0.99 -> 66,9% / 97,6%.
- **`OCR_MIN_CONFIDENCE` provisório: 0.95** (alternativa 0.97 se preferir errar menos). Com a câmera, o mesmo veículo aparece em vários frames, então perder uma leitura custa menos que enviar uma errada. O filtro de formato (Mercosul/antiga) ainda descarta parte dos erros. Fixar só com dados reais da câmera.
- 163 testes passaram. README sem menções a RTSP (só câmera USB ou vídeo de teste).


## 19. Roteiro para o treino em casa (RTX 3060, WSL2) - ponto de partida da próxima sessão
Escrito em 13/11/2026. Estado: o serviço já usa o OCR pronto **fast-plate-ocr `cct-s-v2`** (`RECOGNITION_MODE=fpo`, 78,9% de placa inteira ponta a ponta no teste do RodoSol). O treino em casa serve para (1) obter o **número definitivo** e (2) tentar melhorar **motos** (moto antiga 58,8%) com ajuste fino. Nada aqui foi executado no PC de casa ainda.

### O que levar do Senac (fora do git)
- Pasta `models/` (no mínimo `detector.keras` + `detector.json`, sha256 `57be8512...`; sem ela, retreinar o detector: ~20 min em CPU, bem menos na GPU).
- Dataset RodoSol completo (`data/rodosol/`, 4 pastas, 20 000 imagens, ~9 GB) num pendrive/HD. Opcional: `data/cache/` (gerado de novo se faltar).

### Preparar o PC (uma vez)
1. Atualizar o driver NVIDIA no **Windows**.
2. PowerShell (administrador): `wsl --install -d Ubuntu-22.04`, reiniciar, criar usuário no Ubuntu, `wsl --update`.
3. No Ubuntu: `nvidia-smi` deve mostrar a RTX 3060.
4. Um comando (troque `/mnt/e/rodosol` pela pasta do dataset):
   ```
   git clone https://github.com/FenixParkSchool/alpr_park.git ~/py_vision_park && bash ~/py_vision_park/scripts/preparar_treino_gpu.sh /mnt/e/rodosol
   ```
   O script (`scripts/preparar_treino_gpu.sh`) instala dependências do sistema, `uv`, Python 3.11, `.venv` pelo `requirements-gpu.lock` (TensorFlow 2.21 com CUDA + fast-plate-ocr 1.1.0 com a CLI de treino), confere GPU e dataset, baixa o `cct-s-v2`, cria o `.env` (modo fpo, limiar 0.95) e roda os testes. Pode ser repetido. Detalhes: `docs/gpu_wsl2.md`.
5. Copiar `models/` do Senac para `~/py_vision_park/models/` (no Windows: `\wsl$\Ubuntu-22.04\home\<usuario>\py_vision_park`).
6. **Anotar aqui**: versão do driver, `tf.config.list_physical_devices('GPU')`, tempo por época medido.

### Ordem do trabalho (dentro do Ubuntu, `source .venv/bin/activate`)
1. **Linha de base no PC**: `python -m experiments.avaliar_fpo --limit 0` -> deve repetir ~78,9% ponta a ponta (confirma que o ambiente está igual). Salva `models/avaliacao_fpo_integrado.json`.
2. **Exportar dados para o fast-plate-ocr**: `python -m training.exportar_fpo` -> `data/fpo/{train,val,test}/*.png` e `data/fpo/{train,val,test}.csv` (`image_path,plate_text`; recorte do gabarito com 8% de margem; moto exportada inteira). Testado em 13/11 com 4 imagens reais.
3. **Ajuste fino do cct-s-v2** (em investigação; não executado ainda):
   - `fast-plate-ocr train --help` para confirmar as opções (o agente leu no código: `--model-config-file`, `--plate-config-file`, `--annotations`, `--val-annotations`, `--weights-path`, `--batch-size`, `--epochs`, `--output-dir`). `fast-plate-ocr validate-dataset` confere o CSV.
   - Baixar `cct_s_v2_global_model_config.yaml` e `cct_s_v2_global_plate_config.yaml` (release `arg-plates` do GitHub do fast-plate-ocr).
   - **Pendência**: o zoo distribui o modelo em ONNX; `--weights-path` espera pesos Keras. Verificar no repositório/issues se os pesos `.keras` do cct-s-v2 estão disponíveis. Se não estiverem, alternativas: treinar a mesma arquitetura (config yaml) do zero com RodoSol + dados próprios, ou ficar com o cct-s-v2 sem ajuste.
   - Confirmar se o `plate_config` aceita o alfabeto/tamanho das placas brasileiras (7 caracteres; moto de duas linhas).
   - Avaliar o modelo ajustado com o **mesmo** `evaluate` (4000 de teste) e só trocar se vencer 78,9% ponta a ponta, olhando principalmente moto/BR (58,8%) e moto/ME (74,3%).
   - Atenção ao vazamento: se o RodoSol estiver no treino do cct-s-v2 (não confirmado, seção 18), o ganho medido no teste do RodoSol pode ser otimista.
4. **Plano B (nosso OCR)**, só se o passo 3 não for viável: `python -m training.train_ocr --arch positions --per-folder 3000 --epochs 60 --out models/ocr_positions.keras` (checkpoint por época, cache, augmentação por época e validação completa já implementados) e `python -m training.evaluate --ocr models/ocr_positions.keras`.
5. **Filtro**: com o modelo final, olhar `curva_confianca` do `avaliacao*.json` e fixar `OCR_MIN_CONFIDENCE` (hoje 0.95 provisório: 81% de cobertura / 93% de precisão).
6. Registrar tudo aqui (comandos, tempos, sha256, métricas por grupo) e trazer os modelos de volta para o Windows.

### Pendências fora do treino
- **Back_park**: branch `fix/restaura-evento-alpr` (commit `8198e26`) pushada em 13/11; restaura a gravação do evento ALPR (Temporal) e o tratamento de `ALPR_API_KEY` vazia, que o revert `e1020be` havia apagado. **Falta**: `npm test` (grava no banco compartilhado e apaga ao final), abrir o PR (o usuário abre manualmente) e avisar a equipe para não reverter de novo.
- `BACKEND_API_KEY` do `.env` do py_vision_park = `ALPR_API_KEY` do Back_park (nunca commitar nem colar em chat).
- Teste com câmera real: sem webcam disponível por ora; quando houver, medir em placas de SP (número que vale para a apresentação).
- Ajuste fino só vale a pena se o ambiente de casa repetir a linha de base (passo 1).
- Atividade UC 11 (erro/defeito/falha): PDF gerado fora do repo (`C:\Users\thiago.silva37\repos\UC11_Atividade1_Erro_Defeito_Falha.pdf`, capa no template do Senac); falta o nome do docente da UC 11 na folha de rosto.


## 20. PC de casa (RTX 3060), 13/11/2026: ambiente pronto e plano do ajuste fino
**Decisão: sem WSL2.** O treino do fast-plate-ocr usa `PyDataset` do Keras 3, que roda no backend **PyTorch**, e o PyTorch usa a GPU no Windows nativo. O TensorFlow (CPU) só é usado para exportar o ONNX e para os nossos scripts (detector em CPU levou ~14 min). O `docs/gpu_wsl2.md` só seria necessário para o plano B (nosso OCR em TF na GPU), que está despriorizado.

**Ambientes (medidos)**
- Driver NVIDIA 621.14 (CUDA 13.5), RTX 3060 12 GB, 32 GB RAM. `uv` 0.13.8 em `%USERPROFILE%\.local\bin`.
- `.venv` do projeto: Python 3.11.18, `uv pip sync requirements.lock` (TF 2.21.0 CPU, Keras 3.15.1, fast-plate-ocr 1.1.0). `pytest tests/unit -q`: **169 passed**.
- Ambiente de treino **fora do repo**: `C:\Users\Thiago\.venvs\alpr-train` (Python 3.11, `torch==2.11.0+cu128`, `fast-plate-ocr[train,onnx]==1.1.0`). Criado com `uv venv --python 3.11 <dir>`, `uv pip install --python <dir> torch --torch-backend=cu128` e `uv pip install --python <dir> "fast-plate-ocr[train,onnx]==1.1.0"`. Treinar com `KERAS_BACKEND=torch`; exportar com `KERAS_BACKEND=tensorflow`.
- Dataset movido para `data/rodosol/` (20 000 jpg + txt). `python -m training.exportar_fpo`: 12 000 / 4 000 / 4 000 recortes em `data/fpo/`.

**Pendência da seção 19 resolvida: os pesos Keras do cct-s-v2 existem.** O release `arg-plates` (github.com/ankandrew/fast-plate-ocr) publica `cct_s_v2_global.keras` (17 657 419 bytes, sha256 `dc6db494...`), `cct_s_v2_global_model_config.yaml` e `cct_s_v2_global_plate_config.yaml`. Copiados para `models/fpo_base/`. Plate config: 10 posições, alfabeto `0-9A-Z_`, entrada 64x128 RGB, **cabeça de região** com 66 países (inclui `Brazil`).

**Medido hoje**
| Teste | Resultado |
|---|---|
| Detector retreinado (CPU, `--per-folder 600 --epochs 12`, ~14 min) | val_loss 0.0079, sha256 `e4696ddb...` (o do Senac se perdeu) |
| Linha de base `avaliar_fpo --limit 0` (4000 de teste) | det 96,8%; OCR isolado 88,4%; **e2e 79,7%** (car/BR 86,0; car/ME 97,9; **moto/BR 58,1**; moto/ME 77,0). Detector 34,6 ms + OCR 15,0 ms. Curva: 0.95 -> 82,4% cobertura / 93,2% precisão |
| `.keras` do cct-s-v2 no PyTorch/GPU x ONNX oficial (1000 recortes val) | ambos 85,0%; mesma leitura em 99,7% (pesos carregam certo) |
| Ajuste fino curto (2000 treino, 1000 val, 2 épocas, lr 1e-4, `plate_region=Brazil`) | val placa inteira **85,0% na época 1** (pesos aproveitados) e **87,2% na época 2**; ~30 s/época, com a CPU ocupada por outros processos |
| ONNX exportado do modelo curto x original (mesmos 1000 val) | **87,3% x 83,0%** |

**Armadilhas encontradas**
- A CLI carrega os pesos com `load_weights(..., skip_mismatch=True)`: se a arquitetura não bater, ela **ignora a camada em silêncio** e começa do zero. Conferir sempre se a época 1 começa perto de 85%. Usar a coluna `plate_region` (valor `Brazil`) para manter a cabeça de região e a arquitetura idênticas.
- `fast-plate-ocr export` falha no Windows (`PermissionError` no `NamedTemporaryFile`). Contorno: um wrapper que troca por `NamedTemporaryFile(delete=False)` antes de chamar a CLI (funcionou).
- `FastPlateReader.from_model` e `avaliar_fpo` só aceitam modelos do hub por nome; para usar ou avaliar um ONNX próprio, falta aceitar `onnx_model_path` + `plate_config_path` (a biblioteca já suporta).

**O que falta para o treino definitivo (em ordem)**
1. Código (fatias pequenas, com teste): (a) `exportar_fpo --regiao Brazil` grava a coluna `plate_region`; (b) `training/exportar_onnx.py` (wrapper do Windows); (c) `FPO_ONNX_PATH`/`FPO_PLATE_CONFIG_PATH` no `Settings` + `FastPlateReader` + `avaliar_fpo --onnx/--plate-config`.
2. Treino completo: `fast-plate-ocr train` com `train.csv` (12 000) / `val.csv` (4000), `--weights-path models/fpo_base/cct_s_v2_global.keras --lr 1e-4 --epochs 40 --early-stopping-patience 8 --batch-size 64 --workers 8 --seed 42`. Estimativa (não medida): 2-3 min/época, até ~1,5 h. Se a GPU ficar ociosa, aumentar `--workers` ou usar `--use-multiprocessing`.
3. Exportar ONNX -> `avaliar_fpo` nas mesmas 4000 de teste. Promover só se passar de **79,7% e2e**, olhando principalmente moto/BR (58,1%) e moto/ME (77,0%).
4. **Risco principal: sobreajuste ao Espírito Santo.** O RodoSol tem forte viés de letras (pos1 O/Q/M 72%, pos2 R/P/D 63%; seção 16). O ajuste fino pode subir o número no RodoSol e **piorar** em placas de SP. Lr baixo e parada antecipada ajudam, mas não provam nada. A decisão de trocar o modelo precisa de um conjunto **fora do RodoSol**: 50-100 fotos reais rotuladas (webcam ou celular, placas de SP), comparando original x ajustado. Sem isso, manter o original em produção.

### Resultado do ajuste fino completo (14/11/2026, 00:09 a 01:13, RTX 3060)
- **Velocidade (mesmo treino curto: 2000 imagens + validação em 1000):** GPU com 8 threads ~19 s/época; **só CPU ~190 s/época (GPU ~10x)**; GPU com `--use-multiprocessing` ~140 s/época (no Windows cada processo reimporta tudo; não usar). 16 threads = 8 threads. A GPU fica em ~40% de uso: o gargalo é a CPU preparando e aumentando as imagens.
- **Comando** (em `data/fpo`, `KERAS_BACKEND=torch`, venv de treino): `fast-plate-ocr train --model-config-file models/fpo_base/cct_s_v2_global_model_config.yaml --plate-config-file models/fpo_base/cct_s_v2_global_plate_config.yaml --annotations train.csv --val-annotations val.csv --weights-path models/fpo_base/cct_s_v2_global.keras --lr 0.0001 --epochs 40 --early-stopping-patience 8 --batch-size 64 --workers 8 --seed 42 --output-dir models/fpo_br`. CSVs com `plate_region=Brazil` (equivale a `exportar_fpo --regiao Brazil`). Log: `logs/train_fpo_br.log`.
- 40 épocas, ~1,6 min cada (~64 min). Validação, placa inteira no recorte do gabarito: época 1 89,4% -> 6 96,7% -> 10 97,3% -> 19 97,9% -> **32 98,1% (melhor)**; não melhorou nas épocas 33 a 40.
- Exportado: `python -m training.exportar_onnx_fpo --model models/fpo_br/2026-11-14_00-09-26/best.keras --plate-config models/fpo_base/cct_s_v2_global_plate_config.yaml --out models/ocr_fpo_br.onnx`. sha256: onnx `65dfe88c...`, best.keras `e98cd74f...`.
- **Avaliação ponta a ponta** (`avaliar_fpo --limit 0 --model models/ocr_fpo_br.onnx --out models/avaliacao_fpo_br.json`, mesmas 4000 de teste, mesmo detector):

| Grupo | Original e2e | **Ajustado e2e** | Ajustado OCR isolado | Detecção |
|---|---|---|---|---|
| car/Brazilian | 86,0% | **87,4%** | 96,5% | 92,8% |
| car/Mercosur | 97,9% | **98,3%** | 99,5% | 98,8% |
| motorcycle/Brazilian | 58,1% | **94,6%** | 96,0% | 99,0% |
| motorcycle/Mercosur | 77,0% | **95,5%** | 99,6% | 96,6% |
| **todos** | **79,7%** | **94,0%** | 97,9% | 96,8% |

- Curva de confiança do ajustado (cobertura / precisão): 0.0 -> 96,8% / 97,1%; 0.9 -> 95,8% / 98,0%; **0.95 -> 94,5% / 98,8%**; 0.97 -> 92,8% / 99,4%; 0.98 -> 91,3% / 99,8%; 0.99 -> 86,8% / 99,9%. Tempo: detector 31,7 ms + OCR 14,2 ms.
- **Leitura:** o OCR deixou de ser o gargalo. O pior grupo, carro brasileiro, agora é limitado pela **detecção** (92,8%; OCR 96,5%). Próximo ganho no RodoSol: o detector.
- **Ressalvas (não ignorar):** (1) treino e teste são do RodoSol (mesma câmera, mesma região, placas do ES); a divisão não se sobrepõe, mas o ganho mede adaptação a esse cenário, **não** a placas de SP. (2) O risco de sobreajuste ao viés de letras do ES (seção 16) **não foi medido**. (3) Continua não sendo possível saber se o RodoSol estava no treino do cct-s-v2 original.
- **Decisão:** o padrão continua `FPO_MODEL=cct-s-v2-global-model`. Trocar para `models/ocr_fpo_br.onnx` só depois de comparar os dois em 50-100 fotos reais rotuladas fora do RodoSol (webcam/celular, SP). Se o ajustado não piorar nelas, promover.
- **Back_park (conferido em 14/11/2026):** a branch `fix/restaura-evento-alpr` **já foi mergeada** na `main` pelo PR #63 (`16f5a1e`). O PR #64 (`e2b1dd1`, vagas/reserva), que veio depois, mexeu nos arquivos `contract.*`, mas só acrescentou `PasswordResetTokens`. Continuam na `origin/main`: o model `EventoAlpr`, a rota `/eventos-alpr` com `alprKey`, `ALPR_API_KEY` (vazio = não configurada) e `toPlainDateTimeUtc`. Não há marcadores de conflito em `src/`. A pendência "abrir o PR" da seção 19 está resolvida.


## 21. Estado e próximos passos (14/11/2026, madrugada)
**Estado em uma frase:** o encanamento (câmera, pipeline, evento, backend) está pronto e testado. O backend já tem a integração ALPR na `main`. No teste do RodoSol, detector + OCR ajustado chegam a **94,0%** de placa inteira ponta a ponta. O que falta é **provar fora do RodoSol** (placas reais de SP, webcam) e **enviar uma leitura por veículo**.

**Sem câmera nem Senac (dá para fazer em casa)**
1. **Viés regional, medida indireta:** comparar original x ajustado no subconjunto do teste cujas posições 1 e 2 **não** usam as letras dominantes do ES (pos1 fora de O/Q/M, pos2 fora de R/P/D). Se o ajustado cair nesse subconjunto, é sinal de que decorou o viés.
2. **Votação entre quadros + novo deduplicador** (código e testes com sequências sintéticas): juntar as leituras do mesmo veículo numa janela curta, votar e enviar uma vez, no lugar de "primeira leitura passa, mesma placa bloqueada por 30 s".
3. **Ferramenta de rotulação**, pronta para os vídeos: extrai quadros, roda o detector, salva os recortes e gera um CSV para preencher o texto e marcar "detectou ou não". Depois, compara os modelos com o mesmo `evaluate`.
4. **Clipe sintético a partir do RodoSol** para o teste ponta a ponta (Milestone 9) até o backend. Atenção: o Back_park local grava no banco **compartilhado** (Neon). Ou se usa um eventId de teste e se apaga depois, ou um branch do Neon. Isso é decisão do usuário.
5. **Detector com mais dados** (`--per-folder 3000`; o atual usou 4800 das 12 000 de treino). Em CPU, ~1 h ou mais, sem supervisão. Ele é o gargalo do carro com placa antiga (92,8%).
6. **Teste de fumaça com os modelos reais** (pula sem `models/`) e um comando de regressão antes de promover qualquer modelo.
7. **Usuário:** pedir acesso a outro dataset brasileiro de pesquisa (ex.: UFPR-ALPR, do mesmo grupo do RodoSol; conferir os termos), para validar a generalização sem fotos próprias.

**Depende de câmera, local ou autorização:** coleta e rotulação de 50-100 placas reais (LGPD: autorização, fora do git); posição e resolução da webcam (`CAP_DSHOW` se precisar); limiar final do OCR pela curva real; volume real de eventos x limite de 300 req/15 min do backend; promover `models/ocr_fpo_br.onnx` a padrão.

### Votação entre quadros implementada (14/11/2026)
- `app/services/voter.py` (`PlateVoter`), ligado em `build_pipeline`. Ordem em `process_stream`: leituras do quadro -> votação -> `Deduplicator` -> worker (filtro de formato -> backend).
- **Regras:**
  - Uma leitura válida entra no grupo cujo texto votado difere dela em até 2 posições (mesmo veículo); se nenhum servir, abre um grupo novo.
  - O grupo é enviado uma vez: com `VOTE_MAX_READS` leituras (padrão 3) ou após `VOTE_GAP_FRAMES` quadros amostrados sem leitura (padrão 3), o que vier primeiro. Depois de enviado, continua absorvendo leituras do mesmo veículo sem reenviar.
  - Voto por posição com peso pela confiança. Uma combinação por posição de leituras válidas é sempre válida, então não há fallback.
  - O `captured_at` do evento é o da 1ª leitura; `ocr_confidence` é a média das leituras iguais ao resultado.
  - Leituras fora do formato não votam: passam direto e continuam contando em `invalid_plates`.
  - No fim do vídeo ou na parada da câmera, `flush()` envia o que estava pendente.
- **Por que quadros, e não segundos:** um vídeo gravado é processado mais rápido que o tempo real. Contando quadros amostrados, a regra vale igual para webcam e arquivo. O `Deduplicator` continua em segundos de relógio; em vídeo gravado, a janela de 30 s cobre muito mais vídeo do que 30 s.
- **Testes:** 14 em `test_voter.py` e 2 em `test_pipeline.py` (o 1º erro do OCR é corrigido pelo voto; o veículo não se perde no fim do vídeo). Suíte: **190 passed**.
- **Não medido:** o ganho real depende de quantos quadros cada veículo rende. Com `SAMPLE_INTERVAL_SECONDS=1.0`, um carro que passa rápido pode render só 1 ou 2 leituras. Cada quadro custa ~50 ms em CPU (detector + OCR), então baixar para 0,25-0,5 s é viável. Ajustar `SAMPLE_INTERVAL_SECONDS`, `VOTE_MAX_READS` e `VOTE_GAP_FRAMES` com vídeo real (Milestone 9).


## 22. Resumo de 13-14/11/2026 e pendências (ponto de partida da próxima sessão)
**Feito no PC de casa (RTX 3060)**
- Ambiente Windows nativo, sem WSL2: `.venv` do projeto (Python 3.11) e um venv de treino com PyTorch/CUDA em `%USERPROFILE%\.venvs\alpr-train` (seção 20).
- Detector retreinado (`models/detector.keras`, 96,8% no teste).
- Ajuste fino do fast-plate-ocr `cct-s-v2` na GPU: `models/ocr_fpo_br.onnx`, **94,0%** de placa inteira ponta a ponta no teste do RodoSol (original: 79,7%). Motos passaram de 58-77% para ~95%.
- Código:
  - `FPO_MODEL` aceita um `.onnx` próprio;
  - `exportar_fpo --regiao`;
  - `training/exportar_onnx_fpo.py`;
  - `avaliar_fpo --out`;
  - **votação entre quadros** (`app/services/voter.py`).
- 190 testes passando.
- Back_park: a integração ALPR já está na `main` (PR #63) e foi conferida depois do PR #64.
- Os modelos, `data/` e os logs ficam fora do git, **só neste PC**. Copiar `models/` (detector, `ocr_fpo_br.onnx` + `_plate_config.yaml`, `fpo_base/`) para pendrive ou nuvem antes de trocar de máquina.

**Pendências, em ordem (o que bloqueia o uso real primeiro)**
1. **Validar com placas reais fora do RodoSol** (bloqueia a troca do OCR padrão). Coletar 50-100 veículos com a webcam ou o celular, na posição real da câmera, de dia e à noite; com autorização (LGPD) e fora do git. Rotular o texto e "detectou ou não". Comparar o original com o ajustado (detecção, OCR, ponta a ponta, curva de confiança). Critério: ajustado >= original -> `FPO_MODEL=models/ocr_fpo_br.onnx` vira o padrão. Fixar o `OCR_MIN_CONFIDENCE` pela curva real (hoje 0.95, medido no RodoSol). A ferramenta de rotulação ainda não existe; é rápida de fazer quando houver vídeo.
2. **Teste ponta a ponta com vídeo (Milestone 9):** câmera ou arquivo -> pipeline -> votação -> backend. Conferir um evento por veículo, com a placa certa, no banco. Ajustar `SAMPLE_INTERVAL_SECONDS` (sugestão: 0,25-0,5 s, ~50 ms por quadro em CPU), `VOTE_MAX_READS` e `VOTE_GAP_FRAMES`. Atenção: o Back_park local grava no banco **compartilhado** (Neon); usar eventId de teste e apagar depois, ou um branch do Neon.
3. **Webcam USB real:** resolução, `CAP_DSHOW` se precisar, posição e ângulo. Conferir se a placa aparece com tamanho parecido ao do RodoSol (~125x42 px no carro).
4. **Volume de eventos** contra o limite do backend (300 req/15 min por IP), medido com vídeo real.
5. **Opcional, só se a validação real apontar:**
   - detector com mais dados (`--per-folder 3000`; o atual usou 4800 de 12 000), porque ele é o gargalo do carro com placa antiga (92,8%);
   - medir o viés regional no subconjunto de letras raras;
   - teste de fumaça com os modelos reais;
   - comando de regressão antes de promover um modelo;
   - pedir o UFPR-ALPR como teste fora do RodoSol.

**Limitações conhecidas**
- O `Deduplicator` conta segundos de relógio; num vídeo gravado (processado mais rápido que o tempo real), 30 s cobrem mais vídeo. A votação conta quadros e não tem esse problema.
- Os 94% são do RodoSol (placas do ES, mesma câmera); não valem automaticamente para SP.
- Não se sabe se o RodoSol estava no treino do `cct-s-v2` original.


## 23. Registro de 17/11/2026 (Senac): teste com placas impressas na webcam
**Situação:** sem acesso ao estacionamento, a validação real (seção 22, item 1) foi trocada, por ora, por um **teste em ambiente controlado**: placas simuladas impressas em papel, mostradas à webcam USB.

**O que existe no PC do Senac** (fora do git, conferido em 17/11):
- `models/detector.keras` (treinado aqui em 10/11; 600 por pasta, 4800 imagens) e `models/ocr.keras` antigo.
- OCR fast-plate-ocr **original** `cct-s-v2-global-model` no cache (`%USERPROFILE%\.cache\fast-plate-ocr`). O `.env` daqui usa `RECOGNITION_MODE=fpo` com ele.
- **Não** tem o `models/ocr_fpo_br.onnx` ajustado (94%), que ficou no PC de casa. Trazer no pendrive o `.onnx` + `ocr_fpo_br_plate_config.yaml` e usar com `--fpo-model models/ocr_fpo_br.onnx`.
- `data/rodosol` completo (20 000 imagens).
- Teste rápido em 17/11: detector + `cct-s-v2` original leram certo 4 imagens do RodoSol (uma por grupo).

**Ferramentas novas (`experiments/`)**
- `experiments/folha_placas.py`: gera placas **simuladas** (desenhadas com Pillow, sem imagem de dataset nem de carro real), texto aleatório em formato válido (`--seed 7` fixa o resultado).
  - Saída em `experiments/folha_placas/` (no `.gitignore`): `folha_1.png`, `folha_2.png` (A4, 300 dpi, dividida na horizontal: Mercosul em cima, antiga embaixo), `folha_placas.pdf` (as duas páginas, para imprimir frente e verso) e `gabarito.csv`.
  - Gabarito atual: folha 1 = `IDQ1R12` (Mercosul) e `JBN0614` (antiga); folha 2 = `CKG8N07` e `VDF9551`.
  - Placa de carro 40x13 cm impressa a 47,5% (19 x 6,2 cm); fonte Bahnschrift do Windows (estilo DIN, **não** é a FE-Schrift/Mandatory oficial). Imprimir em "tamanho real"/100%.
  - Sem rótulo de texto na folha: a ideia era evitar detecções falsas, mas elas continuaram (ver abaixo).
- `experiments/webcam_placas.py`: teste manual ao vivo, com janela. Usa o `CameraSource` real, o detector e o `FastPlateReader` com os limiares do `.env`.
  - Desenha cada detecção: **verde** = texto igual ao gabarito, **vermelho** = passou nos limiares mas errado, **cinza** = abaixo dos limiares (o serviço descartaria). Mostra det/ocr e largura em px.
  - No topo: resolução, ms por quadro e a **faixa ideal de largura da placa** (35-80 px na entrada de 384 px do detector, convertida para a resolução da câmera; em 640 px de largura: ~58-133 px).
  - Opções: índice da câmera (padrão 0), `--dshow`, `--largura/--altura`, `--fpo-model`, `--gabarito`. Teclas: `s` salva quadro, `q`/Esc sai.
  - Grava `experiments/webcam/leituras_<data>.csv` (no `.gitignore`) e imprime um resumo: leituras aceitas por texto, as fora do gabarito e as placas do gabarito nunca lidas.
  - Mostra a placa completa de propósito (ferramenta de desenvolvimento, só com placas simuladas).

**Verificação feita (sem webcam; nenhuma câmera estava conectada nos índices 0-2)**
- `webcam_placas` rodou de ponta a ponta com um vídeo sintético (folha antiga rolando em 640x480): janela, CSV e resumo funcionaram.
- Placas simuladas reduzidas ao tamanho da webcam (640x480, leve desfoque), detector + `cct-s-v2` original: **14 de 16 leituras certas**.
  - `JBN0614`, `CKG8N07` e `VDF9551` foram lidas certo em 70, 100, 130 e 180 px de largura.
  - `IDQ1R12` errou abaixo de ~130 px (`IDQ1R112`, `IDQ1R122`) e acertou a partir de 130 px.
  - Detecções falsas pequenas (20-74 px, texto tipo `C8888`) aparecem na borda/fundo; o OCR descarta pela confiança (~0,40 < 0,95).
- Isto é simulação digital: o número que vale é o da folha impressa na webcam (próximo passo).

**Ambiente (`.venv` do Senac)**
- A `.venv` (criada com uv) não tinha pip: instalado com `python -m ensurepip`.
- O `opencv-python-headless` (dependência transitiva, está no lock) sobrescrevia o `opencv-python` e o `cv2.imshow` não funcionava (`GUI: NONE`). Corrigido com `pip install --force-reinstall --no-deps opencv-python==5.0.0.93`. **Se a `.venv` for recriada pelo lock, o problema volta**; repetir o comando.
- Pillow instalado (13.0.0) para `folha_placas.py`; adicionado ao `requirements-dev.txt`. Os locks (`requirements.lock`, `requirements-gpu.lock`) **não** foram regenerados (sem uv aqui).

**Próximos passos**
1. Imprimir `folha_placas.pdf`, conectar a webcam e rodar `.venv\Scripts\python.exe -m experiments.webcam_placas`.
2. Registrar: resolução da câmera, distância em que a placa entra na faixa ideal, acerto por placa com luz normal, contraluz e ângulo de ~30°, e se precisou de `--dshow`. Papel a 47,5% da placa real: a distância equivalente para uma placa real é ~2,1x maior.
3. Com o `ocr_fpo_br.onnx` trazido de casa, repetir com `--fpo-model models/ocr_fpo_br.onnx` e comparar.
4. Depois: vídeo sintético até o backend (seção 22, item 2), com branch do Neon ou `eventId` de teste.


## 24. Registro de 18/11/2026 (Senac): modelos de casa trazidos, 1º teste na webcam e limiar do OCR em 0.97
**Modelos e dados do PC de casa copiados para o Senac** (pendrive `E:\alpr_park`, mesmo commit git `cf544b3`; só arquivos fora do git):
- Agora o Senac tem `models/ocr_fpo_br.onnx` + `ocr_fpo_br_plate_config.yaml` (ajustado, 94%), `models/fpo_base/`, os treinos `models/fpo_*`, `models/avaliacao_fpo_br.json`, `data/fpo/` e os logs de casa (`logs/train_fpo_br.log`, `logs/train_detector_casa.log` etc.).
- **Detector:** `models/detector.keras` agora é o retreinado em casa (13/11; sha256 `e4696ddb...`, val_loss 0,0079, 96,8% no teste). O antigo do Senac (10/11; `57be8512...`, val_loss 0,0090, 96,6%) e a avaliação feita com ele (`avaliacao_fpo_integrado.json`) ficaram em `models/senac_10-11/`.
- Teste rápido: o `.onnx` ajustado carregou pelo `FastPlateReader` e leu certo 4 recortes do RodoSol (um por grupo, confiança 0,95-0,995).
- O `.venv` de casa não foi copiado: os caminhos dele são da outra máquina.

**Webcam:** Logitech C920e (USB `VID_046D&PID_08B6`), índice 0, funciona com `--dshow`. Quadros por segundo medidos com DirectShow: 640x480 ~30; 1280x720 ~10; 1920x1080 ~5. O formato padrão do DirectShow limita a taxa em alta resolução; MJPG não foi testado.

**Teste ao vivo** (`experiments.webcam_placas 0 --dshow --largura 1280 --altura 720 --fpo-model models/ocr_fpo_br.onnx`):
- Folha impressa na mão, luz do laboratório; 20:29-20:36, ~2 660 quadros, ~210 ms por quadro (detector + OCR em CPU). CSV: `experiments/webcam/leituras_20261118_202906.csv` (fora do git). Foto: `docs/img/webcam_placas_20261118.jpg` (no README).
- Leituras aceitas por placa do gabarito (limiar antigo 0.95): `JBN0614` 281, `IDQ1R12` 222, `CKG8N07` 108, `VDF9551` 51. As 4 foram lidas.
- Largura da placa nas leituras certas: 134-374 px (mediana ~240). Nenhuma leitura certa abaixo de ~130 px: não se sabe se a folha foi afastada além disso. A faixa "ideal" mostrada na janela em 1280x720 é 117-267 px.
- **Erros aceitos com 0.95:** 14 de 676 (2%), como `JBN0611` (7x), `IDQ1R72` (3x), `JDN0614`, `CKG8N01`, `VDF9555`, `IBN0614`. Todos com confiança do OCR de 0,955 a 0,962 e isolados: a votação entre quadros os descartaria.
- **Curva na webcam** (det >= 0.6, sem filtro de formato): 0.95 -> 678 aceitas / 16 erradas; 0.96 -> 651 / 7; **0.97 -> 603 / 0**; 0.98 -> 498 / 0.
- **Fundo:** ~9 300 detecções falsas com det >= 0.6 (computadores, lousa); o OCR rejeitou todas (confiança máxima 0,969, abaixo de 0.97).

**Decisão: `OCR_MIN_CONFIDENCE=0.97`** (antes 0.95). Alterados: `.env` local, comentário do `.env.example` (o valor continua vazio, porque o modo `fake` usa `MIN_CONFIDENCE`), `scripts/preparar_treino_gpu.sh`, README, `docs/plano_ocr.md`, `docs/senac.md`. No RodoSol, 0.97 = 92,8% de cobertura / 99,4% de precisão (seção 21). Na webcam perde ~9% das leituras certas, o que custa pouco: o veículo aparece em vários quadros. Continua a valer conferir com placas reais (seção 22, item 1).

**Correção no `experiments/webcam_placas.py`:** fechar a janela no X não encerrava o script (a câmera seguia ligada e o resumo não saía). Agora o X encerra como `q`/Esc (`cv2.getWindowProperty(..., WND_PROP_VISIBLE)`).

**Limitações:** papel a 47,5% do tamanho real, fonte Bahnschrift (não oficial), só 4 placas, luz de escritório, sem ângulo nem contraluz. Não é número de placa real; serve para escolher o limiar e conferir a câmera.

**Próximos passos**
1. Completar o teste na webcam: distância máxima (até a placa sumir), contraluz, ângulo de ~30°, e o OCR original (sem `--fpo-model`) para comparar com o ajustado.
2. Vídeo até o backend (seção 22, item 2), já com 0.97, `SAMPLE_INTERVAL_SECONDS` 0,25-0,5 e branch do Neon ou `eventId` de teste.
3. Placas reais (seção 22, item 1) para decidir se `FPO_MODEL=models/ocr_fpo_br.onnx` vira o padrão e confirmar o 0.97.


## 25. Registro de 23/11/2026 (Senac): integração com o backend conferida para o deploy na Azure
**Repos atualizados** (`git pull`): Front_Park +31 commits, Back_park `main` +44 (`aed2e5f`), py_vision_park sem mudanças. A branch `fix/restaura-evento-alpr` do Back_park (já no PR #63, 13/11) foi apagada no local e no GitHub; o conteúdo dela continua intacto na `main`.

**Integração conferida (só leitura + testes locais, sem gravar no banco)**
- Contrato igual dos dois lados: `POST /eventos-alpr`, `X-API-Key`, body camelCase estrito (`createEventoAlprBody` no Back_park = `PlateEvent` aqui), idempotência por `eventId`, 503 sem `ALPR_API_KEY` (o cliente não reenvia).
- Commits novos do Back_park (helmet/CSP, CORS, `originGuard`, workflows) não afetam o ALPR: o `originGuard` só bloqueia quando há `Origin`, e o httpx não manda. O `limiter` global (300 req/15 min por IP) vale para `/eventos-alpr`.
- Back_park: `tsc --noEmit` e `npm run build` ok. py_vision_park: 192 passed, 2 skipped (os ponta a ponta, que exigem `E2E_BACKEND_URL`).

**Bloqueios para usar o backend na Azure**
1. **Host da API não existe no DNS:** `api-t13-tecinfo`, `api-t13-teste`, `apit13-tecin` e `apit13teste` `.azurewebsites.net` dão NXDOMAIN (DNS do Senac e 8.8.8.8). O Front_Park usa `api-t13-tecinfo` no `.env.production` e no CSP de `public/_headers`. Pegar a URL real no portal (talvez com o sufixo único `<app>-<hash>.<região>-01.azurewebsites.net`) ou o app foi apagado. Sem Azure CLI nesta máquina.
2. **`ALPR_API_KEY` só nos secrets do GitHub:** valem no build/teste do Actions, não no App Service. Cadastrar em App Service → Variáveis de ambiente (mínimo 32 caracteres) e usar o mesmo valor em `BACKEND_API_KEY`.
3. **Workflow `main_api-t13-teste.yml` com YAML quebrado** (`steps` fora do job, `deploy` dentro do build, upload da pasta e `unzip release.zip` no deploy). Corrigido em 23/11 no Back_park, no mesmo formato dos outros três workflows (zip -> upload -> download -> unzip). Validado só como YAML; ainda não rodou no GitHub.

**Decisão pendente: onde roda o microsserviço.** Ele lê a câmera diretamente; na Azure só funciona com stream acessível pela internet (RTSP/HTTP), webcam USB não. Alternativa comum: rodar num PC ao lado da câmera e mandar os eventos para a API na Azure. Se for na Azure: falta Dockerfile, levar os modelos (fora do git) e CPU para ~210 ms por quadro.

**Próximos passos**
1. Obter a URL real da API e cadastrar `ALPR_API_KEY` no App Service.
2. Rodar `tests/integration/test_backend_real.py` contra ela (`E2E_BACKEND_URL`, `E2E_BACKEND_API_KEY`). Grava no banco compartilhado (Neon) com `eventId` de teste e apaga no fim: só com autorização.
3. Decidir onde o microsserviço roda; depois Dockerfile/deploy.


## 26. Registro de 28/11/2026 (casa): a câmera reconhece placas cadastradas e conversa com a API (demonstração)
**Repos atualizados** (`git pull`): Back_park e Front_Park sem conflito. No alpr_park o pull deu conflito porque o commit local `cf544b3` tinha sido reescrito no remoto como `df21830` (conteúdo idêntico, diff vazio); resolvido com `git merge --abort` + `git rebase origin/main`, que descartou a cópia local.

**Hospedagem conferida**: API no Azure App Service `apit13-tecin` (`https://apit13-tecin-dne5h7gydzbvgzhn.centralus-01.azurewebsites.net`, HTTP 200); site no Cloudflare Workers (`https://front-park.felipesantosten.workers.dev`, HTTP 200). O bloqueio 1 da seção 25 (DNS) está resolvido: era a URL com sufixo único. O bloqueio 2 também: `POST /eventos-alpr` sem chave dá **401** (com a chave ausente no servidor seria 503), então a `ALPR_API_KEY` está no App Service. No fim do dia o usuário trouxe o valor e ele foi conferido (ver "Chave da Azure conferida" abaixo).

**Objetivo**: demonstração para o Senac sem câmera de rede: webcam + placas impressas -> API -> resposta de "placa cadastrada?" na tela e no site do vigilante. Câmera de rede no estacionamento só se o projeto for aprovado.

**Feito (decisão de negócio no backend, a câmera só lê e mostra)**
- Back_park: `identificarPlaca` (funcionário / funcionário inativo / visita ou reserva de hoje / visitante sem reserva / não cadastrada; placa antiga = Mercosul convertida; "hoje" no fuso de São Paulo). `POST /eventos-alpr` devolve `identificacao`; novo `GET /eventos-alpr` (login vigilante/admin, RBAC `eventosalpr` só leitura). Sem mudança de schema/banco.
- Front_Park: painel "Leituras da câmera" na tela do vigilante (`js/pages/vigilante/alpr.js`), atualiza a cada 10 s (limite da API é por IP e o Senac sai por um IP só), toast na leitura nova, para de consultar em 403/404.
- alpr_park: `RespostaBackend`/`Identificacao` em `app/schemas/events.py` (tolerante a backend antigo); `BackendClient.send` devolve a resposta em vez de `bool`; worker conta `registered_plates` e loga só o final da placa; `RecognitionPipeline.step()`/`finish()` (o `process_stream` usa os dois); `experiments/demo_portaria.py` (janela com a resposta da API, envio em thread); `folha_placas.py --placas` (imprime as placas cadastradas); roteiro em `docs/demo.md`.
- Correções de ambiente: `requirements.lock` não tinha o `pillow` que o `requirements-dev.txt` pedia (regenerado; só entrou `pillow==13.0.0`). O `fast-plate-ocr` instala `opencv-python-headless`, que sobrescrevia o OpenCV com janela (`cv2.imshow` falhava); o `iniciar.py` agora reinstala o `opencv-python` do lock depois do sync.

**Verificado (nada no Neon; banco Postgres descartável local, porta 55432, schema por `prisma db init`)**
- Back_park: `tsc` ok; `npm test` 19/19 contra o banco local (inclui os testes novos e os antigos de CORS/RBAC). Obs.: `npm ci` falha porque o `package-lock.json` está fora de sincronia com o `package.json` (`@emnapi/*`); usei `npm install` e devolvi o lock.
- alpr_park: 201 passed, 2 skipped; os 2 ponta a ponta (`test_backend_real.py`) passaram contra a API local.
- Demo com detector + OCR reais num vídeo sintético das placas impressas, contra a API local: as 6 placas lidas e classificadas certo (funcionário, antiga=Mercosul, inativo, visita, sem reserva, não cadastrada).
- Site local (Vite -> API local) logado como vigilante: o painel lista as leituras e mostrou sozinho uma leitura nova em ~10 s, sem erro no console. Front: build ok; `npm test` 24/28, as mesmas 4 falhas de antes das mudanças (não relacionadas).

**Chave da Azure conferida (28/11, fim do dia)**
- O usuário trouxe o valor da `ALPR_API_KEY` (hospedagem feita pelo Felipe). Teste **sem gravar no banco**: `POST /eventos-alpr` na Azure com a chave e corpo `{}` respondeu **400** (erros de validação do corpo), e com uma letra trocada na chave, **401** "Chave de API inválida". A chave é checada antes do corpo, então 400 = chave aceita. É o mesmo valor do App Service.
- O valor **não** foi gravado em nenhum arquivo (nem versionado nem `.env`); vai no `.env` do notebook da demo como `BACKEND_API_KEY`.
- A API na Azure ainda roda o código **antigo**: aceita o evento, mas não devolve `identificacao` e não tem `GET /eventos-alpr` (o painel do site fica "indisponível" e a demo mostra "não devolveu identificação") até o deploy do Back_park.

**Documentação atualizada neste repo**: README (introdução, OpenCV, contrato com `identificacao`, seção da Azure com a chave conferida e o jeito de testar uma chave sem gravar, seção da demonstração), `docs/demo.md` (roteiro completo: preparação, cadastro das placas, impressão, apresentação, problemas comuns, ensaio local sem a Azure, câmera de rede no futuro), `.env.example` (URL da Azure e de onde vem a chave). Também: `Back_park/README.md` (rotas e tabela de situações) e `Front_Park/README.md` (painel do vigilante).

**Estado do git em 28/11**: as mudanças dos três repos estão **sem commit**, na `main` local de cada um. O usuário decide commit/PR; o merge na `main` do Back_park dispara o deploy na Azure.

**Não verificado**: a demo contra a Azure (depende do deploy) e com a webcam (nenhuma webcam usada nesta sessão). O teste ponta a ponta contra a Azure grava no Neon: só com autorização.

**Próximos passos (segunda, 30/11)**
1. Commit em branch + PR nos três repos; publicar Back_park (merge na `main` = deploy na Azure) e Front_Park (Cloudflare). Depois do deploy, conferir: `GET /eventos-alpr` sem login dá 401 "Token não fornecido" (antes do deploy dava 401 "Chave de API inválida").
2. No notebook da demo: `.env` com `BACKEND_URL` da Azure e `BACKEND_API_KEY` (valor já conferido), `RECOGNITION_MODE=fpo`, `OCR_MIN_CONFIDENCE=0.97`, modelos em `models/`, `python iniciar.py`.
3. Cadastrar pelo site os veículos/visita da tabela do `docs/demo.md`, imprimir as placas e ensaiar com a webcam.
4. Rodar `tests/integration/test_backend_real.py` contra a Azure (grava `teste-e2e-*` no Neon; apagar depois, só com autorização).


## 27. Registro de 28/11/2026 (noite): publicação, bug de sessão do vigilante e guia da demo
**Publicado**: o usuário mergeou os PRs `feat/alpr-placas-cadastradas` (Back_park #86, Front_Park #56, alpr_park #1). Commits só com a identidade dele, sem a linha de coautoria do Claude (pedido explícito). O deploy do Back_park na Azure levou ~10 min (o workflow roda `npm install`, build e `npm test` contra o Neon antes de publicar); às 23:53 `GET /eventos-alpr` sem login já respondia 401 "Token não fornecido" (rota nova no ar).

**Bug: o vigilante era deslogado ao abrir a tela** (causado pelo painel novo)
- O site foi publicado antes da API. O painel "Leituras da câmera" chamava `GET /eventos-alpr`; a API antiga só tinha o POST com chave e respondia 401 "Chave de API inválida"; o `api.js` do Front_Park trata **todo** 401 como sessão expirada (`parkschool:session-expired`) e deslogava.
- Correção (Front_Park `fix/painel-alpr-sessao`, PR #57, mergeado; o usuário confirmou que funcionou): `api()` ganhou a opção `expireSessionOn401` (padrão `true`); o painel usa `false` e, com 401/403/404, mostra "indisponível" e para de consultar. Sessão vencida de verdade continua sendo pega pelas outras chamadas da tela. Teste novo em `tests/login.test.js`; `npm test` 25/29 (as 4 falhas já existiam).
- Lição: num painel acessório, um erro da própria rota não pode derrubar a sessão; e publicar o backend **antes** do front quando o front depende de rota nova.

**Guia da demonstração com câmera USB**: `docs/demo.md` reescrito como guia passo a passo (como funciona, o que precisa, preparação com `.env`/modelos/teste da câmera/teste da chave sem gravar, cadastro e impressão das placas, montagem no dia, roteiro de 5 min, problemas comuns, plano B local sem internet, demo × projeto final com câmera de rede, limpeza depois). Comando recomendado (igual ao teste de 18/11 com a C920e): `demo_portaria 0 --dshow --largura 1280 --altura 720`, com `FPO_MODEL=models/ocr_fpo_br.onnx` e `OCR_MIN_CONFIDENCE=0.97` no `.env`.

**Ainda não feito**: a demo com webcam contra a Azure (nenhuma webcam nesta máquina; o caminho completo só foi testado com vídeo e API local) e o ensaio no local da apresentação.

## 28. Registro de 01/12/2026 (Senac, noite): câmera ao vivo dentro do site (código pronto, falta testar)
Plano completo em `parkschool/PLANO-camera-ao-vivo.md` (fora dos repos). Ideia: a tela do vigilante, aberta com `?camera=local`, mostra o vídeo da webcam e prova que a API gravou a leitura (`idEventoAlpr` conferido no `GET /eventos-alpr`). A webcam continua sendo lida só pelo Python; o navegador nunca usa `getUserMedia`.

**Feito neste repo (commit direto na `main`, autorizado pelo usuário)**
- `app/schemas/events.py`: `RespostaBackend.id_evento_alpr` (lê `idEventoAlpr` do POST; `None` se faltar ou não for int). Testes novos em `tests/unit/test_backend_client.py`.
- `experiments/transmissao.py` (novo): `Transmissao(porta, origens)`, `ThreadingHTTPServer` só em `127.0.0.1`. `GET /video.mjpg` (MJPEG, no máximo ~15 quadros/s por cliente) e `GET /status.json` (`no-store`), CORS só para as origens do site, `OPTIONS` com `Access-Control-Allow-Private-Network`. No Windows **sem** `SO_REUSEADDR`, para que uma porta ocupada dê erro em vez de duas demos na mesma porta. Testes em `tests/unit/test_transmissao.py` (7).
- `experiments/demo_portaria.py`: `--stream`, `--porta` (8765), `--origem` (repetível). `Resultado` ganhou `seq`, `id_evento` e `como_dict()` (formato do `ultimo` no status). Com `--stream --sem-janela`, não abre janela e o vídeo vai só para o site.
- `docs/demo.md`: diagrama, passo 7 da seção 1, montagem na 4.1 com `--stream` e o aviso de rede local do Chrome, linhas novas em "Problemas comuns".
- Testes: `test_transmissao.py` e `test_backend_client.py` passam (29). Suíte completa: 201 passaram; as 3 falhas e o erro de coleta são de módulos ausentes (TensorFlow e `fast_plate_ocr`), porque a `.venv` desta máquina do Senac foi criada às pressas só com o básico (Python 3.14, sem TF). Em casa, rodar a suíte completa na `.venv` de verdade.

**Front_Park (repo da equipe)**: branch `feat/camera-ao-vivo` com push (commit `a3647fc`), **sem PR**: o usuário abre. Painel "Câmera ao vivo" (`js/pages/vigilante/camera-ao-vivo.js` + `camera-prova.js`, com as funções puras `montarProva`/`portaDaCamera` testadas), CSP de `public/_headers` liberando `http://127.0.0.1:8765` em `img-src`/`connect-src`, e destaque do evento no painel "Leituras da câmera". `npm test`: os testes novos passam; as 4 falhas são as mesmas da `main` (admin.css, Font Awesome no login, login/sessão).

**Git (regras combinadas em 01/12)**
- alpr_park: o usuário é o único responsável; commit e push direto na `main` (`85a3102` código, `d9cb5d4` e o seguinte: docs/contexto).
- Front_Park e Back_park são da equipe: commit numa branch separada e push; **o usuário abre o PR**.
- Commits só com a identidade do usuário, sem a linha `Co-Authored-By` do Claude. O commit do Front saiu com ela por engano e foi refeito (`git commit --amend` + `push --force-with-lease` só na branch `feat/camera-ao-vivo`): o hash passou de `bbf170a` para `a3647fc`.

**Documentação**: README (resumo da demo com `--stream` e o painel "Câmera ao vivo") e `docs/demo.md` (seções 1, 4.1, 4.2, 4.3 e 5). No Front_Park, a seção "Câmera ao vivo (demo da portaria)" do README.

**Estado das máquinas**: a `.venv` do alpr_park no notebook do Senac foi criada nesta noite só para os testes (Python 3.14, sem TensorFlow nem `fast_plate_ocr`, com `opencv-python-headless`). Não serve para rodar a demo; em casa, usar a `.venv` completa.

**Não verificado (nenhuma webcam nem a demo rodando nesta máquina)**: `demo_portaria --stream` de verdade (precisa dos modelos/TF), o painel no navegador e a CSP no site publicado. `demo_portaria.py` só foi compilado.

**Próximos passos (em casa)**
1. Rodar a suíte completa do alpr_park na `.venv` com TF.
2. Validação manual da seção 3 do plano: `demo_portaria video.mp4 --stream --sem-janela` + `npx vite` no Front_Park (branch `feat/camera-ao-vivo`) + `http://localhost:5173/pages/tela-vigilante.html?camera=local`. Testar também `http://127.0.0.1:8765/video.mjpg` e `/status.json` direto no navegador.
3. Abrir o PR do Front_Park; depois do merge e do deploy no Cloudflare, conferir a CSP e o aviso de rede local no site publicado.
4. Ensaiar com a webcam USB.
