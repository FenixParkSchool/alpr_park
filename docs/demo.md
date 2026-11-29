# Demonstração: a câmera reconhece placas cadastradas e conversa com a API

Sem câmera de rede, a demonstração usa a **webcam do notebook** e **placas impressas**. O caminho é o mesmo do sistema real:

```
webcam -> detector + OCR (este repo) -> votação entre quadros -> POST /eventos-alpr (API na Azure)
       -> a API procura a placa no cadastro (funcionário, visita/reserva de hoje, visitante)
       -> responde: autorizado / atenção / não cadastrada
       -> a janela da demo mostra a resposta; o site do vigilante mostra a leitura em "Leituras da câmera"
```

Endereços:
- API: `https://apit13-tecin-dne5h7gydzbvgzhn.centralus-01.azurewebsites.net` (Azure App Service `apit13-tecin`)
- Site: `https://front-park.felipesantosten.workers.dev` (Cloudflare Workers), tela do vigilante em `/pages/tela-vigilante.html`

## 1. Uma vez, antes do dia

1. **Publicar as três mudanças** (Back_park, Front_Park e este repo). A API e o site só passam a identificar a placa depois do deploy:
   - Back_park: o merge na `main` dispara o deploy na Azure (`.github/workflows/main_apit13-tecin.yml`).
   - Front_Park: publicar no Cloudflare como o grupo já faz (o repo tem `wrangler.jsonc`; não há workflow de deploy no GitHub).
   - Conferir: `POST /eventos-alpr` sem chave continua dando 401, e `GET /eventos-alpr` sem login dá 401 (antes dava 401 "Chave de API inválida"; agora pede login).
2. **Chave da API.** A `ALPR_API_KEY` está cadastrada no App Service e foi **conferida em 28/11/2026** (a chave passou na autenticação da API na Azure). Quem não tiver o valor pede a quem administra a Azure; ele não fica em nenhum arquivo do repositório. No notebook da demo, criar o `.env` a partir do `.env.example`:
   ```
   CAMERA_SOURCE=0
   BACKEND_URL=https://apit13-tecin-dne5h7gydzbvgzhn.centralus-01.azurewebsites.net
   BACKEND_API_KEY=<o mesmo valor de ALPR_API_KEY>
   RECOGNITION_MODE=fpo
   OCR_MIN_CONFIDENCE=0.97
   ```
3. **Ambiente e modelos.** `python iniciar.py` cria o `.venv` e instala o lock (e já corrige o OpenCV para ter janela; ver "Problemas"). Os modelos **não vêm no git**: copiar `models/detector.keras` (e `models/ocr_fpo_br.onnx` + `models/ocr_fpo_br_plate_config.yaml`, se for usar o OCR ajustado) do PC do Senac/de casa. O OCR padrão (`cct-s-v2-global-model`) é baixado na 1ª execução, então precisa de internet uma vez.
4. **Cadastrar no sistema** (pelo site, com login de admin/funcionário), com placas inventadas:
   | Para mostrar | O que cadastrar | Resposta esperada |
   |---|---|---|
   | Funcionário | funcionário ativo + veículo `SNC1A23` | verde, "Funcionário: …" |
   | Visita do dia | visitante + veículo `FNX4B56` + **reserva para o dia da demo** | verde, "Visita: … · vaga N · horário" |
   | Visitante sem reserva | visitante + veículo `PRK7C89`, sem reserva | âmbar, "Visitante sem reserva hoje" |
   | Placa antiga = Mercosul | veículo cadastrado como `SNC2024`, imprimir `SNC2A24` (ou o contrário) | verde: é o mesmo carro |
   | Desconhecida | nada (`XYZ9H87`) | vermelho, "Placa não cadastrada" |
   Antes de cadastrar, confira se a placa já não existe: a placa do veículo é única no banco.
5. **Imprimir as placas** (A4, escala 100% / tamanho real; 2 placas por folha):
   ```
   .venv\Scripts\python.exe -m experiments.folha_placas --placas SNC1A23,FNX4B56,PRK7C89,SNC2A24,XYZ9H87
   ```
   Saída em `experiments/folha_placas/folha_placas.pdf`. O formato (Mercosul ou antigo) sai do texto da placa.

## 2. No dia

1. Abrir o site, entrar como **vigilante** e deixar a tela do vigilante aberta (o painel "Leituras da câmera" atualiza sozinho a cada 10 s).
2. No notebook com a webcam:
   ```
   .venv\Scripts\python.exe -m experiments.demo_portaria
   ```
   (`1 --dshow --largura 1280 --altura 720` se a webcam for outra ou não abrir; `q` sai, `s` salva o quadro.)
3. Mostrar cada folha para a webcam, de frente, a uns 40–80 cm. A placa precisa ocupar ~10–20% da largura da imagem (o topo da janela mostra os ms por quadro). Em ~1 s a leitura é votada e enviada; a faixa de baixo mostra a resposta da API, e o site recebe a leitura em seguida.
4. A mesma placa só é reenviada depois de 10 s (`--repetir-apos`), para não repetir enquanto ela continua na frente da câmera.

O que dizer: a câmera só lê e envia a placa; **quem decide é o sistema** (cadastro e reservas no banco). Trocar a webcam por uma câmera de rede não muda nada no resto.

## 3. Problemas comuns

| Sintoma | Causa | O que fazer |
|---|---|---|
| "API recusou a chave" | `BACKEND_API_KEY` diferente da `ALPR_API_KEY` do App Service | copiar de novo o valor (sem espaços nem aspas). Para conferir sem gravar nada: `POST /eventos-alpr` com a chave e corpo `{}`; 400 = chave aceita, 401 = errada |
| "API sem ALPR_API_KEY configurada" | variável apagada do App Service | cadastrar de novo no portal da Azure e reiniciar o app |
| "não devolveu identificação" | a API na Azure ainda é a versão antiga | fazer o deploy do Back_park (passo 1.1) |
| "API fora do ar ou sem rede" | Wi-Fi/proxy, ou a API dormindo | abrir a URL da API no navegador e tentar de novo; a 1ª chamada depois de parada pode levar alguns segundos |
| `cv2.error ... The function is not implemented` | o `opencv-python-headless` (vem com o fast-plate-ocr) sobrescreveu o OpenCV com janela | `uv pip install --python .venv --reinstall --no-deps opencv-python==5.0.0.93` (o `iniciar.py` já faz) |
| Câmera não abre | outro programa usando a webcam, ou o driver | fechar Teams/Meet; tentar `--dshow` ou outro índice (`1`) |
| Lê errado ou não lê | placa longe/perto demais, reflexo, ângulo | aproximar até a placa ocupar ~15% da largura; evitar luz refletindo no papel |
| A placa lida não aparece no site | a tela do vigilante atualiza a cada 10 s; perfil sem acesso | esperar; entrar como vigilante ou admin |
| Muitas requisições (429) | limite da API: 300 req / 15 min **por IP**, e no Senac todos saem pelo mesmo IP | fechar abas do site que não estão em uso |

## 4. Ensaio sem a Azure (opcional)

Dá para ensaiar tudo no próprio notebook, com um banco descartável e sem tocar no Neon:
1. Criar um Postgres local vazio e aplicar o schema: no Back_park, `npx prisma db init --db postgresql://...` (rodar no PowerShell, a partir de `C:\...`, por causa de um bug de maiúscula da letra do drive).
2. Subir a API local: `DATABASE_URL=... JWT_SECRET=<32+ caracteres> ALPR_API_KEY=<32+ caracteres> PORT=3099 node dist/server.js` (depois de `npm run build`).
3. No Front_Park: `VITE_API_BASE_URL=http://localhost:3099 npx vite` e abrir `http://localhost:5173`.
4. A demo: `--backend-url http://localhost:3099` (e `BACKEND_API_KEY` igual à `ALPR_API_KEY` do passo 2).
5. Sem webcam, também aceita um arquivo de vídeo: `... demo_portaria video.mp4 --sem-janela` (só terminal).

## 5. Depois: câmera de rede no estacionamento

Quando houver uma câmera IP no estacionamento do Senac, o caminho é o **serviço** (`app/main.py`), não esta demo:
- `CAMERA_SOURCE=rtsp://usuario:senha@ip:554/...` (stream da câmera), `SAMPLE_INTERVAL_SECONDS` entre 0,25 e 0,5.
- Rodar num PC/mini PC na rede da câmera (ou na Azure, se o stream for acessível pela internet; nesse caso falta Dockerfile e levar os modelos).
- O serviço manda os mesmos eventos; o site do vigilante mostra as leituras igual.
- Falta validar com placas reais: distância, ângulo, contraluz, chuva, à noite. O limiar 0.97 foi medido só com papel e luz de escritório.
