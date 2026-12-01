# Guia da demonstração com câmera USB

Como apresentar o reconhecimento de placas do ParkSchool **sem câmera de rede**: uma webcam USB ligada a um notebook lê placas **impressas em papel**, e o sistema publicado (API na Azure + site) diz se a placa está cadastrada.

> Resumo: o notebook faz o papel da "câmera inteligente" da portaria. Ele lê a placa e pergunta ao sistema; o sistema responde quem é. A única diferença para o projeto final é a câmera: hoje uma webcam na mão, no futuro uma câmera de rede fixa no estacionamento.

---

## 1. Como funciona

```
 [placa impressa]                                   NUVEM
        |                          +--------------------------------------+
        v                          |  API (Azure)          Banco (Neon)    |
 [webcam USB] --cabo--> [NOTEBOOK] |  POST /eventos-alpr -> procura a placa|
                       alpr_park   |  <- "Funcionário: Maria" / "Não       |
                       (detecta,   |      cadastrada" ...                  |
                        lê, vota)  |                                       |
                          |  ^     |  GET /eventos-alpr                    |
                          |  |     +------------------|-------------------+
                          v  |                        v
                  janela da demo:              site, tela do vigilante:
                  faixa verde/âmbar/vermelha   painel "Leituras da câmera"
                          |                           ^
                          | --stream: vídeo + status  |
                          +-- http://127.0.0.1:8765 --+ painel "Câmera ao vivo"
                              (só no notebook)          (?camera=local)
```

1. A **webcam** fica ligada no notebook por USB. Ela não fala com a internet: quem lê as imagens é o programa `alpr_park`, rodando no notebook.
2. O programa **acha a placa** na imagem (detector), **lê os caracteres** (OCR) e junta algumas leituras seguidas da mesma placa (**votação**, ~1 s), para mandar **uma leitura por carro**.
3. Ele envia a placa para a **API na Azure** (`POST /eventos-alpr`, com a chave `BACKEND_API_KEY`).
4. A API grava a leitura e **procura a placa no banco**: veículo de funcionário? visita com reserva hoje? visitante sem reserva? Responde com a **situação** e uma mensagem.
5. A **janela da demo** mostra a resposta na hora (faixa colorida embaixo).
6. O **site** (tela do vigilante) mostra a mesma leitura no painel "Leituras da câmera" em até 10 s.
7. Com `--stream`, o programa também publica o **vídeo e o status** em `http://127.0.0.1:8765` (só no próprio notebook). A tela do vigilante aberta com `?camera=local` mostra o painel **"Câmera ao vivo"**: o vídeo, a resposta da API e a prova de que ela gravou a leitura ("✓ API recebeu · evento #123 gravado..."). O site confere esse id no `GET /eventos-alpr` e destaca o evento no painel "Leituras da câmera".

Quem decide é o **sistema** (cadastro e reservas no banco), não a câmera. Por isso, cadastrar ou apagar um veículo no site muda a resposta da próxima leitura.

| Cor na janela | Situação devolvida pela API | Quando |
|---|---|---|
| Verde, **AUTORIZADO** | `FUNCIONARIO` | veículo de funcionário ativo |
| Verde, **AUTORIZADO** | `VISITA_HOJE` / `RESERVA_HOJE` | reserva confirmada para hoje com essa placa |
| Âmbar, **ATENÇÃO** | `VISITANTE_SEM_RESERVA_HOJE` | veículo de visitante cadastrado, sem reserva hoje |
| Âmbar, **ATENÇÃO** | `FUNCIONARIO_INATIVO` | veículo de funcionário desativado |
| Vermelho, **NÃO CADASTRADA** | `NAO_CADASTRADO` | placa desconhecida |
| Cinza, **SEM RESPOSTA** | (erro) | sem internet, chave errada, API fora do ar |
| Azul, **CONSULTANDO...** | (aguardando) | a pergunta foi enviada e a resposta ainda não chegou |

A placa antiga e a Mercosul convertida contam como o **mesmo carro** (`ABC1234` = `ABC1C34`).

Endereços (28/11/2026):
- API: `https://apit13-tecin-dne5h7gydzbvgzhn.centralus-01.azurewebsites.net` (Azure App Service `apit13-tecin`)
- Site: `https://front-park.felipesantosten.workers.dev` (Cloudflare Workers); tela do vigilante em `/pages/tela-vigilante.html`

---

## 2. O que precisa

**Equipamento**
- Notebook com **Windows** e **internet** (Wi-Fi do Senac serve). Sem placa de vídeo especial: roda na CPU (~200 ms por quadro).
- **Webcam USB.** Testada: Logitech C920e. A webcam embutida do notebook também funciona, com imagem pior.
- Algo para firmar a webcam (tripé, suporte, ou presa em cima do monitor). Câmera na mão treme e lê pior.
- **Placas impressas** em A4 (seção 3.6).
- Opcional: projetor ou segundo monitor, para mostrar a janela da demo e o site lado a lado.

**Acessos**
- O valor da chave `ALPR_API_KEY` (pedir a quem administra a Azure; ela **não** fica no repositório).
- Login de **vigilante** no site, para mostrar o painel.
- Login de **admin** (ou de funcionário) para cadastrar os veículos e a visita da demonstração.

**Software no notebook**
- Git, Python 3.11 e o `uv` (o `iniciar.py` usa `py -m uv`).
- Este repositório (`alpr_park`) e os **modelos**, que **não vêm no git** (seção 3.3).

---

## 3. Preparação (uma vez, dias antes)

### 3.1 Baixar e instalar
```
git clone https://github.com/FenixParkSchool/alpr_park.git
cd alpr_park
python iniciar.py
```
O `iniciar.py` cria o `.venv` com Python 3.11, instala as versões do `requirements.lock` e sobe o serviço. Quando aparecer o servidor rodando, pode fechar com Ctrl+C: na demo usamos outro comando (seção 4).

Ele também corrige o OpenCV: o pacote `fast-plate-ocr` instala uma versão **sem janela** (`opencv-python-headless`), que sobrescreve a normal e faz o `cv2.imshow` falhar. Se for instalar à mão, rode depois:
```
uv pip install --python .venv --reinstall --no-deps opencv-python==5.0.0.93
```

### 3.2 Arquivo `.env`
Copie `.env.example` para `.env` e deixe assim (troque só a chave):
```
CAMERA_SOURCE=0
CAMERA_ID=portaria-1
BACKEND_URL=https://apit13-tecin-dne5h7gydzbvgzhn.centralus-01.azurewebsites.net
BACKEND_API_KEY=<valor da ALPR_API_KEY, sem aspas nem espaços>
RECOGNITION_MODE=fpo
FPO_MODEL=models/ocr_fpo_br.onnx
OCR_MIN_CONFIDENCE=0.97
```
- `BACKEND_API_KEY` é a senha que a API exige do programa da câmera. O `.env` está no `.gitignore`: **nunca** faça commit dele.
- `FPO_MODEL=models/ocr_fpo_br.onnx` é o OCR **ajustado com placas brasileiras** (94% no teste do RodoSol). Sem ele, use `FPO_MODEL=cct-s-v2-global-model` (baixado da internet na 1ª vez).
- `OCR_MIN_CONFIDENCE=0.97`: só aceita leituras com confiança alta. No teste de 18/11 na webcam, com 0.97 nenhuma leitura errada passou; com 0.95, 2% passaram.

### 3.3 Modelos (fora do git)
Copie do PC do Senac ou de casa para a pasta `models/` do notebook:
```
models/detector.keras                      (acha a placa na imagem)
models/ocr_fpo_br.onnx                     (lê os caracteres; OCR ajustado)
models/ocr_fpo_br_plate_config.yaml        (configuração do OCR acima; precisa estar ao lado)
```
Sem o `detector.keras` a demo não abre. Sem os dois do OCR, use o OCR padrão (seção 3.2).

### 3.4 Testar a câmera (sem a API)
```
.venv\Scripts\python.exe -m experiments.webcam_placas 0 --dshow --largura 1280 --altura 720 --fpo-model models/ocr_fpo_br.onnx
```
Abre uma janela com a imagem da webcam e caixas em volta das placas. O topo mostra a **largura ideal da placa** em pixels: afaste ou aproxime a folha até a placa entrar nessa faixa. `q` sai.
- Câmera errada? Troque o `0` por `1` (notebook com webcam embutida + USB: a USB costuma ser a `1`).
- Não abriu? Tire o `--dshow` ou feche Teams/Meet/Zoom (só um programa usa a webcam por vez).
- 1280x720 lê melhor (placa maior) a ~5 quadros/s analisados; 640x480 é mais rápido, mas exige a placa mais perto.

### 3.5 Testar a chave (sem gravar nada)
No PowerShell:
```
$k = "<valor da chave>"
try { Invoke-RestMethod -Method Post -Uri "https://apit13-tecin-dne5h7gydzbvgzhn.centralus-01.azurewebsites.net/eventos-alpr" -Headers @{ "X-API-Key" = $k } -ContentType "application/json" -Body "{}" } catch { $_.Exception.Response.StatusCode.value__ }
```
- **400**: chave **certa** (a API recusou só o corpo vazio, de propósito; nada é gravado).
- **401**: chave errada.
- **503**: o servidor está sem `ALPR_API_KEY` configurada.

A chave foi conferida assim em 28/11/2026 (400 com a chave certa, 401 com uma letra trocada).

### 3.6 Cadastrar as placas no sistema e imprimir
Pelo site, com login de admin/funcionário, cadastre placas **inventadas** (confira antes se não existem: a placa do veículo é única). Sugestão:

| Para mostrar | Cadastrar no site | Placa impressa | Resposta esperada |
|---|---|---|---|
| Funcionário | funcionário ativo + veículo `SNC1A23` | `SNC1A23` | verde: "Funcionário: Nome · modelo cor" |
| Visita do dia | visitante + veículo `FNX4B56` + **reserva para o dia da apresentação** | `FNX4B56` | verde: "Visita: Nome · vaga N · horário" |
| Visitante sem reserva | visitante + veículo `PRK7C89`, sem reserva | `PRK7C89` | âmbar: "Visitante sem reserva hoje" |
| Antiga = Mercosul | veículo de funcionário `SNC2024` | `SNC2A24` | verde: o sistema entende que é o mesmo carro |
| Desconhecida | nada | `XYZ9H87` | vermelho: "Placa não cadastrada" |

Gerar as folhas (2 placas por A4; o formato Mercosul ou antigo sai do texto):
```
.venv\Scripts\python.exe -m experiments.folha_placas --placas SNC1A23,FNX4B56,PRK7C89,SNC2A24,XYZ9H87
```
Imprima `experiments/folha_placas/folha_placas.pdf` em **tamanho real / escala 100%**, sem "ajustar à página". Papel fosco reflete menos luz que papel brilhante.

A reserva da visita vale **só no dia** cadastrado (fuso de São Paulo). Se a apresentação mudar de data, atualize a reserva.

### 3.7 Ensaio completo
Faça pelo menos um ensaio no mesmo lugar e com a mesma luz da apresentação, seguindo a seção 4. Cada placa mostrada grava uma leitura de verdade no banco (tabela `evento_alpr`): é esperado e não atrapalha o sistema.

---

## 4. No dia

### 4.1 Montagem (10 min)
1. Ligue a webcam no notebook e firme-a apontando para onde a pessoa vai segurar a folha, **de frente**, na altura da placa.
2. Luz: evite janela ou lâmpada **atrás** da folha (contraluz) e reflexo direto no papel.
3. Abra o PowerShell na pasta `alpr_park` e rode:
   ```
   .venv\Scripts\python.exe -m experiments.demo_portaria 0 --dshow --largura 1280 --altura 720 --stream --sem-janela
   ```
   Na 1ª vez, os modelos levam até ~1 min para carregar. O terminal mostra `Vídeo no site: abra tela-vigilante.html?camera=local`. Ctrl+C encerra.
   Sem `--sem-janela`, a janela "ParkSchool - portaria" do OpenCV também abre (reserva, caso o site falhe).
4. Conecte à internet e abra o site: entre como **vigilante** e abra a tela do vigilante **com o parâmetro**: `https://front-park.felipesantosten.workers.dev/pages/tela-vigilante.html?camera=local`. O painel "Câmera ao vivo" aparece em cima, com largura total.
   - Na 1ª vez, o Chrome pode pedir para o site **"acessar apps e serviços neste dispositivo"** (rede local). Clique em **Permitir**. Com o site local (`npx vite`, `http://localhost:5173/...`), esse aviso não aparece.
   - Sem `?camera=local`, o painel não aparece e o site nunca acessa o notebook: é assim que o vigilante de verdade usa.
5. Se tiver projetor: a tela do vigilante sozinha já mostra o vídeo e a resposta.

### 4.2 Mostrando as placas
- Segure a folha **parada**, de frente, a ~40-80 cm da webcam. A placa deve ocupar ~15-30% da largura da imagem (no teste de 18/11, leituras certas com a placa entre ~130 e ~370 px de largura em 1280x720).
- Uma **caixa branca** com o texto aparece em volta da placa quando ela é lida. Depois de ~3 leituras (~1 s), a placa é **enviada** e a faixa de baixo fica **azul** ("consultando..."), depois verde, âmbar ou vermelha com a resposta. O histórico das últimas fica logo acima.
- No painel **"Câmera ao vivo"** do site (com `--stream`), o card muda na hora: azul "consultando", depois a cor da resposta, com a linha **"✓ API recebeu · evento #id gravado às ..."** quando o evento é encontrado no banco. O mesmo evento pisca no painel "Leituras da câmera".
- Sem `--stream` (ou sem `?camera=local`), a leitura aparece no painel "Leituras da câmera" em até 10 s, com um aviso no canto.
- A **mesma placa** só é enviada de novo depois de **10 s** (`--repetir-apos`), para não repetir enquanto a folha continua na frente da câmera. Para mostrar de novo, tire a folha e espere.
- Teclas (só com a janela do OpenCV): `s` salva o quadro em `experiments/webcam/`; `q`, Esc ou o X da janela fecham. Com `--sem-janela`, Ctrl+C no terminal encerra.

### 4.3 Roteiro sugerido (5 min)
1. **Contexto**: a portaria hoje confere tudo na mão; a ideia é a câmera ler a placa e o sistema dizer quem é.
2. **Funcionário** (`SNC1A23`): verde, com nome e carro. Aponte a linha "✓ API recebeu · evento #id gravado": a leitura foi gravada no banco, não é só a tela da câmera.
3. **Visita do dia** (`FNX4B56`): verde, com a vaga e o horário da reserva feita pelo site.
4. **Visitante sem reserva** (`PRK7C89`): âmbar. A câmera não barra ninguém: avisa o vigilante, que decide.
5. **Placa antiga** (`SNC2A24` impressa, `SNC2024` cadastrada): o sistema entende a conversão para Mercosul.
6. **Desconhecida** (`XYZ9H87`): vermelho.
7. **Ao vivo**: cadastre no site o veículo da placa desconhecida e mostre a folha de novo (depois de 10 s): agora fica verde. Prova que a resposta vem do banco, não da câmera.
8. **Futuro**: com uma câmera de rede no estacionamento, o mesmo programa roda sozinho, sem janela (seção 7).

---

## 5. Problemas comuns

| Sintoma | Causa provável | O que fazer |
|---|---|---|
| A janela não abre: `cv2.error ... The function is not implemented` | OpenCV sem janela (o headless sobrescreveu) | `uv pip install --python .venv --reinstall --no-deps opencv-python==5.0.0.93` |
| `Configure BACKEND_API_KEY no .env` | `.env` ausente ou sem a chave | seção 3.2 |
| Erro ao carregar `models/detector.keras` | modelos não copiados | seção 3.3 |
| Imagem preta ou câmera errada | índice errado ou webcam em uso | trocar `0` por `1`; fechar Teams/Meet/Zoom; tirar/pôr `--dshow` |
| Nenhuma caixa aparece | placa longe, torta ou com reflexo | aproximar, ficar de frente, mudar a luz |
| A caixa aparece, mas nada é enviado | leitura com confiança < 0.97 ou fora do formato | segurar parado e mais perto; conferir se a impressão saiu nítida |
| Cinza: "API recusou a chave" | `BACKEND_API_KEY` diferente da `ALPR_API_KEY` | copiar de novo e testar (seção 3.5) |
| Cinza: "API sem ALPR_API_KEY configurada" | variável apagada do App Service | cadastrar de novo no portal da Azure |
| Cinza: "API fora do ar ou sem rede" | internet, proxy, API reiniciando | abrir a URL da API no navegador; tentar de novo (a 1ª chamada depois de parada pode demorar) |
| Cinza: "não devolveu identificação" | API publicada é anterior a 28/11 | publicar a `main` do Back_park |
| Verde/vermelho "errado" | cadastro diferente do esperado | conferir no site a placa, o funcionário (ativo?) e a **data** da reserva |
| A leitura não aparece no site | o painel atualiza a cada 10 s; perfil sem acesso | esperar; entrar como vigilante ou admin |
| Site diz "Leituras da câmera indisponíveis" | API antiga, ou erro de permissão | conferir o deploy do Back_park e o perfil |
| Painel "Câmera ao vivo" diz "câmera desconectada" | a demo não está rodando, sem `--stream`, porta diferente, ou a permissão de rede local foi negada | rodar com `--stream`; abrir `http://127.0.0.1:8765/status.json` no navegador para testar; liberar a permissão no cadeado da barra de endereço |
| `Porta 8765 ocupada` | outra demo aberta | fechar a outra, ou `--porta 8766` + `?camera=local:8766` (só no site local: a CSP do site publicado libera só a 8765) |
| Painel "Câmera ao vivo" não aparece | faltou `?camera=local` na URL | acrescentar o parâmetro |
| "Muitas tentativas" (429) | limite da API: 300 req / 15 min **por IP**; no Senac todos saem pelo mesmo IP | fechar abas do site sem uso; esperar alguns minutos |

---

## 6. Plano B: sem internet ou com a API fora do ar

Tudo pode rodar **no próprio notebook**, com um banco descartável, sem tocar no banco real:
1. Instale o PostgreSQL e o Node 24. No Back_park: `npm install`, `npm run build`.
2. Crie um banco vazio `park_demo` (pgAdmin ou `createdb -U postgres park_demo`) e aplique o schema, no PowerShell, dentro de `C:\...\Back_park` (a CLI do Prisma falha se o caminho começar com `c:` minúsculo):
   ```
   $env:DATABASE_URL = "postgresql://postgres:<senha do postgres>@localhost:5432/park_demo"
   npx prisma db init --db $env:DATABASE_URL
   ```
3. Suba a API local (mesmo PowerShell):
   ```
   $env:JWT_SECRET = "<32+ caracteres quaisquer>"; $env:ALPR_API_KEY = "<32+ caracteres quaisquer>"; $env:PORT = "3099"
   node dist/server.js
   ```
4. Site local, em outro PowerShell, no Front_Park: `$env:VITE_API_BASE_URL = "http://localhost:3099"; npx vite` e abra `http://localhost:5173`.
5. Demo: `... demo_portaria 0 --dshow --largura 1280 --altura 720 --backend-url http://localhost:3099`, com `BACKEND_API_KEY` igual à `ALPR_API_KEY` do passo 3.
6. O banco local começa **vazio**:
   - tipos de usuário: `npm run rbac:init` no Back_park (com o `$env:DATABASE_URL` local);
   - usuários: cadastre duas contas pelo site local (uma será admin, outra vigilante) e, como ainda não há admin para aprovar, ajuste no banco (pgAdmin ou `psql`):
     ```sql
     UPDATE usuario SET "statusCadastro" = 'APROVADO',
       id_tipo_usuario = (SELECT id_tipo_usuario FROM tipo_usuario WHERE tipo_usuario = 'ADMIN')
     WHERE email = '<email do admin>';
     UPDATE usuario SET "statusCadastro" = 'APROVADO',
       id_tipo_usuario = (SELECT id_tipo_usuario FROM tipo_usuario WHERE tipo_usuario = 'VIGILANTE')
     WHERE email = '<email do vigilante>';
     ```
   - depois, com o admin, cadastre os veículos e a visita como na seção 3.6.

Sem webcam, a demo também aceita um **vídeo**: `... demo_portaria video.mp4` (com janela) ou `... demo_portaria video.mp4 --sem-janela` (só terminal). Vale gravar um vídeo das placas no ensaio, como reserva.

Em 28/11/2026 esse caminho foi testado inteiro em casa: API local + banco descartável + site local + demo com um vídeo das placas impressas. As 6 placas foram lidas e classificadas certo, e o painel do site atualizou sozinho.

---

## 7. Demo × projeto final

| | Demonstração (hoje) | Projeto final (câmera de rede) |
|---|---|---|
| Câmera | webcam USB no notebook | câmera IP fixa na entrada do estacionamento |
| Programa | `experiments.demo_portaria` (com janela) | serviço `app.main` (sem janela, roda o tempo todo; `/health/ready` mostra os contadores) |
| Fonte de vídeo | `0` (webcam) | `CAMERA_SOURCE=rtsp://usuario:senha@ip:554/...` |
| Onde roda | notebook da apresentação | PC/mini PC na rede da câmera, ou na Azure se o stream for acessível pela internet (falta Dockerfile e levar os modelos) |
| Placas | papel, fonte não oficial | reais: falta medir distância, ângulo, contraluz, chuva, noite |
| API e site | os mesmos | os mesmos |

O serviço manda os mesmos eventos que a demo: a API e o site não mudam quando a câmera de rede chegar. O que muda é a fonte de vídeo, os limiares (medidos de novo com placas reais) e onde o programa roda.

---

## 8. Depois da apresentação
- Os veículos, visitantes e reservas de demonstração são dados inventados no banco real: apague pelo site se não forem mais usados.
- As leituras ficam na tabela `evento_alpr` (o site mostra só as últimas). A API não tem rota para apagar; se quiser limpar, peça a quem administra o banco.
- Os quadros salvos com `s` ficam em `experiments/webcam/` (fora do git).
