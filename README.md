# Copilot-engine

## Inferência de triagem

A API classifica um ticket em inglês por requisição. Envie em `text` o assunto
seguido de um espaço e do corpo. Se faltar o assunto, envie apenas o corpo.
O limite padrão de 1.000 caracteres segue a seção 12 do [EDA](notebooks/01_eda.ipynb).
Ele vale para o texto combinado. A seção 6 mediu apenas o corpo. O pipeline scikit-learn salvo pelo
MLflow contém o TF-IDF e o classificador. O treino e a API aplicam a mesma limpeza
antes do pipeline.

### Ambiente

Na raiz do projeto, em PowerShell com Python 3.12, crie o ambiente e instale as
dependências da API e dos testes. Para carregar um modelo existente, use as versões
de Python e scikit-learn indicadas na exportação. O exemplo usa a versão do MLflow
do Compose.

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install "pandas<3" scikit-learn mlflow==3.19.0 fastapi "pydantic>=2,<3" python-dotenv pytest httpx uvicorn
if (!(Test-Path .env)) { Copy-Item .env.example .env }
~~~

### Escolha uma fonte do modelo

Configure o arquivo `.env` ou as variáveis de ambiente do processo. Deixe a
outra fonte vazia. A API carrega o modelo uma vez por processo na inicialização.

**Registro MLflow** — inicie o serviço com `docker compose up -d mlflow`.
Confira a versão de `triage-classifier` em http://localhost:5000 e substitua
o número de exemplo por uma versão existente. Um volume novo começa vazio.

~~~dotenv
MLFLOW_TRACKING_URI=http://localhost:5000
MODEL_VERSION=3
MODEL_PATH=
~~~

**Exportação local** — aponte para o diretório de uma versão específica e
confiável, contendo `MLmodel` e os arquivos do modelo. Caminhos relativos
partem da raiz do projeto. O servidor MLflow pode ficar desligado.

~~~dotenv
MODEL_VERSION=
MODEL_PATH=models/triage-classifier/v3
~~~

Para preparar dados para um novo treino, use o ambiente completo do projeto
(`python -m pip install -r requirements.txt`), execute `python -m src.triage.download_data`
e rode as células de `notebooks/01_eda.ipynb` em ordem. O notebook grava
`data/processed/tickets_en.parquet`. O registro do pipeline é feito separadamente
por `python -m src.triage.train`. Essas etapas são dispensáveis para servir um
modelo existente.

O candidato de regressão logística usa `alpha`, aceito pelo scikit-learn 1.10.0.

### Execução

~~~powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
~~~

Em outro terminal, consulte a API ou abra http://127.0.0.1:8000/docs.

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body '{"text":"My network connection keeps dropping"}'
~~~

- `GET /health` retorna `{"status":"ok"}` quando o modelo está carregado.
- `POST /predict` retorna, por exemplo, `{"category":"tecnico","is_technical":true}`.
  O indicador compara a categoria prevista com `TECHNICAL_CATEGORY`.
- O limite `MAX_TEXT_LENGTH` é um inteiro positivo, por padrão 1000 caracteres
  antes da limpeza. Texto ausente, de tipo inválido, acima do limite ou vazio
  após normalizar espaços e remover `<br>` resulta em HTTP 422.
- Se o carregamento falhar, ambos os endpoints retornam HTTP 503 para chamadas
  válidas. Consulte os logs, corrija a fonte e reinicie a API. Uma falha durante
  a classificação retorna HTTP 500.

### Testes

Com o ambiente ativo, execute `python -m pytest -q`. A suíte usa um pipeline
temporário para testar a exportação local e simula o acesso ao registro.
Dispensa Docker e os dados de treino.
