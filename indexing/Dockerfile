FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml .
COPY indexing indexing
COPY retrieval retrieval
RUN python -c "import tomllib; p=tomllib.load(open('pyproject.toml','rb'))['project']; d=p['optional-dependencies']; print(*p['dependencies'],*d['hybrid'],*d['api'],*d['qdrant'],sep='\n')" > /tmp/requirements.txt && pip install --no-cache-dir -r /tmp/requirements.txt
COPY configs/index.json configs/index.json
COPY request_logging.py .
COPY search_rpc search_rpc
CMD ["uvicorn", "indexing.api:create_app", "--factory", "--no-access-log", "--host", "0.0.0.0", "--port", "8001"]
