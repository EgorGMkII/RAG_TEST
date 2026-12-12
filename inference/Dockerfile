FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml .
RUN python -c "import tomllib; d=tomllib.load(open('pyproject.toml','rb'))['project']['optional-dependencies']; print(*d['api'],*d['generation'],sep='\n')" > /tmp/requirements.txt && pip install --no-cache-dir -r /tmp/requirements.txt
COPY inference inference
COPY configs/inference.json configs/inference.json
CMD ["uvicorn", "inference.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
