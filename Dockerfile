FROM python:3.14-bookworm

WORKDIR /app

COPY requirements-docker.txt .

RUN pip install --no-cache-dir -r requirements-docker.txt

COPY artifacts ./artifacts

EXPOSE 8000

CMD ["uvicorn", "artifacts.app:app", "--host", "0.0.0.0", "--port", "8000"]