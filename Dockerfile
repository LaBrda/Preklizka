FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY web ./web
COPY tools ./tools
COPY VERSION ./VERSION
RUN python tools/build_web.py --bez-3d

ARG APP_VERSION=dev
ENV APP_VERSION=${APP_VERSION}
ENV PREKLIZKA_MODELS=/data/modely PREKLIZKA_STAVBY=/data/stavby
RUN mkdir -p /data/modely /data/stavby && chown nobody /data/modely /data/stavby
VOLUME /data/modely /data/stavby
EXPOSE 8080
WORKDIR /srv/app
USER nobody
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
