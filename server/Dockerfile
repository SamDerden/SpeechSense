FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/* && useradd --create-home --uid 10001 speechsense
COPY server/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip==26.2 setuptools==84.1.0 && pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r /tmp/requirements.txt && pip check
COPY server/ server/
COPY src/ src/
RUN mkdir -p /tmp/speechsense-whisper-source /opt/speechsense/whisper-int8 && python -m server.install_asr --stage /tmp/speechsense-whisper-source && python -m server.asr_cpu --source /tmp/speechsense-whisper-source --source-sha "$(sha256sum /tmp/speechsense-whisper-source/manifest.json | cut -d " " -f1)" --stage /opt/speechsense/whisper-int8 && rm -rf /tmp/speechsense-whisper-source
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["python","-m","uvicorn","server.app:app","--host","0.0.0.0","--port","8000","--no-access-log"]
