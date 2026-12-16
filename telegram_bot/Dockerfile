FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
RUN useradd --create-home --uid 10001 speechsense
COPY telegram_bot/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --upgrade pip==26.2 setuptools==84.1.0 && pip install --no-cache-dir -r /tmp/requirements.txt && pip check
COPY telegram_bot/ telegram_bot/
USER 10001
CMD ["python","-m","telegram_bot.bot"]
