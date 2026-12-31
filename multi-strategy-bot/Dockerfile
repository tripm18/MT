# Bản đầy đủ (không phải -slim) vì đã có sẵn libgomp mà LightGBM cần
FROM python:3.13

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "run_bot.py"]
