# Используем официальный образ Python
FROM python:3.9-slim

# Установка локали для корректного отображения логов
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

# Устанавливаем рабочую директорию
WORKDIR /app

# Копируем requirements.txt
COPY requirements.txt .

# Устанавливаем системные зависимости (для OpenCV)
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        ffmpeg \
        libsm6 \
        libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Устанавливаем Python-зависимости
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Копируем весь проект
COPY . .

# Создаём папки, если их нет
RUN mkdir -p models && mkdir -p data/input_videos

# Предупреждение о первоначальной загрузке моделей
RUN chmod +x download_models.py

# Указываем, что порт 8501 будет использоваться
EXPOSE 8501

# Запуск приложения
CMD ["sh", "-c", "python download_models.py && streamlit run app.py --server.port=8501 --server.address=0.0.0.0 --server.enableCORS=false --server.enableXsrfProtection=false"]