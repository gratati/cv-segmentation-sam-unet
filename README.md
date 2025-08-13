# 🎯 CV-сегментация игроков на видео с помощью SAM и U-Net

Проект по автоматической сегментации игроков на спортивных видео с использованием передовых моделей компьютерного зрения: **SAM (Segment Anything Model)** и **U-Net**.  
Интерфейс построен на **Streamlit**, запускается в **Google Colab** и доступен через **ngrok** — без установки ПО.

🎯 Подходит для:
- Спортивной аналитики
- Подготовки датасетов
- Исследований в области CV
- Демонстрации возможностей zero-shot сегментации

---

## 🖼️ Пример результата

| Исходный кадр | Сегментация (SAM) |
|---------------|-------------------|
| ![Input](00100.jpg) | ![Output](00900 (1).jpg) |

> Пример интерфейса:
> 
> ![Streamlit UI](Снимок%20экрана%202025-08-13%20в%2011.09.47.png)

---

## 🚀 Особенности

- ✅ **Две модели на выбор**:
  - **SAM (Meta AI)** — интерактивная сегментация по кликам
  - **U-Net** — автономная сегментация (предобученная)
- 🖱️ **Интерактивный ввод точек** (для SAM) через `streamlit-image-coordinates`
- 🌐 **Веб-интерфейс** на Streamlit
- 🔌 **Доступ из браузера** через ngrok (в Colab)
- 📁 Поддержка видео: MP4, AVI, MOV и др.
- 🖼️ Визуализация масок с контурами и полупрозрачным наложением

---

## 🧰 Технологии

- Python 3.9+
- [Streamlit](https://streamlit.io) — веб-интерфейс
- [segment-anything](https://github.com/facebookresearch/segment-anything) — SAM от Meta
- TensorFlow / Keras — U-Net
- OpenCV — обработка видео
- pyngrok — проброс порта
- Google Colab — выполнение

---

## 📦 Установка и запуск

### 1. Клонируйте репозиторий
```bash
git clone https://github.com/ваш-ник/cv-segmentation-sam-unet.git
cd cv-segmentation-sam-unet

### 2. Установите зависимости
pip install -r requirements.txt

## 📥 Загрузка моделей

Чтобы автоматически скачать веса:

```bash
python download_models.py

### 🔐 Важно:
- Убедитесь, что `gdown` установлен:  
  ```bash
  pip install gdown

4. Запустите приложение

bash


1
streamlit run app.py
5. Доступ через ngrok (в Colab)

python


1
2
3
4
from pyngrok import ngrok
ngrok.set_auth_token("ваш_токен")
public_url = ngrok.connect(8501)
print("Ссылка:", public_url)
 🖥️ Использование

Загрузите видео в папку data/input_videos/
Запустите app.py
В интерфейсе:
Выберите модель: SAM или U-Net
Для SAM: кликните по игроку (передний план) или фону
Укажите шаг кадров
Нажмите "Запустить обработку"
 Результаты сохраняются в:
data/output_sam/ — для SAM
data/output_unet/ — для U-Net
 📁 Структура проекта



1
2
3
4
5
6
7
8
9
10
11
12
13
14
CV_segmentation/
├── app.py                  # Streamlit UI
├── pipeline.py             # Логика обработки
├── models/                 # Веса моделей
│   ├── sam_vit_h_4b8939.pth
│   └── unet_model_best.h5
├── data/
│   ├── input_videos/       # Входные видео
│   ├── output_sam/         # Результаты SAM
│   └── output_unet/        # Результаты U-Net
├── utils/
│   └── video_processing.py
├── requirements.txt
└── README.md

 📄 Лицензия

Этот проект распространяется под лицензией MIT.

Модели: 

SAM: лицензия от Meta
U-Net: зависит от источника обучения
 📬 Контакт

Если у вас есть вопросы или предложения — пишите:
📧 gratati49@gmail.com

 🙌 Благодарности

Команда Meta AI за SAM
Разработчики Streamlit
Google Colab за бесплатные GPU