import streamlit as st
import os
import sys
import cv2
import numpy as np
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

# Добавляем путь к модулям
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Импортируем наш пайплайн
from pipeline import SegmentationPipeline

# Настройки
st.set_page_config(page_title="🎯 CV Сегментация Игроков", layout="wide")
st.title("🎯 Сегментация игроков на видео (SAM + U-Net)")

st.markdown("""
Инструмент для сегментации объектов на видео с помощью **SAM** или **U-Net**.
""")

# --- Инициализация session_state ---
if "sam_points" not in st.session_state:
    st.session_state.sam_points = []
if "sam_labels" not in st.session_state:
    st.session_state.sam_labels = []
if "prev_model_type" not in st.session_state:
    st.session_state.prev_model_type = None

# --- Получение списка видео ---
def get_video_files():
    video_dir = "data/input_videos"
    if os.path.exists(video_dir):
        return [f for f in os.listdir(video_dir) if f.lower().endswith(('.mp4', '.avi', '.mov', '.mkv'))]
    return []

# --- Выбор модели ---
st.sidebar.title("🔧 Настройки")
model_type = st.sidebar.selectbox("Выберите модель", ["SAM", "U-Net"])

# Очистка точек при смене модели
if st.session_state.prev_model_type and st.session_state.prev_model_type != model_type:
    st.session_state.sam_points = []
    st.session_state.sam_labels = []
    st.sidebar.info(f"Модель изменена: {st.session_state.prev_model_type} → {model_type}")
st.session_state.prev_model_type = model_type

# --- Параметры SAM ---
sam_checkpoint = None
if model_type == "SAM":
    st.sidebar.subheader("SAM")
    sam_checkpoint = st.sidebar.text_input("Путь к SAM .pth", "models/sam_vit_h_4b8939.pth")
    label_type = st.sidebar.radio("Метка для точек", ["Передний план", "Фон"])
    current_label = 1 if label_type == "Передний план" else 0

# --- Параметры U-Net ---
unet_model_path = None
if model_type == "U-Net":
    st.sidebar.subheader("U-Net")
    unet_model_path = st.sidebar.text_input("Путь к модели .h5", "models/unet_model_best.h5")

# --- Выбор видео ---
st.subheader("📁 Выберите видео")
video_files = get_video_files()

if not video_files:
    st.warning("❌ Нет видео в папке `data/input_videos/`. Загрузите видео.")
else:
    selected_video = st.selectbox("Видео:", video_files)
    video_path = os.path.join("data/input_videos", selected_video)
    st.info(f"📹 Выбрано: `{selected_video}`")

    step = st.slider("⏩ Шаг кадров (1 = каждый)", 1, 100, 25)

    # --- Извлечение первого кадра ---
    cap = cv2.VideoCapture(video_path)
    success, frame = cap.read()
    cap.release()

    if not success:
        st.error("❌ Не удалось извлечь кадр из видео.")
    else:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        st.subheader("🖱️ Добавьте точки (для SAM)")

        # Отображение кадра для кликов
        coords = streamlit_image_coordinates(Image.fromarray(frame_rgb), key="point_input")

        # Добавление точки при клике
        if coords and model_type == "SAM":
            x, y = int(coords["x"]), int(coords["y"])
            if [x, y] not in st.session_state.sam_points:
                st.session_state.sam_points.append([x, y])
                st.session_state.sam_labels.append(current_label)
                st.success(f"✅ Точка ({x}, {y}) добавлена как {'передний план' if current_label == 1 else 'фон'}")

        # Отображение текущих точек
        if model_type == "SAM" and st.session_state.sam_points:
            st.markdown("### 📍 Точки:")
            for i, (pt, lbl) in enumerate(zip(st.session_state.sam_points, st.session_state.sam_labels)):
                st.write(f"{i+1}. `({pt[0]}, {pt[1]})` — {'🟢 Передний план' if lbl == 1 else '🔴 Фон'}")

        # Кнопка обработки
        if st.button("🚀 Запустить обработку"):
            with st.spinner("⚙️ Загрузка модели и обработка..."):
                try:
                    # Создаём пайплайн
                    pipeline = SegmentationPipeline(
                        sam_checkpoint=sam_checkpoint if model_type == "SAM" else None,
                        unet_model_path=unet_model_path if model_type == "U-Net" else None
                    )

                    # Подготовка папок
                    output_dir = f"data/output_{model_type.lower()}"
                    os.makedirs(output_dir, exist_ok=True)

                    # Обработка
                    if model_type == "SAM":
                        if not st.session_state.sam_points:
                            st.error("❌ Добавьте хотя бы одну точку для SAM.")
                        else:
                            pipeline.process_video_with_sam_streamlit(
                                video_path=video_path,
                                output_dir=output_dir,
                                points_list=[np.array(st.session_state.sam_points)],
                                labels_list=[np.array(st.session_state.sam_labels)],
                                step=step,
                                draw_input_points=True
                            )
                    else:
                        pipeline.process_video_with_unet_streamlit(
                            video_path=video_path,
                            output_dir=output_dir,
                            step=step
                        )

                    st.success("✅ Обработка завершена!")

                    # Показ результатов
                    result_dir = os.path.join(output_dir, "sam_results" if model_type == "SAM" else "unet_results")
                    mask_dir = os.path.join(output_dir, "unet_masks")

                    if os.path.exists(result_dir):
                        result_files = sorted([f for f in os.listdir(result_dir) if f.lower().endswith(('.jpg', '.png'))])
                        if result_files:
                            st.subheader("📸 Результаты")
                            for fname in result_files[:5]:  # первые 5
                                result_img = Image.open(os.path.join(result_dir, fname))
                                st.image(result_img, caption=f"Результат: {fname}", use_container_width=True)

                            if model_type == "U-Net" and os.path.exists(mask_dir):
                                st.subheader("🖼️ Маски")
                                for fname in result_files[:5]:
                                    mask_path = os.path.join(mask_dir, fname)
                                    if os.path.exists(mask_path):
                                        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                                        st.image(mask, caption=f"Маска: {fname}", use_container_width=True, clamp=True, channels="GRAY")

                except Exception as e:
                    st.error(f"❌ Ошибка при обработке: {e}")
                    st.code(str(e), language='traceback')

# --- Инструкция ---
with st.expander("📘 Инструкция"):
    st.markdown("""
    1. Выберите модель (SAM или U-Net)
    2. Для **SAM**: кликните по кадру, чтобы добавить точки
    3. Укажите путь к весам (если нестандартный)
    4. Нажмите **Запустить обработку**
    5. Результаты сохраняются в `data/output_sam/` или `data/output_unet/`

    💡 Подсказка:  
    - Для U-Net модель должна быть уже обучена и сохранена.
    - Для SAM нужен файл `sam_vit_h_4b8939.pth`.
    """)

# --- Кнопка очистки ---
if st.sidebar.button("🧹 Очистить точки"):
    st.session_state.sam_points = []
    st.session_state.sam_labels = []
    st.sidebar.success("Точки удалены!")
