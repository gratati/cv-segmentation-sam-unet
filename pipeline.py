import os
import cv2
import numpy as np
import tensorflow as tf
from typing import Optional, Tuple, List
from utils.video_processing import VideoProcessor

try:
    from segment_anything import sam_model_registry, SamPredictor
except ImportError:
    SamPredictor = None


class SAMSegmentator:
    def __init__(self, checkpoint_path: Optional[str] = None):
        self.predictor = None
        if checkpoint_path and os.path.exists(checkpoint_path):
            if SamPredictor is None:
                raise ImportError("Требуется segment_anything. Установите: pip install segment-anything")
            sam = sam_model_registry["vit_h"](checkpoint=checkpoint_path)
            self.predictor = SamPredictor(sam)
        elif checkpoint_path:
            raise FileNotFoundError(f"Файл SAM не найден: {checkpoint_path}")

    @staticmethod
    def apply_translucent_mask(image, mask, color=(0, 0, 255), alpha=0.5):
        overlay = image.copy()
        overlay[mask] = color
        return cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0)

    @staticmethod
    def draw_mask_contour(image, mask, color=(255, 255, 255), thickness=2):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return cv2.drawContours(image.copy(), contours, -1, color, thickness)

    @staticmethod
    def draw_points(image, points: List[List[int]], labels: List[int]):
        for (x, y), label in zip(points, labels):
            color = (0, 255, 0) if label == 1 else (0, 0, 255)
            cv2.circle(image, (x, y), 5, color, -1)
        return image

    def segment_with_points(
        self,
        image: np.ndarray,
        points: List[List[int]],
        labels: List[int],
        mask_color: Tuple[int, int, int] = (0, 0, 255),
        alpha: float = 0.5,
        draw_contour: bool = True,
        draw_input_points: bool = False
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        if self.predictor is None:
            return None, image.copy()

        self.predictor.set_image(image)
        try:
            masks, _, _ = self.predictor.predict(
                point_coords=np.array(points),
                point_labels=np.array(labels),
                multimask_output=False
            )
            if len(masks) == 0:
                return None, image.copy()

            mask = masks[0].astype(bool)
            result = image.copy()

            if draw_input_points:
                result = self.draw_points(result, points, labels)

            result = self.apply_translucent_mask(result, mask, color=mask_color, alpha=alpha)
            if draw_contour:
                result = self.draw_mask_contour(result, mask, color=(255, 255, 255), thickness=2)

            return mask, result
        except Exception as e:
            print(f"[SAM] Ошибка при сегментации: {e}")
            return None, image.copy()


class UNetSegmentator:
    def __init__(self):
        self.model = None
        self.input_shape = (256, 256, 3)

    def predict(self, image: np.ndarray) -> np.ndarray:
        if self.model is None:
            print("⚠️ UNetSegmentator: модель не загружена")
            return np.zeros((256, 256), dtype=np.uint8)

        try:
            img_resized = cv2.resize(image, (256, 256)) if image.shape[:2] != (256, 256) else image
            img_batch = np.expand_dims(img_resized, 0).astype(np.float32) / 255.0
            # Нормализация (если использовалась при обучении)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_batch = (img_batch - mean) / std

            pred = self.model.predict(img_batch, verbose=0)
            mask = np.argmax(pred[0], axis=-1).astype(np.uint8)
            return mask
        except Exception as e:
            print(f"⚠️ Ошибка при предсказании U-Net: {e}")
            return np.zeros((256, 256), dtype=np.uint8)

    def load_model(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"Модель не найдена: {path}")
        try:
            self.model = tf.keras.models.load_model(path)
            print(f"✅ U-Net модель загружена: {path}")
        except Exception as e:
            raise RuntimeError(f"Не удалось загрузить модель: {e}")


class SegmentationPipeline:
    def __init__(self, sam_checkpoint: Optional[str] = None, unet_model_path: Optional[str] = None):
        self.video_processor = VideoProcessor()
        self.sam_segmentator = SAMSegmentator(checkpoint_path=sam_checkpoint) if sam_checkpoint else None
        self.unet_segmentator = UNetSegmentator()
        if unet_model_path:
            self.unet_segmentator.load_model(unet_model_path)

    def _apply_mask(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        overlay = np.zeros_like(image)
        overlay[mask_resized == 1] = [0, 255, 0]  # игроки — зелёные
        overlay[mask_resized == 0] = [50, 50, 50]  # фон — серый
        return cv2.addWeighted(image, 1.0, overlay, 0.6, 0)

    def process_video_with_sam_streamlit(
        self,
        video_path: str,
        output_dir: str,
        points_list: List[np.ndarray],
        labels_list: List[np.ndarray],
        step: int,
        draw_input_points: bool = False
    ):
        frames_dir = os.path.join(output_dir, "frames")
        self.video_processor.extract_frames(video_path, frames_dir, step=step)
        frame_files = sorted([f for f in os.listdir(frames_dir) if f.lower().endswith(('.jpg', '.png'))])
        result_dir = os.path.join(output_dir, "sam_results")
        os.makedirs(result_dir, exist_ok=True)

        for i, fname in enumerate(frame_files):
            frame_path = os.path.join(frames_dir, fname)
            frame = cv2.imread(frame_path)
            if frame is None:
                continue
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            for points, labels in zip(points_list, labels_list):
                mask, segmented = self.sam_segmentator.segment_with_points(
                    frame_rgb,
                    points.tolist(),
                    labels.tolist(),
                    draw_input_points=draw_input_points
                )
                if mask is not None:
                    print(f"SAM: маска получена для {fname}")
                frame_rgb = segmented

            result_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(result_dir, fname), result_bgr)

    def process_video_with_unet_streamlit(self, video_path: str, output_dir: str, step: int):
        frames_dir = os.path.join(output_dir, "frames")
        self.video_processor.extract_frames(video_path, frames_dir, step=step)
        frame_files = sorted([f for f in os.listdir(frames_dir) if f.lower().endswith(('.jpg', '.png'))])

        result_dir = os.path.join(output_dir, "unet_results")
        mask_dir = os.path.join(output_dir, "unet_masks")
        os.makedirs(result_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        for i, fname in enumerate(frame_files):
            frame_path = os.path.join(frames_dir, fname)
            frame = cv2.imread(frame_path)
            if frame is None:
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mask = self.unet_segmentator.predict(frame_rgb)

            if mask is None or mask.size == 0:
                continue

            mask_resized = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask_gray = (mask_resized * 127).astype(np.uint8)
            cv2.imwrite(os.path.join(mask_dir, fname), mask_gray)

            result = self._apply_mask(frame_rgb, mask_resized)
            result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(result_dir, fname), result_bgr)
