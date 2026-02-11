
import cv2
import dlib
import numpy as np
import imageio
import os
from scipy.spatial import cKDTree
from scipy.interpolate import Rbf
import time

class UniversalMorpher:
    def __init__(self, predictor_path=None):
        """
        Инициализация морфера.
        :param predictor_path: Путь к файлу dlib shape_predictor_68_face_landmarks.dat
        """
        self.detector = dlib.get_frontal_face_detector()
        
        # Если путь не передан, попробуем найти в текущей директории или использовать дефолт
        if predictor_path is None:
            possible_paths = [
                "shape_predictor_68_face_landmarks.dat",
                os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat")
            ]
            for p in possible_paths:
                if os.path.exists(p):
                    predictor_path = p
                    break
        
        if predictor_path and os.path.exists(predictor_path):
            self.predictor = dlib.shape_predictor(predictor_path)
            print(f"Predictor loaded from: {predictor_path}")
        else:
            self.predictor = None
            print(f"ВНИМАНИЕ: Файл предсказателя {predictor_path} не найден! Функции с landmarks не будут работать.")

    def get_landmarks(self, img):
        """Поиск точек лица (68 keypoints)"""
        if self.predictor is None:
            return None
            
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
            
        rects = self.detector(gray, 0)
        if not rects: 
            return None
        
        # Берем самое большое лицо
        rect = max(rects, key=lambda r: r.area())
        shape = self.predictor(gray, rect)
        return np.array([(shape.part(i).x, shape.part(i).y) for i in range(68)], dtype=np.float32)

    def get_adaptive_seeds(self, img_gray, num_points=5000):
        """
        Создает точки для мозаики.
        Оптимизация: уменьшено кол-во точек по умолчанию до 5000 для скорости.
        """
        h, w = img_gray.shape
        
        # Находим края
        edges = cv2.Canny(img_gray, 50, 150) # Подняли пороги для уменьшения шума
        edges = cv2.dilate(edges, None, iterations=1)
        
        # Карта плотности
        density_map = np.ones_like(edges, dtype=np.float32)
        # Увеличиваем плотность на краях
        density_map[edges > 0] = 15.0 
        
        # Нормализация
        prob = density_map.ravel() / density_map.sum()
        
        # Генерация индексов
        indices = np.random.choice(h * w, size=num_points, p=prob, replace=False)
        y_idxs, x_idxs = np.unravel_index(indices, (h, w))
        
        return np.vstack((x_idxs, y_idxs)).T.astype(np.float32)

    def process_frame(self, seeds, colors, h, w, pixel_coords):
        """
        Обработка одного кадра (для параллельного исполнения или просто выноса логики).
        """
        # workers=-1 использует все доступные ядра
        tree = cKDTree(seeds)
        # k=1 - ближайший сосед
        _, idxs = tree.query(pixel_coords, k=1, workers=-1)
        return colors[idxs].reshape((h, w, 3)).astype(np.uint8)

    def create_morph(self, 
                    src_image, 
                    dst_image, 
                    num_frames=30, 
                    fps=20, 
                    resolution=500,
                    num_seeds=8000):
        """
        Основная функция создания морфинга.
        Принимает numpy array (изображения), возвращает список кадров (List[np.array]).
        """
        
        # Препроцессинг
        h, w = resolution, resolution
        img_src = cv2.resize(src_image, (w, h))
        img_dst = cv2.resize(dst_image, (w, h))
        
        img_src_rgb = cv2.cvtColor(img_src, cv2.COLOR_BGR2RGB)
        if len(img_dst.shape) == 3:
            img_dst_gray = cv2.cvtColor(img_dst, cv2.COLOR_BGR2GRAY)
        else:
            img_dst_gray = img_dst

        # 1. Поиск ориентиров
        pts_dst = self.get_landmarks(img_dst)
        if pts_dst is None:
            raise ValueError("Face not found in destination image!")

        pts_src_face = self.get_landmarks(img_src)
        
        if pts_src_face is None:
            # Fallback: маппинг центра, если на исходнике нет лица
            center = np.array([w/2, h/2])
            pts_src_base = (pts_dst - np.mean(pts_dst, axis=0)) * 0.8 + center
        else:
            pts_src_base = pts_src_face

        # Края (Box constraints)
        corners = np.array([
            [0,0], [w-1,0], [w-1,h-1], [0,h-1], 
            [w//2,0], [w//2,h-1], [0,h//2], [w-1,h//2]
        ], dtype=np.float32)
        
        ctrl_src = np.vstack([pts_src_base, corners])
        ctrl_dst = np.vstack([pts_dst, corners])

        # 2. Генерация семян (Seeds)
        seeds_end = self.get_adaptive_seeds(img_dst_gray, num_points=num_seeds)

        # 3. RBF Маппинг (Деформация)
        # Используем 'linear' или 'thin_plate' (thin_plate красивее, но медленнее)
        rbf_map_x = Rbf(ctrl_dst[:, 0], ctrl_dst[:, 1], ctrl_src[:, 0], function='linear')
        rbf_map_y = Rbf(ctrl_dst[:, 0], ctrl_dst[:, 1], ctrl_src[:, 1], function='linear')
        
        seeds_start_x = rbf_map_x(seeds_end[:, 0], seeds_end[:, 1])
        seeds_start_y = rbf_map_y(seeds_end[:, 0], seeds_end[:, 1])
        seeds_start = np.vstack((seeds_start_x, seeds_start_y)).T

        # 4. Расчет цветов (векторизовано)
        # Clamping координат
        sx = np.clip(seeds_start[:, 0], 0, w-1).astype(int)
        sy = np.clip(seeds_start[:, 1], 0, h-1).astype(int)
        dx = np.clip(seeds_end[:, 0], 0, w-1).astype(int)
        dy = np.clip(seeds_end[:, 1], 0, h-1).astype(int)
        
        src_colors = img_src_rgb[sy, sx].astype(float) # (N, 3)
        brightness = img_dst_gray[dy, dx].astype(float) / 255.0 # (N,)
        brightness = brightness[:, np.newaxis] # (N, 1)

        # Формула цвета: Color * (0.3 + 0.7 * Brightness)
        final_colors = src_colors * (0.3 + 0.7 * brightness)
        final_colors = np.clip(final_colors, 0, 255).astype(np.uint8)

        # 5. Подготовка к рендеру
        y_grid, x_grid = np.mgrid[0:h, 0:w]
        pixel_coords = np.c_[x_grid.ravel(), y_grid.ravel()]
        
        frames = []
        for i in range(num_frames):
            alpha = i / (num_frames - 1)
            # Easing function (плавный старт и стоп)
            t = alpha * alpha * (3 - 2 * alpha)
            
            # Линейная интерполяция позиций
            curr_seeds = seeds_start * (1 - t) + seeds_end * t
            
            # Рендер кадра
            frame = self.process_frame(curr_seeds, final_colors, h, w, pixel_coords)
            frames.append(frame)

        return frames

