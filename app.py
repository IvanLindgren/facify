
import os
import cv2
import numpy as np
import imageio
import flask
import logging
from flask import Flask, render_template, request, send_file, Response
from facify_lib.morpher import UniversalMorpher
import tempfile
import traceback

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB

# Путь к модели
PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"
morpher = UniversalMorpher(PREDICTOR_PATH)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health')
def health():
    """Проверка состояния системы"""
    model_exists = os.path.exists(PREDICTOR_PATH)
    return {
        "status": "ok",
        "model_loaded": morpher.predictor is not None,
        "model_file_exists": model_exists,
        "model_size": os.path.getsize(PREDICTOR_PATH) if model_exists else 0
    }

@app.route('/morph', methods=['POST'])
def morph():
    temp_filename = None
    try:
        if 'src_image' not in request.files or 'dst_image' not in request.files:
            return "Отсутствуют файлы в запросе", 400
            
        src_file = request.files['src_image']
        dst_file = request.files['dst_image']
        
        if src_file.filename == '' or dst_file.filename == '':
            return "Файлы не выбраны", 400
            
        if not (allowed_file(src_file.filename) and allowed_file(dst_file.filename)):
            return "Неподдерживаемый тип файла (разрешены jpg, png, webp)", 400

        # Чтение файлов
        logger.info(f"Начинаем обработку: {src_file.filename} -> {dst_file.filename}")
        src_bytes = src_file.read()
        dst_bytes = dst_file.read()
        
        nparr_src = np.frombuffer(src_bytes, np.uint8)
        nparr_dst = np.frombuffer(dst_bytes, np.uint8)
        
        src_img = cv2.imdecode(nparr_src, cv2.IMREAD_COLOR)
        dst_img = cv2.imdecode(nparr_dst, cv2.IMREAD_COLOR)
        
        if src_img is None or dst_img is None:
            return "Ошибка декодирования изображения", 400

        # Проверка модели
        if morpher.predictor is None:
            logger.error("Модель dlib не загружена!")
            return "Ошибка сервера: модель лица не найдена. Подождите завершения загрузки в Docker.", 500

        # Запуск морфинга (параметры занижены для экономии памяти на Render)
        logger.info("Запуск UniversalMorpher.create_morph...")
        frames = morpher.create_morph(
            src_img, 
            dst_img, 
            num_frames=30, # Уменьшено с 45
            fps=20, 
            resolution=400, # Уменьшено с 500
            num_seeds=4000  # Уменьшено с 5000
        )
        
        # Добавляем паузу в конце
        final_frames = [frames[0]]*5 + frames + [frames[-1]]*15
        
        # Создаем временный файл
        fd, temp_filename = tempfile.mkstemp(suffix='.gif')
        os.close(fd)

        logger.info(f"Сохранение GIF во временный файл: {temp_filename}")
        imageio.mimsave(temp_filename, final_frames, fps=20)
        
        @flask.after_this_request
        def cleanup(response):
            if temp_filename and os.path.exists(temp_filename):
                try:
                    os.remove(temp_filename)
                    logger.info(f"Временный файл удален: {temp_filename}")
                except Exception as e:
                    logger.error(f"Ошибка удаления файла: {e}")
            return response

        return send_file(temp_filename, mimetype='image/gif')

    except Exception as e:
        error_msg = traceback.format_exc()
        logger.error(f"Критическая ошибка: {error_msg}")
        return f"Ошибка сервера: {str(e)}", 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
