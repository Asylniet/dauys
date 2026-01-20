import os
import json
import sys
import time
import uuid
import logging
import tempfile
from logging.handlers import RotatingFileHandler
from pathlib import Path
from dataclasses import dataclass
from typing import List, Dict, Tuple, Any, Optional
from urllib import response

import config
import io

from utils import get_word_timestamps, validate_audio_file
import numpy as np
import torch
import librosa
import soundfile as sf
from celery import Celery
from celery.result import AsyncResult
from flask import Flask, render_template, request, jsonify, abort, send_file, make_response, send_from_directory
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    TrainingArguments,
    Trainer,
    pipeline,
    TrainerCallback
)
from inaSpeechSegmenter import Segmenter
from task import run_fine_tuning_task
import urllib.parse
import werkzeug.urls
werkzeug.urls.url_quote = urllib.parse.quote

log_dir = "logs"

if sys.platform.startswith('win'):
    import codecs
    import locale

    # Настройка стандартного вывода для поддержки UTF-8
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')
    try:
        locale.setlocale(locale.LC_ALL, 'Russian_Russia.UTF-8')
    except locale.Error:
        try:
            locale.setlocale(locale.LC_ALL, 'ru_RU.UTF-8')
        except locale.Error:
            pass

    # Создание директории для логов
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # Устанавливаем переменную окружения для Python
    os.environ['PYTHONIOENCODING'] = 'utf-8'

class UTF8StreamHandler(logging.StreamHandler):
    def emit(self, record):
        try:
            msg = self.format(record)
            # Безопасный вывод в консоль с заменой проблемных символов
            if sys.platform.startswith('win'):
                # Для Windows заменяем кириллицу на латиницу в консольных сообщениях
                console_msg = msg.encode('ascii', 'replace').decode('ascii')
                self.stream.write(console_msg + self.terminator)
            else:
                self.stream.write(msg + self.terminator)
            self.flush()
        except Exception:
            self.handleError(record)

def setup_app_logging():
    """Setup application logging with UTF-8 support"""
    # Настройка основного логгера
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    
    # Удаление стандартных обработчиков
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Добавление файлового обработчика с UTF-8
    file_handler = RotatingFileHandler(
        os.path.join(log_dir, 'app.log'),
        maxBytes=10*1024*1024,
        backupCount=5,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # Добавление консольного обработчика
    console_handler = UTF8StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    return logger

# Инициализация логирования
logger = setup_app_logging()

# Настройка приложения
try:
    from task import run_fine_tuning_task
    from celery import Celery

    # Настройка Celery
    celery_app = Celery('app', broker='redis://localhost:6379/0', backend='redis://localhost:6379/0')
    celery_app.conf.task_serializer = 'json'
    celery_app.conf.accept_content = ['json']
    celery_app.conf.result_serializer = 'json'
    celery_app.conf.timezone = 'UTC'
    celery_app.conf.enable_utc = True
    celery_app.conf.result_expires = 3600

    # Проверка подключения к Redis
    try:
        celery_app.backend.client.ping()
        logger.info("Redis connection established successfully")
    except Exception as e:
        logger.error(f"Redis connection error: {str(e)}")
        celery_app = None

except ImportError as e:
    logger.error(f"Task or celery import error: {str(e)}")
    celery_app = None

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

# Конфигурация
@dataclass
class AppConfig:
    MODELS_DIR: str = "models"
    DEFAULT_MODEL: str = "fine_tuned_whisper_large_v3.2_kazakh"
    SAVE_DIR: str = "saved_data"
    UPLOAD_FOLDER: str = "uploaded_audio"
    CHUNK_LENGTH_S: int = 30
    STRIDE_LENGTH_S: int = 5
    MIN_SEGMENT_DURATION: float = 0.5
    SILENCE_THRESHOLD_DB: int = 10

    # Параметры дообучения
    MAX_TRAIN_SAMPLES = 1000
    TRAIN_BATCH_SIZE = 4
    EVAL_BATCH_SIZE = 8
    NUM_TRAIN_EPOCHS = 3
    LEARNING_RATE = 1e-5
    WARMUP_STEPS = 100
    EVAL_STEPS = 50
    SAVE_STEPS = 100


config = AppConfig()
app.config.from_object(config)

os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = config.UPLOAD_FOLDER
# Создаем необходимые директории
for directory in [config.MODELS_DIR, config.SAVE_DIR, config.UPLOAD_FOLDER]:
    Path(directory).mkdir(parents=True, exist_ok=True)


# Состояние приложения
class AppState:
    def __init__(self):
        self.model = None
        self.processor = None
        self.device = None
        self.pipe = None
        self.diarizer = None
        self.progress = 0
        self.initialize()

    def initialize(self):
        """Инициализирует модели и компоненты"""
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        # Проверяем существование директории модели перед загрузкой
        model_path = os.path.join(config.MODELS_DIR, config.DEFAULT_MODEL)
        # if os.path.exists(model_path):
        #     self.load_model(model_path)
        # else:
        #     logger.warning(f"Default model not found at path {model_path}. Use model loading page.")
        #     self.model = None
        #     self.processor = None
        #     self.pipe = None

        try:
            self.diarizer = Segmenter()
            logger.info("Diarization segmenter initialized successfully")
        except Exception as e:
            logger.error(f"Diarization segmenter initialization error: {str(e)}")
            self.diarizer = None

        logger.info(f"Application initialized, using device: {self.device}")

    def load_model(self, model_path: str):
        """Загружает модель и процессор из указанного пути"""
        try:
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            self.model = WhisperForConditionalGeneration.from_pretrained(model_path).to(self.device)
            self.processor = WhisperProcessor.from_pretrained(model_path)

            # Настройка pipeline для транскрипции с временными метками
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=self.model,
                tokenizer=self.processor.tokenizer,
                feature_extractor=self.processor.feature_extractor,
                device=self.device,
                torch_dtype=torch_dtype,
                chunk_length_s=config.CHUNK_LENGTH_S,
                stride_length_s=config.STRIDE_LENGTH_S,
            )
            logger.info(f"Model loaded successfully from {model_path}")
            return True
        except Exception as e:
            logger.error(f"Model loading error from {model_path}: {str(e)}")
            return False

    def cleanup_gpu(self):
        """Очищает память GPU"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        import gc
        gc.collect()
        logger.info("GPU memory cleared")


app_state = AppState()


# Вспомогательные функции
def diarize(audio: np.ndarray, sr: int) -> List[Dict[str, Any]]:
    """
    Выполняет диаризацию аудио (определение говорящих).

    Args:
        audio: Аудио сигнал (numpy массив)
        sr: Частота дискретизации

    Returns:
        Список сегментов с метками говорящих
    """
    try:
        # Создаем временный файл с уникальным именем
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
            temp_audio_path = temp_file.name

        # Сохраняем аудио во временный файл
        sf.write(temp_audio_path, audio, sr)

        # Выполняем диаризацию
        segments = app_state.diarizer(temp_audio_path)

        # Преобразуем результат в список словарей
        result = [
            {"speaker": label, "start": start, "end": end}
            for label, start, end in segments
        ]

        logger.info(f"Diarization completed, found {len(result)} segments")
        return result
    except Exception as e:
        logger.error(f"Diarization error: {str(e)}")
        raise
    finally:
        # Удаляем временный файл в любом случае
        if os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)


def detect_active_segments(audio: np.ndarray, sr: int, threshold: float = 0.02) -> List[Tuple[float, float]]:
    """
    Выделяет активные сегменты аудио на основе энергии.

    Args:
        audio: Аудио сигнал
        sr: Частота дискретизации
        threshold: Пороговое значение энергии

    Returns:
        Список кортежей (начало, конец) активных сегментов в секундах
    """
    try:
        # Вычисляем энергию сигнала
        smoothed_energy = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]

        # Пороговое значение для детекции речи
        threshold_energy = np.percentile(smoothed_energy, 90) * threshold

        # Разделение по громкости
        intervals = librosa.effects.split(audio, top_db=20)

        # Преобразуем интервалы в секунды
        segments = [(start / sr, end / sr) for start, end in intervals]
        logger.info(f"Detected {len(segments)} active segments")
        return segments
    except Exception as e:
        logger.error(f"Active segments detection error: {str(e)}")
        raise


def match_words_to_segments(transcription_words,diarization_segments):

    matched_segments = []

    for i, segment_tuple in enumerate(diarization_segments):
        if isinstance(segment_tuple,tuple) and len(segment_tuple) >= 2:
            segment_start, segment_end = segment_tuple[0], segment_tuple[1]
        else:
            logger.warning(f"Invalid segment tuple: {segment_tuple}")
            continue
        segment_words = []

        for word_info in transcription_words:
            if not isinstance(word_info,dict):
                continue
            word_start = word_info.get("start", 0)
            word_end = word_info.get("end", 0)

            if (word_start >= segment_start and word_end <= segment_end) or \
                (word_start < segment_end and word_end > segment_start):
                segment_words.append(word_info)

        if segment_words:
            matched_segments.append({
                'start': segment_start,
                'end': segment_end,
                'speaker': f'Speaker {i+1}',
                'words': segment_words,
                'text': ' '.join([word.get('text', '') for word in segment_words])
            })

    return matched_segments



def split_audio_on_silence(
        audio: np.ndarray,
        sr: int,
        top_db: int = config.SILENCE_THRESHOLD_DB,
        min_duration: float = config.MIN_SEGMENT_DURATION
) -> List[Tuple[float, float]]:
    """
    Разбивает аудио на сегменты по паузам.

    Args:
        audio: Аудио сигнал (массив numpy)
        sr: Частота дискретизации
        top_db: Порог для определения тишины
        min_duration: Минимальная длина сегмента в секундах

    Returns:
        Список [(start, end)] с началом и концом каждого сегмента
    """
    try:
        intervals = librosa.effects.split(audio, top_db=top_db)
        segments = []
        for start, end in intervals:
            duration = (end - start) / sr
            if duration >= min_duration:
                segments.append((start / sr, end / sr))

        logger.info(f"Audio split into {len(segments)} segments by silence")
        return segments
    except Exception as e:
        logger.error(f"Audio splitting error: {str(e)}")
        raise


# Callback для отслеживания прогресса обучения
class ProgressCallback(TrainerCallback):
    def on_step_end(self, args, state, control, **kwargs):
        app_state.progress = min(100, int(state.epoch * 100 / args.num_train_epochs))
        logger.info(f"Training progress: {app_state.progress}%")


# Collator данных для Whisper
class WhisperDataCollator:
    def __call__(self, features):
        input_features = [feature["input_features"] for feature in features]
        labels = [feature["labels"] for feature in features]

        return {
            "input_features": torch.tensor(input_features),
            "labels": torch.tensor(labels),
        }


# Маршруты Flask
@app.route("/")
def index():
    """Основная страница обработки аудио"""
    return render_template("index.html")


@app.route('/uploaded_audio/<path:filename>')
def uploaded_file(filename):
    """Раздача загруженных аудиофайлов"""
    try:
        file_path = os.path.join(config.UPLOAD_FOLDER, filename)
        if os.path.exists(file_path):
            response = send_file(file_path)

            response.headers.add('Access-Control-Allow-Origin' ,'*')
            response.headers.add('Access-Control-Allow-Methods', 'GET')
            response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
            response.headers.add('Cache-Control' , 'no-cache')
            response.headers.add('Accept-Ranges' , 'bytes')

            return response
        else:
            logger.error(f"File not found: {file_path}")
            return "File not found", 404
    except Exception as e:
        logger.error(f"Error serving audio file {filename}: {str(e)}")
        return f"Error serving file: {str(e)}", 500


@app.route("/train")
def train_page():
    """Страница для дообучения модели"""
    return render_template("train.html")


@app.route("/load_model", methods=["POST"])
def load_model():
    """Загружает выбранную модель для транскрибирования"""
    try:
        data = request.json
        selected_model = data.get("model_name")
        model_path = os.path.join(config.MODELS_DIR, selected_model)

        if not os.path.exists(model_path):
            return jsonify({"error": "Model not found"}), 404

        # Очищаем память перед загрузкой новой модели
        app_state.cleanup_gpu()

        if app_state.load_model(model_path):
            return jsonify({"message": f"Model {selected_model} loaded successfully"})
        else:
            return jsonify({"error": "Failed to load model"}), 500
    except Exception as e:
        logger.error(f"Model loading error: {str(e)}")
        return jsonify({"error": f"Model loading error: {str(e)}"}), 500


@app.route("/select_model_for_fine_tuning", methods=["POST"])
def select_model_for_fine_tuning():
    """Загружает выбранную модель для последующего дообучения"""
    try:
        data = request.json
        selected_model = data.get("model_name")
        model_path = os.path.join(config.MODELS_DIR, selected_model)

        if not os.path.exists(model_path):
            return jsonify({"error": "Model not found"}), 404

        # Очищаем память перед загрузкой новой модели
        app_state.cleanup_gpu()

        if app_state.load_model(model_path):
            return jsonify({"message": f"Model {selected_model} ready for fine-tuning"})
        else:
            return jsonify({"error": "Failed to load model"}), 500
    except Exception as e:
        logger.error(f"Model selection error for fine-tuning: {str(e)}")
        return jsonify({"error": f"Model selection error: {str(e)}"}), 500


@app.route("/fine_tune", methods=["POST"])
def fine_tune():
    """Запускает процесс дообучения модели"""
    try:
        # Проверка подключения к Redis
        if celery_app is None:
            logger.error("Fine-tuning start error: Redis unavailable")
            return jsonify({"error": "Redis service unavailable. Make sure Redis is running and accessible."}), 500

        data = request.json or {}
        base_model_path = data.get("model_name", os.path.join(config.MODELS_DIR, config.DEFAULT_MODEL))

        # Проверка существования модели
        if not os.path.exists(base_model_path):
            logger.error(f"Model not found at path: {base_model_path}")
            return jsonify({"error": f"Model not found at path: {base_model_path}"}), 404

        task = run_fine_tuning_task.delay(base_model_path=base_model_path, save_dir=config.SAVE_DIR)
        logger.info(f"Fine-tuning task started with ID: {task.id}")

        return jsonify({"message": "Fine-tuning process started", "task_id": task.id}), 202
    except Exception as e:
        logger.error(f"Fine-tuning start error: {str(e)}")
        return jsonify({"error": f"Failed to start fine-tuning: {str(e)}"}), 500


@app.route("/list_models", methods=["GET"])
def list_models():
    """Возвращает список всех доступных моделей"""
    try:
        # Проверяем существование директории
        if not os.path.exists(config.MODELS_DIR):
            logger.warning(f"Models directory does not exist: {config.MODELS_DIR}")
            # Создаем директорию, если она не существует
            os.makedirs(config.MODELS_DIR, exist_ok=True)
            return jsonify({"models": []})

        # Получаем список моделей
        models = [
            f for f in os.listdir(config.MODELS_DIR)
            if os.path.isdir(os.path.join(config.MODELS_DIR, f))
        ]

        logger.info(f"Retrieved models list: {models}")
        return jsonify({"models": models})
    except Exception as e:
        logger.error(f"Error retrieving models list: {str(e)}")
        return jsonify({"error": f"Failed to retrieve models list: {str(e)}"}), 500

@app.route("/alignment")
def alignment_page():
    """Перенаправление на страницу выравнивания сегментов"""
    return render_template('alignment.html')


@app.route("/align_segments", methods=["POST"])
def align_segments():
    """Выполняет выравнивание сегментов с транскрипцией"""
    try:
        data = request.json
        file_path = data.get("file_path")

        if not file_path or not os.path.exists(file_path):
            return jsonify({"error": "File not found"}), 404

        # Загружаем данные из файла
        from alignment import load_json_data, match_segments_to_transcription, save_json_data

        json_data = load_json_data(file_path)
        if not json_data:
            return jsonify({"error": "Failed to load data from file"}), 500

        # Получаем транскрипцию и сегменты
        transcription = json_data.get("transcription", "")
        segments = json_data.get("segments", [])

        if not transcription or not segments:
            return jsonify({"error": "File missing transcription or segments"}), 400

        # Выполняем выравнивание сегментов с транскрипцией
        updated_segments = match_segments_to_transcription(segments, transcription)

        # Обновляем данные и сохраняем в файл
        json_data["segments"] = updated_segments

        # Сохраняем обновленные данные
        if save_json_data(file_path, json_data):
            return jsonify({
                "message": "Alignment completed successfully",
                "segments": updated_segments,
                "transcription": transcription
            })
        else:
            return jsonify({"error": "Failed to save updated data"}), 500

    except Exception as e:
        logger.error(f"Segment alignment error: {str(e)}")
        return jsonify({"error": f"Alignment error: {str(e)}"}), 500


@app.route("/list_json_files", methods=["GET"])
def list_json_files():
    """Возвращает список JSON-файлов в директории saved_data"""
    try:
        files = []
        for file in os.listdir(config.SAVE_DIR):
            if file.endswith(".json"):
                file_path = os.path.join(config.SAVE_DIR, file)
                files.append({
                    "name": file,
                    "path": file_path
                })

        # Сортируем файлы по имени
        files.sort(key=lambda x: x["name"])

        return jsonify({"files": files})
    except Exception as e:
        logger.error(f"Error retrieving JSON files list: {str(e)}")
        return jsonify({"error": f"Failed to retrieve files list: {str(e)}"}), 500


@app.route("/get_json_content", methods=["GET"])
def get_json_content():
    """Возвращает содержимое JSON-файла"""
    try:
        file_path = request.args.get("file_path")

        if not file_path or not os.path.exists(file_path):
            return jsonify({"error": "File not found"}), 404

        # Загружаем данные из файла
        from alignment import load_json_data
        json_data = load_json_data(file_path)

        if not json_data:
            return jsonify({"error": "Failed to load data from file"}), 500

        return jsonify(json_data)
    except Exception as e:
        logger.error(f"Error retrieving JSON file content: {str(e)}")
        return jsonify({"error": f"Failed to load file content: {str(e)}"}), 500


@app.route("/fine_tune_progress", methods=["GET"])
def fine_tune_progress():
    """Отслеживает прогресс дообучения модели"""
    try:
        # Проверка подключения к Redis
        if celery_app is None:
            logger.error("Progress retrieval error: Redis unavailable")
            return jsonify({'error': 'Redis service unavailable. Make sure Redis is running and accessible.'}), 500

        task_id = request.args.get('task_id')
        if not task_id:
            logger.warning("Progress request without task ID")
            return jsonify({'error': 'Task ID not specified'}), 400

        task_result = AsyncResult(task_id, app=celery_app)

        if task_result.state == 'PENDING':
            return jsonify({'state': 'PENDING', 'progress': 0})
        elif task_result.state == 'PROGRESS':
            return jsonify({
                'state': 'PROGRESS',
                'progress': task_result.info.get('progress', 0)
            })
        elif task_result.state == 'SUCCESS':
            return jsonify({
                'state': 'SUCCESS',
                'progress': 100,
                'result': task_result.result
            })
        elif task_result.state == 'FAILURE':
            # Безопасно получаем исключение без его распространения
            try:
                error = str(task_result.get(propagate=False))
            except Exception as ex:
                error = f"Unknown error: {str(ex)}"
            return jsonify({'state': 'FAILURE', 'error': error})
        else:
            return jsonify({'state': task_result.state, 'status': 'Unknown state'})
    except Exception as e:
        logger.error(f"Fine-tuning progress retrieval error: {str(e)}")
        return jsonify({
            'state': 'ERROR',
            'error': f'Failed to get task status: {str(e)}'
        }), 500


@app.route("/process_audio", methods=["POST"])
def process_audio():
    """Обрабатывает аудио файл и выполняет транскрибацию"""
    try:
        # Проверка инициализации модели
        if app_state.model is None or app_state.processor is None or app_state.pipe is None:
            logger.error("Transcription attempt with uninitialized model")
            return jsonify({"error": "Model not initialized. Please load model on the page before processing audio."}), 500

        if "audio" not in request.files:
            return jsonify({"error": "File not found in request"}), 400

        file = request.files["audio"]
        filename = str(uuid.uuid4()) + os.path.splitext(file.filename)[1]
        file_path = os.path.join(config.UPLOAD_FOLDER, filename)
        file.save(file_path)

        logger.info(f"Audio file saved as {file_path}")

        # Загрузка аудио
        y, sr = librosa.load(file_path, sr=16000)
        logger.info(f"File loaded, signal length: {len(y)}, sample rate: {sr}")

        # Выполняем диаризацию, если диаризатор инициализирован
        if app_state.diarizer is not None:
            speaker_segments = diarize(y, sr)
        else:
            logger.warning("Diarizer not initialized, skipping diarization step")
            speaker_segments = []

        # Получение активных сегментов
        active_segments = detect_active_segments(y, sr)
        logger.info(f"Detected {len(active_segments)} active segments")

        # Очистка памяти перед транскрибацией
        app_state.cleanup_gpu()

        # Транскрипция с временными метками
        
        outputs = app_state.pipe(
            file_path,
            return_timestamps=True,
            chunk_length_s=30
            # return_timestamps_format="word",
            # task="transcribe"
            # Убедитесь, что модель возвращает временные метки
        )
        transcription = outputs.get("text", "")
        chunks = outputs.get("chunks", [])
        
        word_timestamps = []
        for chunk in chunks:
            if isinstance(chunk, dict) and "timestamp" in chunk:
                timestap = chunk.get("timestamp")
                if timestap and isinstance(timestap, (list, tuple)) and len(timestap) >= 2:
                    word_timestamps.append({
                        "text": chunk.get("text", "").strip(),
                        "start": timestap[0] if timestap[0] is not None else 0,
                        "end": timestap[1] if timestap[1] is not None else 0
                    })
                elif timestap and isinstance(timestap, (list, tuple)) and len(timestap) == 1:
                    word_timestamps.append({
                        "text": chunk.get("text", "").strip(),
                        "start": timestap[0] if timestap[0] is not None else 0,
                        "end": timestap[0] if timestap[0] is not None else 0
                    })
                else:
                    word_timestamps.append({
                        "text": chunk.get("text", "").strip(),
                        "start": 0,
                        "end": 0
                    })
        if not word_timestamps and transcription:
            words = transcription.split()
            duration = len(y) / sr
            word_durations = duration / len(words) if words else 0

            for i, word in enumerate(words):
                word_timestamps.append({
                    "text": word,
                    "start": i * word_durations,
                    "end": (i + 1) * word_durations
                })
            if not transcription or len(transcription.strip()) == 0:
                logger.error("Recognition returned no words - check model and audio")
                return jsonify({"error": "Model could not recognize speech in audio file"}), 400

        logger.info(f"Transcription completed successfully, text length: {len(transcription)}")

        # Привязка слов к сегментам
        matched_segments = match_words_to_segments(word_timestamps, active_segments)

        # Сохраняем результат для возможного дообучения
        save_path = os.path.join(config.SAVE_DIR, f"{os.path.splitext(filename)[0]}_raw.json")
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump({
                "audio_file": file_path,
                "transcription": transcription,
                "segments": matched_segments,
                "speaker_segments": speaker_segments
            }, f, ensure_ascii=False, indent=4)

        return jsonify({
            "transcription": transcription,
            "words": word_timestamps,
            "segments": matched_segments,
            # также можно передать путь к аудио, если это необходимо
            "audio_file_path": f"/uploaded_audio/{filename}"
        })


    except Exception as e:
        logger.error(f"Audio processing error: {str(e)}")
        return jsonify({"error": f"Audio processing error: {str(e)}"}), 500


@app.route("/save_edits", methods=["POST"])
def save_edits():
    """Сохраняет отредактированную транскрипцию для последующего дообучения"""
    try:
        data = request.json
        audio_file = data.get("audio_file")
        corrected_transcription = data.get("corrected_transcription", "").strip()
        segments = data.get("segments", [])

        # Проверка на наличие данных
        if not audio_file or not corrected_transcription:
            return jsonify({"error": "Invalid data for saving"}), 400

        # Извлекаем только имя файла из пути, если передан полный путь
        if audio_file.startswith("/uploaded_audio/"):
            audio_filename = audio_file.replace("/uploaded_audio/", "")
        else:
            audio_filename = audio_file

        # Подготовка данных для сохранения
        training_data = {
            "audio_file": os.path.join(config.UPLOAD_FOLDER, audio_file),
            "transcription": corrected_transcription,
            "segments": segments,
            "edited_at": time.strftime("%Y-%m-%d %H:%M:%S")
        }

        # Устанавливаем путь для сохранения JSON
        output_path = os.path.join(
            config.SAVE_DIR,
            f"{os.path.splitext(audio_file)[0]}_edited.json"
        )

        # Сохраняем JSON-файл
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(training_data, f, ensure_ascii=False, indent=4)

        logger.info(f"Edited data saved to {output_path}")
        return jsonify({"message": f"Data saved to {output_path}"})
    except Exception as e:
        logger.error(f"Edit saving error: {str(e)}")
        return jsonify({"error": f"Save error: {str(e)}"}), 500

@app.route('/favicon.ico')
def favicon():
    # чтобы избавиться от 404 по favicon
    return send_from_directory(os.path.join(app.root_path, 'static'),
                               'logo.ico', mimetype='image/vnd.microsoft.icon')

@app.route('/segments', methods=['GET'])
def get_segments_compact():
    """
    Отдаёт сохранённые сегменты для клиента (компактный UI).
    """
    path = os.path.join('saved_data', 'segments.json')
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        segments = data.get('segments', [])
    else:
        segments = []
    return jsonify({'segments': segments})

@app.route('/segments', methods=['POST'])
def save_segments_compact():
    """
    Принимает сегменты от клиента и сохраняет на диск атомарно.
    """
    os.makedirs('saved_data', exist_ok=True)
    payload = request.get_json(silent=True) or {}
    segments = payload.get('segments', [])
    tmp = os.path.join('saved_data', 'segments.tmp.json')
    final = os.path.join('saved_data', 'segments.json')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump({'segments': segments}, f, ensure_ascii=False, indent=2)
    os.replace(tmp, final)
    return jsonify({'ok': True, 'count': len(segments)})



# Общий обработчик ошибок
@app.errorhandler(Exception)
def handle_error(e):
    logger.error(f"Unhandled exception: {str(e)}", exc_info=True)
    return render_template(
        "error.html",
        error_type=type(e).__name__,
        error_message=str(e)
    ), 500

# Маршрут для тестирования страницы ошибки
@app.route("/test_error")
def test_error():
    return render_template(
        "error.html", 
        error_type="TestError", 
        error_message="This is a test error page"
    )

@app.after_request
def after_request(response):
    """Добавляет CORS заголовки ко всем ответам"""
    response.headers.add('Access-Control-Allow-Origin' , '*')
    response.headers.add('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, OPTIONS')
    response.headers.add('Access-Control-Allow-Headers' , 'Content-Type, Authorization')

    return response

@app.before_request
def handle_preflight():
    if request.method == "OPTIONS":
        response = make_response()
        response.headers.add("Access-Control-Allow-Origin", "*")
        response.headers.add('Access-Control-Allow-Headers', "*")
        response.headers.add('Access-Control-Allow-Methods', "*")
        return response



# Запуск приложения
if __name__ == "__main__":
    # Проверка доступности Redis перед запуском
    try:
        if celery_app:
            celery_app.backend.client.ping()
            logger.info("Redis available, application ready to start")
        else:
            logger.warning("Redis unavailable, some functions (fine-tuning) will not work")
    except Exception as e:
        logger.error(f"Redis check error before startup: {str(e)}")
        print(f"WARNING: Redis not available ({str(e)}). Start Redis before using the application.")
        print("Run command: python check_redis.py for check and instructions.")

    # Отключаем многопоточность для избежания проблем с PyTorch
    app.run(host="0.0.0.0", port=5001, threaded=False, processes=1)