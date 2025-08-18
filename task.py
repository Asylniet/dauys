import os
from typing import List, Dict

import torch
import sys
from datetime import datetime
from celery import Celery
from transformers import WhisperForConditionalGeneration, WhisperProcessor, TrainingArguments, Trainer, \
    DataCollatorForSeq2Seq, EarlyStoppingCallback
from transformers.trainer_callback import TrainerCallback
from utils import prepare_dataset, log_memory_usage
import logging
from celery import Celery

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler("task.log"), logging.StreamHandler()]
)

# Настройка Celery. 'redis://localhost:6379/0' - это URL вашего Redis сервера.
logger = logging.getLogger(__name__)
try:
    celery_app = Celery('tasks', broker='redis://localhost:6379/0', backend='redis://localhost:6379/0')
    # Проверка соединения с Redis
    celery_app.backend.client.ping()
    logger.info("Соединение с Redis установлено успешно в модуле task.py")
except Exception as e:
    logger.error(f"Ошибка подключения к Redis в модуле task.py: {str(e)}")

# Класс для отслеживания прогресса обучения
class ProgressCallback(TrainerCallback):
    """Колбэк для отслеживания прогресса обучения и передачи его в Celery."""

    def __init__(self, task):
        self.task = task
        self.last_progress = 0

    def on_step_end(self, args, state, control, **kwargs):
        # state.epoch - текущая эпоха (с плавающей точкой)
        # args.num_train_epochs - общее количество эпох
        progress = round((state.epoch / args.num_train_epochs) * 100)

        # Обновляем состояние, только если прогресс изменился, чтобы не спамить Redis
        if progress > self.last_progress:
            self.task.update_state(state='PROGRESS', meta={'progress': progress})
            self.last_progress = progress


@celery_app.task(bind=True)
def run_fine_tuning_task(self, base_model_path, save_dir):
    """
    Фоновая задача Celery для дообучения модели Whisper.
    'self' - это объект задачи, который позволяет отслеживать состояние.
    """
    try:
        self.update_state(state='PROGRESS', meta={'progress': 0, 'status': 'Инициализация задачи...'})
        logger.info(f"Запуск задачи дообучения. Базовая модель: {base_model_path}, Директория данных: {save_dir}")

        # Создаем директорию для моделей, если она не существует
        os.makedirs("./models", exist_ok=True)

        # Определяем, доступен ли GPU и настраиваем устройство
        use_gpu = torch.cuda.is_available()
        device = "cuda" if use_gpu else "cpu"
        logger.info(f"Используемое устройство для обучения: {device}")

        # Обработка параметров в зависимости от устройства
        batch_size = 8 if use_gpu else 4
        gradient_accumulation = 2 if use_gpu else 4
        fp16_training = use_gpu  # Используем fp16 только на GPU

        self.update_state(state='PROGRESS', meta={'progress': 2, 'status': 'Загрузка модели...'})

        # 1. Загружаем модель и процессор
        try:
            model = WhisperForConditionalGeneration.from_pretrained(base_model_path).to(device)
            processor = WhisperProcessor.from_pretrained(base_model_path)
            logger.info(f"Модель {base_model_path} успешно загружена")
        except Exception as e:
            logger.error(f"Ошибка при загрузке модели: {str(e)}")
            return {'progress': 0, 'status': f"Ошибка при загрузке модели: {str(e)}"}

        # 2. Готовим датасет
        self.update_state(state='PROGRESS', meta={'progress': 5, 'status': 'Подготовка данных...'})
        try:
            json_files = [os.path.join(save_dir, f) for f in os.listdir(save_dir) if f.endswith(".json")]
            if not json_files:
                error_msg = "Нет данных для дообучения в указанной директории."
                logger.error(error_msg)
                return {'progress': 0, 'error': error_msg, 'state': 'FAILURE'}

            logger.info(f"Найдено {len(json_files)} JSON-файлов для обучения")
            log_memory_usage("перед подготовкой датасета")
            dataset = prepare_dataset(json_files, base_model_path)
            log_memory_usage("после подготовки датасета")
            logger.info(f"Датасет успешно подготовлен: {len(dataset['train'])} обучающих и {len(dataset['test'])} тестовых примеров")
        except Exception as e:
            logger.error(f"Ошибка при подготовке датасета: {str(e)}")
            return {'progress': 0, 'error': f"Ошибка при подготовке данных: {str(e)}"}

        # 3. Настраиваем обучение
        self.update_state(state='PROGRESS', meta={'progress': 10, 'status': 'Настройка процесса обучения...'})
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = f"./fine_tuned_output_{timestamp}"

        try:
            # Улучшенные параметры обучения
            training_args = TrainingArguments(
                output_dir=output_dir,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation,
                learning_rate=1e-5,
                warmup_ratio=0.1,  # Более стабильный вариант, чем фиксированные шаги
                num_train_epochs=3,
                evaluation_strategy="epoch",
                save_strategy="epoch",
                logging_steps=25,
                dataloader_num_workers=min(4, os.cpu_count() or 1),  # Адаптивное число рабочих процессов
                remove_unused_columns=False,
                label_names=["labels"],
                load_best_model_at_end=True,
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                fp16=fp16_training,
                save_total_limit=2,  # Экономим место на диске
                report_to="none",  # Отключаем ненужные отчеты
            )

            data_collator = DataCollatorForSeq2Seq(
                processor=processor,
                model=model,
                padding=True
            )

            # Настраиваем колбэк для отслеживания прогресса
            callbacks = [
                ProgressCallback(self),
                EarlyStoppingCallback(early_stopping_patience=2)  # Останавливаем обучение, если нет улучшений
            ]

            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=dataset["train"],
                eval_dataset=dataset["test"],
                data_collator=data_collator,
                tokenizer=processor.feature_extractor,
                callbacks=callbacks
            )

            logger.info("Тренер успешно настроен")
        except Exception as e:
            error_msg = f"Ошибка при настройке обучения: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return {'progress': 0, 'error': error_msg, 'state': 'FAILURE'}

        # 4. Запускаем обучение
        self.update_state(state='PROGRESS', meta={'progress': 15, 'status': 'Начало обучения...'})
        try:
            trainer.train()
            logger.info("Обучение успешно завершено")
        except Exception as e:
            error_msg = f"Ошибка в процессе обучения: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return {'progress': 0, 'error': error_msg, 'state': 'FAILURE'}

        # 5. Сохраняем модель
        self.update_state(state='PROGRESS', meta={'progress': 95, 'status': 'Сохранение модели...'})
        try:
            # Создаем осмысленное имя модели на основе базовой модели и времени
            base_name = os.path.basename(base_model_path)
            model_name = f"{base_name}_finetuned_{timestamp}"
            final_path = os.path.join("./models", model_name)

            trainer.save_model(final_path)
            processor.save_pretrained(final_path)

            # Очищаем временные файлы обучения для экономии места
            try:
                import shutil
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir)
                logger.info(f"Временная директория {output_dir} успешно удалена")
            except Exception as e:
                logger.warning(f"Не удалось удалить временные файлы: {str(e)}")

            logger.info(f"Модель успешно сохранена в {final_path}")
            return {'progress': 100, 'status': f"Модель успешно дообучена и сохранена как {model_name}"}
        except Exception as e:
            error_msg = f"Ошибка при сохранении модели: {str(e)}"
            logger.error(error_msg, exc_info=True)
            return {'progress': 0, 'error': error_msg, 'state': 'FAILURE'}

    except Exception as e:
        error_message = f"Непредвиденная ошибка в задаче дообучения: {str(e)}"
        logger.error(error_message, exc_info=True)
        return {'progress': 0, 'error': error_message}

def get_word_timestamps(segments: List[Dict]) -> List[Dict]:
    """
    Извлекает таймстампы слов из списка сегментов.

    Args:
        segments (list[dict]): Список словарей, где каждый словарь представляет сегмент.
                                Каждый сегмент содержит информацию о начале, конце и список слов с их таймстампом.

    Returns:
        list[dict]: Список словарей, где каждый словарь содержит информацию о слове, его времени начала и времени окончания.

    """
    word_timestamps = []
    for segment in segments:
        words = segment.get('words', [])
        for word in words:
            word_timestamps.append({
                'word': word['word'],
                'start': word['start'],
                'end': word['end'],
            })
    return word_timestamps