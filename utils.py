import os
import json
import logging
import pandas as pd
import numpy as np
import gc
import psutil
import torch
import re
from tqdm import tqdm
from datasets import Dataset, DatasetDict, Audio
from transformers import WhisperProcessor
from typing import List, Dict, Any, Optional, Union, Tuple
import logging
import difflib

# Настройка логирования
logger = logging.getLogger(__name__)

# Функция для мониторинга использования памяти
def log_memory_usage(message=""):
    """Логирует текущее использование памяти"""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    mem_usage_mb = mem_info.rss / 1024 / 1024  # в МБ
    logger.info(f"Использование памяти{' '+message if message else ''}: {mem_usage_mb:.2f} МБ")

def validate_audio_file(audio_path: str) -> bool:
    """
    Проверяет доступность и корректность аудиофайла.

    Args:
        audio_path: Путь к аудиофайлу

    Returns:
        bool: True, если файл существует и доступен, иначе False
    """
    if not os.path.exists(audio_path):
        logger.warning(f"Аудиофайл не найден: {audio_path}")
        return False

    # Проверка расширения файла
    valid_extensions = (".wav", ".mp3", ".ogg", ".flac", ".m4a")
    if not audio_path.lower().endswith(valid_extensions):
        logger.warning(f"Неподдерживаемый формат аудиофайла: {audio_path}")
        return False

    # Проверка размера файла
    try:
        file_size = os.path.getsize(audio_path)
        if file_size == 0:
            logger.warning(f"Аудиофайл пуст: {audio_path}")
            return False
        elif file_size < 1024:  # Подозрительно маленький файл (менее 1KB)
            logger.warning(f"Аудиофайл подозрительно маленький: {audio_path} ({file_size} байт)")
            # Не возвращаем False, но предупреждаем
    except Exception as e:
        logger.warning(f"Не удалось проверить размер файла {audio_path}: {str(e)}")
        return False

    return True

def validate_text(text: str) -> bool:
    """
    Проверяет корректность текста для обучения.

    Args:
        text (str): Текст транскрипции

    Returns:
        bool: True, если текст корректный, иначе False
    """
    import re
    if not text or not isinstance(text, str):
        logger.warning("Получен пустой текст или не строка")
        return False

    # Минимальная длина текста (например, 3 символа)
    cleaned_text = text.strip()
    if len(cleaned_text) < 3:
        logger.warning(f"Текст слишком короткий: '{text}'")
        return False

    # Проверка на наличие только пробельных символов или знаков пунктуации
    if re.match(r'^[\s\p{P}]+$', cleaned_text, re.UNICODE):
        logger.warning(f"Текст содержит только пробелы или знаки пунктуации: '{text}'")
        return False

    # Проверка на разумное максимальное количество символов
    if len(cleaned_text) > 10000:  # Установите разумное ограничение для вашего случая
        logger.warning(f"Текст слишком длинный: {len(cleaned_text)} символов")
        # Мы не отклоняем длинный текст, но логируем предупреждение

    return True

def align_segments_with_transcription(segments: List[Dict[str, Any]], transcription: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Выравнивает сегменты с полной транскрипцией для лучшего соответствия слов

    Args:
        segments: Список сегментов с временными метками и текстом
        transcription: Полная транскрипция аудио

    Returns:
        Кортеж из списка обновленных сегментов и списка сегментов на уровне слов
    """
    if not segments or not transcription:
        logger.warning("Отсутствуют сегменты или транскрипция для выравнивания")
        return segments, []

    # Очистка транскрипции - удаление лишних пробелов и символов новой строки
    clean_transcription = " ".join(transcription.replace("\n", " ").split())

    # Объединение текста из всех сегментов
    segments_text = " ".join([segment["text"].strip() for segment in segments])
    segments_text = " ".join(segments_text.split())  # Очистка лишних пробелов

    logger.info(f"Длина транскрипции: {len(clean_transcription)} символов")
    logger.info(f"Длина текста из сегментов: {len(segments_text)} символов")

    # Используем диффлиб для поиска соответствий между полной транскрипцией и текстом сегментов
    matcher = difflib.SequenceMatcher(None, segments_text, clean_transcription)

    # Создание карты соответствия позиций
    position_map = {}
    for a, b, size in matcher.get_matching_blocks():
        if size > 3:  # Игнорируем слишком маленькие соответствия
            for i in range(size):
                position_map[a + i] = b + i

    # Разбиваем транскрипцию на слова
    words = clean_transcription.split()
    word_positions = []
    pos = 0

    for word in words:
        word_positions.append((pos, pos + len(word)))
        pos += len(word) + 1  # +1 для пробела

    # Создаем новые сегменты с правильными словами
    updated_segments = []
    current_position = 0

    for segment in segments:
        start_time = segment["start"]
        end_time = segment["end"]
        segment_text = segment["text"].strip()

        # Определяем, какие слова относятся к данному сегменту
        segment_length = len(segment_text)
        segment_words = []

        # Поиск соответствующих слов в транскрипции
        segment_start_pos = None

        # Ищем начальную позицию сегмента в карте соответствия
        for i in range(current_position, len(segments_text)):
            if i in position_map and segment_start_pos is None:
                if segments_text[i:].startswith(segment_text[:min(10, len(segment_text))]):
                    segment_start_pos = position_map[i]
                    break

        if segment_start_pos is not None:
            # Находим слова, которые попадают в этот сегмент
            for i, (word_start, word_end) in enumerate(word_positions):
                if word_start >= segment_start_pos and word_start < segment_start_pos + segment_length:
                    segment_words.append(words[i])

            # Обновляем текущую позицию для следующего сегмента
            current_position += segment_length + 1

        # Если не нашли соответствующих слов, оставляем оригинальный текст
        if not segment_words:
            updated_segments.append(segment)
        else:
            updated_segment = segment.copy()
            updated_segment["text"] = " ".join(segment_words)
            updated_segments.append(updated_segment)

    # Создаем временные метки для каждого слова
    word_segments = get_word_level_timing(updated_segments)

    return updated_segments, word_segments


## AI Assistant


## AI Assistant
def get_word_timestamps(segments: List[Dict]) -> List[Dict]:
    """
    Разбивает сегменты текста на отдельные слова и присваивает каждому слову временные метки.
    Время распределяется пропорционально длине слов в сегменте.
    """
    if not segments:
        return []

    word_timestamps = []
    for segment in segments:
        words = segment.get('text', '').strip().split()
        if not words:
            continue

        start_time = segment.get('start')
        end_time = segment.get('end')

        if start_time is None or end_time is None:
            continue

        duration = end_time - start_time
        total_chars = sum(len(word) for word in words)
        if total_chars == 0:
            continue

        current_time = start_time
        for word in words:
            word_duration = (len(word) / total_chars) * duration
            word_end_time = current_time + word_duration
            word_timestamps.append({
                "word": word,
                "start": round(current_time, 3),
                "end": round(word_end_time, 3)
            })
            current_time = word_end_time

    return word_timestamps


def process_data_item(item: Dict[str, Any], valid_data: List[Dict[str, Any]], processor: WhisperProcessor) -> bool:
    """
    Обрабатывает элемент данных для добавления в датасет.

    Args:
        item: Словарь с данными элемента
        valid_data: Список для сохранения обработанных элементов
        processor: Процессор Whisper для токенизации

    Returns:
        bool: True, если элемент успешно обработан, иначе False
    """
    # Проверка наличия необходимых полей
    audio_key = next((k for k in ['audio_file', 'audio_filepath', 'audio'] if k in item), None)
    text_key = next((k for k in ['transcription', 'text', 'transcript'] if k in item), None)

    if not audio_key or not text_key:
        logger.warning("Не найдены необходимые ключи для аудио или текста")
        return False

    audio_path = item[audio_key]
    text = item[text_key]

    # Проверка аудиофайла
    if not validate_audio_file(audio_path):
        return False

    # Проверка текста
    if not validate_text(text):
        return False

    try:
        # Токенизация текста
        tokenized_text = processor.tokenizer(text, truncation=True, max_length=512)            
        # Подготовка словаря данных
        processed_item = {
            "audio_file": audio_path,
            "text": text,
            "input_features": np.zeros((80, 3000), dtype=np.float32),  # Заглушка, будет заполнена при загрузке
            "labels": tokenized_text["input_ids"]
        }
        valid_data.append(processed_item)
        return True
    except Exception as e:
        logger.error(f"Ошибка при обработке элемента: {str(e)}")
        return False

def prepare_dataset(json_files: List[str], processor_path: str) -> Dict[str, Dataset]:
    """
    Готовит датасет для обучения из списка JSON-файлов с улучшенной валидацией и обработкой ошибок.

    Args:
        json_files (List[str]): Список путей к JSON-файлам с данными.
        processor_path (str): Путь к предобученному процессору для токенизации.

    Returns:
        Dict[str, Dataset]: Словарь с 'train' и 'test' датасетами.

    Raises:
        ValueError: Если нет подходящих данных или возникают проблемы с подготовкой датасета.
    """
    logger.info(f"Начало подготовки датасета из {len(json_files)} файлов")
    log_memory_usage("в начале подготовки датасета")

    # Проверка наличия процессора
    if not os.path.exists(processor_path) and not processor_path.startswith(('http://', 'https://', 'openai/', 'whisper-')):
        raise ValueError(f"Процессор не найден по пути: {processor_path}")

    valid_data = []
    invalid_files = 0
    empty_text = 0
    missing_audio = 0

    try:
        # Загрузка процессора
        try:
            processor = WhisperProcessor.from_pretrained(processor_path)
            logger.info(f"Процессор успешно загружен из {processor_path}")
        except Exception as e:
            logger.error(f"Ошибка загрузки процессора: {str(e)}")
            raise ValueError(f"Не удалось загрузить процессор: {str(e)}")

        # Обработка JSON-файлов
        for file_path in tqdm(json_files, desc="Обработка файлов"):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)

                # Если данные в формате списка, обрабатываем каждый элемент
                if isinstance(data, list):
                    for item in data:
                        if process_data_item(item, valid_data, processor):
                            logger.debug(f"Успешно обработан элемент из {file_path}")
                        else:
                            invalid_files += 1
                # Если данные - один объект, обрабатываем его
                elif isinstance(data, dict):
                    if process_data_item(data, valid_data, processor):
                        logger.debug(f"Успешно обработан файл {file_path}")
                    else:
                        invalid_files += 1
                else:
                    logger.warning(f"Неподдерживаемый формат данных в {file_path}")
                    invalid_files += 1

            except json.JSONDecodeError:
                logger.warning(f"Не удалось прочитать JSON из файла {file_path}")
                invalid_files += 1
            except Exception as e:
                logger.warning(f"Ошибка при обработке файла {file_path}: {str(e)}")
                invalid_files += 1

        # Проверка наличия данных после обработки
        if not valid_data:
            error_msg = (
                "Не найдено подходящих данных для подготовки датасета. "
                f"Обработано файлов: {len(json_files)}, из них: "
                f"некорректных - {invalid_files}, с отсутствующим аудио - {missing_audio}, "
                f"с пустым текстом - {empty_text}."
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

        logger.info(f"Подготовлено {len(valid_data)} примеров для обучения. Отброшено файлов: {invalid_files}")

        # Создание датасета и разделение на обучающую и тестовую выборки
        dataset = Dataset.from_list(valid_data)

        # Проверка на дубликаты
        if len(valid_data) > 1:
            # Находим и удаляем дубликаты по аудио файлам
            audio_files = dataset['audio_file']
            duplicates = []
            seen = set()

            for i, file in enumerate(audio_files):
                if file in seen:
                    duplicates.append(i)
                else:
                    seen.add(file)

            if duplicates:
                logger.warning(f"Обнаружено {len(duplicates)} дубликатов аудиофайлов, они будут удалены")
                # Создаем индексы строк без дубликатов
                indices = [i for i in range(len(dataset)) if i not in duplicates]
                dataset = dataset.select(indices)
                logger.info(f"После удаления дубликатов осталось {len(dataset)} записей")

        log_memory_usage("после создания датасета")

        # Разделение на обучающую и тестовую выборки
        if len(dataset) < 2:
            logger.warning("Недостаточно данных для разделения на train/test. Используется весь датасет для обучения.")
            return {"train": dataset, "test": dataset}

        # Делим датасет, сохраняя 10% для проверки
        split_dataset = dataset.train_test_split(test_size=0.1, shuffle=True, seed=42)
        logger.info(f"Датасет разделен: {len(split_dataset['train'])} обучающих и {len(split_dataset['test'])} тестовых примеров")

        return split_dataset

    except Exception as e:
        logger.error(f"Непредвиденная ошибка при подготовке датасета: {str(e)}")
        raise ValueError(f"Не удалось подготовить датасет: {str(e)}")
import os
import json
import glob
import logging
import torch
import psutil
import numpy as np
from datasets import Dataset, DatasetDict, Audio
from transformers import WhisperProcessor

# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler("utils.log"), logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def log_memory_usage(checkpoint_name=""):
    """Логирует текущее использование памяти"""
    # Информация о памяти CPU
    process = psutil.Process(os.getpid())
    cpu_memory_mb = process.memory_info().rss / 1024 / 1024

    # Информация о памяти GPU, если доступна
    gpu_memory_mb = 0
    if torch.cuda.is_available():
        gpu_memory_mb = torch.cuda.memory_allocated() / 1024 / 1024

    logger.info(f"Использование памяти {checkpoint_name}: CPU: {cpu_memory_mb:.2f} MB, GPU: {gpu_memory_mb:.2f} MB")


def prepare_dataset(json_files, model_path):
    """Подготавливает датасет из JSON-файлов для дообучения модели."""
    logger.info(f"Подготовка датасета из {len(json_files)} файлов, используя модель {model_path}")

    # Загружаем процессор для токенизации
    processor = WhisperProcessor.from_pretrained(model_path)

    # Функция для загрузки JSON-файла
    def load_json_file(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Ошибка при загрузке файла {file_path}: {str(e)}")
            return None

    # Функция для токенизации текста
    def tokenize_text(text):
        try:
            # Дополнительная очистка текста
            text = text.strip().replace('\n', ' ')
            # Токенизация через процессор Whisper
            inputs = processor(text=text, return_tensors="pt", padding="max_length", max_length=448)
            # Возвращаем токены как список (без батч-измерения)
            return inputs.input_ids[0].tolist()
        except Exception as e:
            logger.error(f"Ошибка при токенизации текста: {str(e)}")
            # Возвращаем пустой список при ошибке
            return []

    # Извлекаем данные из JSON-файлов
    audio_paths = []
    transcriptions = []

    for file_path in json_files:
        data = load_json_file(file_path)
        if data and 'audio_file' in data and 'transcription' in data:
            audio_paths.append(data['audio_file'])
            transcriptions.append(data['transcription'])

    if not audio_paths:
        logger.error("Не удалось загрузить данные из JSON-файлов")
        return None

    # Токенизируем транскрипции
    labels = [tokenize_text(text) for text in transcriptions]

    # Создаем словарь с данными
    dataset_dict = {
        'audio_file': audio_paths,
        'transcription': transcriptions,
        'labels': labels
    }

    # Создаем датасет
    dataset = Dataset.from_dict(dataset_dict)

    # Делим на тренировочную и тестовую части
    splits = dataset.train_test_split(test_size=0.2, shuffle=True, seed=42)

    logger.info(f"Датасет создан: {len(splits['train'])} тренировочных и {len(splits['test'])} тестовых примеров")
    return DatasetDict({'train': splits['train'], 'test': splits['test']})


def get_word_level_timing(segments):
    """Создает временные метки для каждого слова на основе сегментов."""
    word_level_data = []

    for segment in segments:
        if 'text' not in segment or 'start' not in segment or 'end' not in segment:
            continue

        segment_text = segment['text'].strip()
        words = segment_text.split()

        if not words:
            continue

        segment_start = float(segment['start'])
        segment_end = float(segment['end'])
        segment_duration = segment_end - segment_start

        # Распределяем длительность сегмента равномерно между словами
        word_duration = segment_duration / len(words)

        for i, word in enumerate(words):
            word_start = segment_start + i * word_duration
            word_end = word_start + word_duration

            word_level_data.append({
                'text': word,
                'start': round(word_start, 3),
                'end': round(word_end, 3)
            })

    return word_level_data