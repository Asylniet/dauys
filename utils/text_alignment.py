import re
import difflib
import logging
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

def align_segments_with_transcription(segments: List[Dict[str, Any]], transcription: str) -> List[Dict[str, Any]]:
    """
    Выравнивает сегменты с полной транскрипцией для лучшего соответствия слов

    Args:
        segments: Список сегментов с временными метками и текстом
        transcription: Полная транскрипция аудио

    Returns:
        Список обновленных сегментов с правильно согласованным текстом
    """
    if not segments or not transcription:
        logger.warning("Отсутствуют сегменты или транскрипция для выравнивания")
        return segments

    # Очистка транскрипции - удаление лишних пробелов и символов новой строки
    clean_transcription = " ".join(transcription.replace("\n", " ").split())

    # Объединение текста из всех сегментов
    segments_text = " ".join([segment["text"].strip() for segment in segments])
    segments_text = " ".join(segments_text.split())  # Очистка лишних пробелов

    logger.info(f"Длина транскрипции: {len(clean_transcription)} символов")
    logger.info(f"Длина текста из сегментов: {len(segments_text)} символов")

    # Если тексты примерно одинаковой длины, применяем выравнивание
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
                if segments_text[i:].startswith(segment_text[:10]):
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

    return updated_segments

def word_timestamps(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Создает временные метки для каждого слова на основе сегментов

    Args:
        segments: Список сегментов с временными метками и текстом

    Returns:
        Список словарей с временными метками для каждого слова
    """
    word_timings = []

    for segment in segments:
        start_time = segment["start"]
        end_time = segment["end"]
        text = segment["text"]

        # Разбиваем текст сегмента на слова
        words = text.split()

        if not words:
            continue

        # Равномерно распределяем время между словами
        segment_duration = end_time - start_time
        word_duration = segment_duration / len(words)

        for i, word in enumerate(words):
            word_start = start_time + i * word_duration
            word_end = word_start + word_duration

            word_timings.append({
                "word": word,
                "start": round(word_start, 3),
                "end": round(word_end, 3)
            })

    return word_timings
