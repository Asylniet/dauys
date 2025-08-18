import json
import logging
import os
from typing import Dict, List, Any, Optional
import difflib
import re

# Logger setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_json_data(file_path: str) -> Optional[Dict[str, Any]]:
    """Load data from JSON file"""
    try:
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return None
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        logger.info(f"Data loaded from: {file_path}")
        return data
    
    except Exception as e:
        logger.error(f"Error loading JSON file: {str(e)}")
        return None


def save_json_data(file_path: str, data: Dict[str, Any]) -> bool:
    """Save data to JSON file"""
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
        
        logger.info(f"Data saved to: {file_path}")
        return True
    
    except Exception as e:
        logger.error(f"Error saving JSON file: {str(e)}")
        return False


def clean_text_for_alignment(text: str) -> str:
    """Clean text for alignment (remove punctuation, convert to lowercase)"""
    try:
        # Remove punctuation and convert to lowercase
        cleaned = re.sub(r'[^\w\s]', '', text.lower())
        # Remove extra whitespace
        cleaned = ' '.join(cleaned.split())
        return cleaned
    except Exception as e:
        logger.error(f"Text cleaning error: {str(e)}")
        return text


def calculate_text_similarity(text1: str, text2: str) -> float:
    """Calculate similarity between two texts"""
    try:
        # Clean texts
        clean_text1 = clean_text_for_alignment(text1)
        clean_text2 = clean_text_for_alignment(text2)
        
        # Calculate similarity using SequenceMatcher
        similarity = difflib.SequenceMatcher(None, clean_text1, clean_text2).ratio()
        return similarity
    
    except Exception as e:
        logger.error(f"Text similarity calculation error: {str(e)}")
        return 0.0


def match_segments_to_transcription(segments: List[Dict[str, Any]], transcription: str) -> List[Dict[str, Any]]:
    """Match segments to full transcription"""
    try:
        if not segments or not transcription:
            logger.warning("Empty segments or transcription provided")
            return segments
        
        # Clean full transcription
        clean_transcription = clean_text_for_alignment(transcription)
        transcription_words = clean_transcription.split()
        
        updated_segments = []
        word_index = 0
        
        for segment in segments:
            segment_text = segment.get('text', '')
            
            if not segment_text:
                updated_segments.append(segment)
                continue
            
            # Clean segment text
            clean_segment_text = clean_text_for_alignment(segment_text)
            segment_words = clean_segment_text.split()
            
            # Find best match in transcription
            best_match_start = word_index
            best_similarity = 0.0
            
            # Search for best matching position
            for start_pos in range(max(0, word_index - 10), 
                                 min(len(transcription_words) - len(segment_words) + 1, word_index + 20)):
                
                candidate_text = ' '.join(transcription_words[start_pos:start_pos + len(segment_words)])
                similarity = calculate_text_similarity(clean_segment_text, candidate_text)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_start = start_pos
            
            # Update segment if good match found
            if best_similarity > 0.5:  # Threshold for acceptable match
                matched_text = ' '.join(transcription_words[best_match_start:best_match_start + len(segment_words)])
                
                # Update segment with matched text
                updated_segment = segment.copy()
                updated_segment['aligned_text'] = matched_text
                updated_segment['alignment_score'] = best_similarity
                updated_segment['word_start_index'] = best_match_start
                updated_segment['word_end_index'] = best_match_start + len(segment_words)
                
                updated_segments.append(updated_segment)
                word_index = best_match_start + len(segment_words)
                
                logger.debug(f"Aligned segment: '{segment_text}' -> '{matched_text}' (score: {best_similarity:.2f})")
            else:
                # Keep original segment if no good match
                updated_segments.append(segment)
                logger.warning(f"No good alignment found for segment: '{segment_text}'")
        
        logger.info(f"Aligned {len(updated_segments)} segments")
        return updated_segments
    
    except Exception as e:
        logger.error(f"Segment alignment error: {str(e)}")
        return segments


def validate_alignment_quality(segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate alignment quality and return statistics"""
    try:
        stats = {
            'total_segments': len(segments),
            'aligned_segments': 0,
            'average_score': 0.0,
            'low_quality_segments': [],
            'unaligned_segments': []
        }
        
        total_score = 0.0
        
        for i, segment in enumerate(segments):
            if 'alignment_score' in segment:
                stats['aligned_segments'] += 1
                score = segment['alignment_score']
                total_score += score
                
                if score < 0.7:  # Low quality threshold
                    stats['low_quality_segments'].append({
                        'index': i,
                        'text': segment.get('text', ''),
                        'score': score
                    })
            else:
                stats['unaligned_segments'].append({
                    'index': i,
                    'text': segment.get('text', '')
                })
        
        if stats['aligned_segments'] > 0:
            stats['average_score'] = total_score / stats['aligned_segments']
        
        logger.info(f"Alignment quality: {stats['aligned_segments']}/{stats['total_segments']} segments aligned, "
                   f"average score: {stats['average_score']:.2f}")
        
        return stats
    
    except Exception as e:
        logger.error(f"Alignment quality validation error: {str(e)}")
        return {}


def fix_alignment_gaps(segments: List[Dict[str, Any]], transcription: str) -> List[Dict[str, Any]]:
    """Fix gaps in alignment by filling missing parts"""
    try:
        if not segments:
            return segments
        
        clean_transcription = clean_text_for_alignment(transcription)
        transcription_words = clean_transcription.split()
        
        fixed_segments = []
        last_word_index = 0
        
        for segment in segments:
            if 'word_start_index' in segment and 'word_end_index' in segment:
                start_index = segment['word_start_index']
                end_index = segment['word_end_index']
                
                # Fill gap if there is one
                if start_index > last_word_index:
                    gap_text = ' '.join(transcription_words[last_word_index:start_index])
                    if gap_text.strip():
                        gap_segment = {
                            'text': gap_text,
                            'start': segment.get('start', 0) - 1,  # Estimate timing
                            'end': segment.get('start', 0),
                            'type': 'gap_fill',
                            'word_start_index': last_word_index,
                            'word_end_index': start_index
                        }
                        fixed_segments.append(gap_segment)
                        logger.debug(f"Added gap segment: '{gap_text}'")
                
                fixed_segments.append(segment)
                last_word_index = end_index
            else:
                fixed_segments.append(segment)
        
        # Fill remaining text at the end
        if last_word_index < len(transcription_words):
            remaining_text = ' '.join(transcription_words[last_word_index:])
            if remaining_text.strip():
                last_segment = fixed_segments[-1] if fixed_segments else {}
                end_segment = {
                    'text': remaining_text,
                    'start': last_segment.get('end', 0),
                    'end': last_segment.get('end', 0) + 5,  # Estimate timing
                    'type': 'gap_fill',
                    'word_start_index': last_word_index,
                    'word_end_index': len(transcription_words)
                }
                fixed_segments.append(end_segment)
                logger.debug(f"Added end segment: '{remaining_text}'")
        
        logger.info(f"Fixed alignment: {len(fixed_segments)} total segments (was {len(segments)})")
        return fixed_segments
    
    except Exception as e:
        logger.error(f"Alignment gap fixing error: {str(e)}")
        return segments


def export_alignment_report(segments: List[Dict[str, Any]], output_file: str) -> bool:
    """Export alignment report to file"""
    try:
        report = {
            'timestamp': str(datetime.now()),
            'total_segments': len(segments),
            'alignment_stats': validate_alignment_quality(segments),
            'segments': []
        }
        
        for i, segment in enumerate(segments):
            segment_info = {
                'index': i,
                'text': segment.get('text', ''),
                'start': segment.get('start', 0),
                'end': segment.get('end', 0),
                'aligned': 'alignment_score' in segment,
                'alignment_score': segment.get('alignment_score', 0.0),
                'type': segment.get('type', 'original')
            }
            report['segments'].append(segment_info)
        
        # Save report
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=4)
        
        logger.info(f"Alignment report exported to: {output_file}")
        return True
    
    except Exception as e:
        logger.error(f"Error exporting alignment report: {str(e)}")
        return False
import json
import logging
import os
from typing import Dict, List, Any, Optional
import difflib
import re
from datetime import datetime

# Настройка логирования
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def update_segments_with_transcription(segments: List[Dict[str, Any]], transcription: str) -> List[Dict[str, Any]]:
    """
    Обновляет сегменты, сопоставляя их с полной транскрипцией.

    Args:
        segments: Список сегментов с временными метками
        transcription: Полный текст транскрипции

    Returns:
        Список обновленных сегментов
    """
    if not segments or not transcription:
        logger.warning("Пустые сегменты или транскрипция")
        return segments

    # Разбиваем транскрипцию на слова
    words = transcription.split()

    # Обрабатываем сегменты и извлекаем слова
    updated_segments = []
    word_index = 0

    for segment in segments:
        # Разбиваем текст сегмента на слова
        segment_text = segment.get("text", "").strip()
        segment_words = segment_text.split()

        # Количество слов в этом сегменте
        word_count = len(segment_words)

        # Если индекс слова находится в пределах общего списка слов
        if word_index + word_count <= len(words):
            # Берем соответствующие слова из полной транскрипции
            matched_words = words[word_index:word_index + word_count]
            word_index += word_count

            # Создаем обновленный сегмент
            updated_segment = segment.copy()
            updated_segment["text"] = " ".join(matched_words)
            updated_segments.append(updated_segment)
        else:
            # Если слов недостаточно, оставляем оригинальный сегмент
            updated_segments.append(segment)
            logger.warning(f"Не хватает слов для сегмента: {segment_text}")

    return updated_segments


def get_word_timestamps(segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Создает временные метки для каждого слова на основе сегментов

    Args:
        segments: Список сегментов с временными метками и текстом

    Returns:
        Список словарей с временными метками для каждого слова
    """
    word_timestamps = []

    for segment in segments:
        # Пропускаем сегменты без текста или временных меток
        if not segment.get("text") or "start" not in segment or "end" not in segment:
            continue

        segment_text = segment["text"].strip()
        segment_start = float(segment["start"])
        segment_end = float(segment["end"])
        segment_duration = segment_end - segment_start

        # Разбиваем текст сегмента на слова
        words = segment_text.split()
        word_count = len(words)

        if word_count == 0:
            continue

        # Равномерно распределяем время между словами в сегменте
        word_duration = segment_duration / word_count

        for i, word in enumerate(words):
            word_start = segment_start + (i * word_duration)
            word_end = word_start + word_duration

            word_timestamps.append({
                "text": word,
                "start": word_start,
                "end": word_end
            })

    return word_timestamps