from flask import Blueprint, request, jsonify, render_template
import os
import json
import logging
from utils import align_segments_with_transcription, get_word_timestamps

alignment_bp = Blueprint('alignment', __name__)
logger = logging.getLogger(__name__)

@alignment_bp.route("/align_segments", methods=["POST"])
def align_segments():
    """Выравнивает сегменты с транскрипцией для лучшего соответствия"""
    try:
        data = request.json

        if not data or 'segments' not in data or 'transcription' not in data:
            return jsonify({"error": "Необходимо указать 'segments' и 'transcription'"}), 400

        segments = data['segments']
        transcription = data['transcription']

        aligned_segments = align_segments_with_transcription(segments, transcription)

        # Создаем временные метки для каждого слова
        word_timings = get_word_timestamps(aligned_segments)

        return jsonify({
            "aligned_segments": aligned_segments,
            "word_timestamps": word_timings
        })

    except Exception as e:
        logger.error(f"Ошибка при выравнивании сегментов: {str(e)}")
        return jsonify({"error": f"Ошибка при выравнивании сегментов: {str(e)}"}), 500

@alignment_bp.route("/process_transcription_file", methods=["POST"])
def process_transcription_file():
    """Обрабатывает файл транскрипции для выравнивания сегментов с текстом"""
    try:
        data = request.json

        if not data or 'file_path' not in data:
            return jsonify({"error": "Необходимо указать 'file_path'"}), 400

        file_path = data['file_path']

        if not os.path.exists(file_path):
            return jsonify({"error": f"Файл не найден: {file_path}"}), 404

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                file_data = json.load(f)

            if 'segments' not in file_data or 'transcription' not in file_data:
                return jsonify({"error": "Файл должен содержать поля 'segments' и 'transcription'"}), 400

            # Выравниваем сегменты с транскрипцией
            aligned_segments = align_segments_with_transcription(
                file_data['segments'], file_data['transcription']
            )

            # Обновляем файл данных
            file_data['segments'] = aligned_segments
            file_data['word_timestamps'] = get_word_timestamps(aligned_segments)

            # Сохраняем обновленный файл
            new_file_path = file_path.replace('.json', '_aligned.json')
            with open(new_file_path, 'w', encoding='utf-8') as f:
                json.dump(file_data, f, ensure_ascii=False, indent=4)

            return jsonify({
                "success": True,
                "message": f"Файл успешно обработан и сохранен как {new_file_path}",
                "new_file_path": new_file_path
            })

        except json.JSONDecodeError:
            return jsonify({"error": "Некорректный формат JSON-файла"}), 400

    except Exception as e:
        logger.error(f"Ошибка при обработке файла транскрипции: {str(e)}")
        return jsonify({"error": f"Ошибка при обработке файла: {str(e)}"}), 500

@alignment_bp.route("/process_all_transcriptions", methods=["POST"])
def process_all_transcriptions():
    """Обрабатывает все файлы транскрипций в указанной директории"""
    try:
        data = request.json

        if not data or 'directory' not in data:
            return jsonify({"error": "Необходимо указать 'directory'"}), 400

        directory = data['directory']

        if not os.path.exists(directory) or not os.path.isdir(directory):
            return jsonify({"error": f"Директория не найдена: {directory}"}), 404

        # Находим все JSON файлы в директории
        json_files = [os.path.join(directory, f) for f in os.listdir(directory) 
                     if f.endswith('.json') and not f.endswith('_aligned.json')]

        if not json_files:
            return jsonify({"message": "В указанной директории не найдено JSON-файлов"}), 200

        processed_files = []
        errors = []

        for file_path in json_files:
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    file_data = json.load(f)

                if 'segments' in file_data and 'transcription' in file_data:
                    # Выравниваем сегменты с транскрипцией
                    aligned_segments = align_segments_with_transcription(
                        file_data['segments'], file_data['transcription']
                    )

                    # Обновляем файл данных
                    file_data['segments'] = aligned_segments
                    file_data['word_timestamps'] = get_word_timestamps(aligned_segments)

                    # Сохраняем обновленный файл
                    new_file_path = file_path.replace('.json', '_aligned.json')
                    with open(new_file_path, 'w', encoding='utf-8') as f:
                        json.dump(file_data, f, ensure_ascii=False, indent=4)

                    processed_files.append({
                        "original_file": file_path,
                        "aligned_file": new_file_path
                    })
                else:
                    errors.append({
                        "file": file_path,
                        "error": "Файл не содержит необходимых полей 'segments' и 'transcription'"
                    })
            except Exception as e:
                errors.append({
                    "file": file_path,
                    "error": str(e)
                })

        return jsonify({
            "success": True,
            "processed_files": processed_files,
            "errors": errors,
            "total_processed": len(processed_files),
            "total_errors": len(errors)
        })

    except Exception as e:
        logger.error(f"Ошибка при обработке файлов транскрипций: {str(e)}")
        return jsonify({"error": f"Ошибка при обработке файлов: {str(e)}"}), 500

@alignment_bp.route("/view_file", methods=["POST"])
def view_file():
    """Возвращает содержимое файла для просмотра"""
    try:
        data = request.json

        if not data or 'file_path' not in data:
            return jsonify({"error": "Необходимо указать 'file_path'"}), 400

        file_path = data['file_path']

        if not os.path.exists(file_path):
            return jsonify({"error": f"Файл не найден: {file_path}"}), 404

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                file_data = json.load(f)
                return jsonify(file_data)
        except json.JSONDecodeError:
            return jsonify({"error": "Некорректный формат JSON-файла"}), 400

    except Exception as e:
        logger.error(f"Ошибка при чтении файла: {str(e)}")
        return jsonify({"error": f"Ошибка при чтении файла: {str(e)}"}), 500

@alignment_bp.route("/alignment_page")
def alignment_page():
    """Страница для выравнивания сегментов"""
    return render_template('alignment.html')
