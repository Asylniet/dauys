/**
 * Функции для работы с выравниванием сегментов и транскрипций
 */

// Функция для выравнивания сегментов с транскрипцией
async function alignSegments(segments, transcription) {
  try {
    const response = await fetch('/api/align_segments', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        segments: segments,
        transcription: transcription
      })
    });

    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.error || 'Ошибка при выравнивании сегментов');
    }

    return await response.json();
  } catch (error) {
    console.error('Ошибка при выравнивании сегментов:', error);
    throw error;
  }
}

// Функция для обработки файла транскрипции
async function processTranscriptionFile(filePath) {
  try {
    const response = await fetch('/api/process_transcription_file', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        file_path: filePath
      })
    });

    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.error || 'Ошибка при обработке файла транскрипции');
    }

    return await response.json();
  } catch (error) {
    console.error('Ошибка при обработке файла транскрипции:', error);
    throw error;
  }
}

// Функция для обработки всех файлов транскрипций в директории
async function processAllTranscriptions(directory) {
  try {
    const response = await fetch('/api/process_all_transcriptions', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        directory: directory
      })
    });

    if (!response.ok) {
      const errorData = await response.json();
      throw new Error(errorData.error || 'Ошибка при обработке файлов транскрипций');
    }

    return await response.json();
  } catch (error) {
    console.error('Ошибка при обработке файлов транскрипций:', error);
    throw error;
  }
}

// Функция для отображения выровненных сегментов
function displayAlignedSegments(containerId, alignedSegments) {
  const container = document.getElementById(containerId);
  if (!container) return;

  container.innerHTML = '';

  const segmentsTable = document.createElement('table');
  segmentsTable.className = 'table table-striped';

  // Создаем заголовок таблицы
  const thead = document.createElement('thead');
  thead.innerHTML = `
    <tr>
      <th>Начало</th>
      <th>Конец</th>
      <th>Текст</th>
    </tr>
  `;
  segmentsTable.appendChild(thead);

  // Создаем тело таблицы
  const tbody = document.createElement('tbody');

  alignedSegments.forEach(segment => {
    const row = document.createElement('tr');
    row.innerHTML = `
      <td>${segment.start.toFixed(2)}с</td>
      <td>${segment.end.toFixed(2)}с</td>
      <td>${segment.text}</td>
    `;
    tbody.appendChild(row);
  });

  segmentsTable.appendChild(tbody);
  container.appendChild(segmentsTable);
}

// Функция для отображения временных меток слов
function displayWordTimestamps(containerId, wordTimestamps) {
  const container = document.getElementById(containerId);
  if (!container) return;

  container.innerHTML = '';

  const wordsTable = document.createElement('table');
  wordsTable.className = 'table table-sm';

  // Создаем заголовок таблицы
  const thead = document.createElement('thead');
  thead.innerHTML = `
    <tr>
      <th>Слово</th>
      <th>Начало</th>
      <th>Конец</th>
    </tr>
  `;
  wordsTable.appendChild(thead);

  // Создаем тело таблицы
  const tbody = document.createElement('tbody');

  wordTimestamps.forEach(word => {
    const row = document.createElement('tr');
    row.innerHTML = `
      <td>${word.word}</td>
      <td>${word.start.toFixed(3)}с</td>
      <td>${word.end.toFixed(3)}с</td>
    `;
    tbody.appendChild(row);
  });

  wordsTable.appendChild(tbody);
  container.appendChild(wordsTable);
}
