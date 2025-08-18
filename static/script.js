// Получаем ссылки на элементы прогресса
const progressBar = document.getElementById("progressBar");
const progressValue = document.getElementById("progressValue");
const startTrainingButton = document.getElementById("startTraining");

if (startTrainingButton) {
startTrainingButton.addEventListener("click", async () => {
    try {
        // Начало обучения
        const response = await fetch("/fine_tune", { method: "POST" });
        const data = await response.json();

        if (data.error) {
            alert("Ошибка: " + data.error);
            return;
        } else {
            alert(data.message);
        }

        // Отображение индикатора прогресса
        if (progressBar) progressBar.style.display = "block";

        // Обновление прогресса
        const taskId = data.task_id;
        const interval = setInterval(async () => {
            try {
                const progressResponse = await fetch(`/fine_tune_progress?task_id=${taskId}`);
                const progressData = await progressResponse.json();

                if (progressData.error) {
                    console.error("Ошибка:", progressData.error);
                    clearInterval(interval);
                    if (progressBar) progressBar.style.display = "none";
                } else {
                    if (progressValue) progressValue.innerText = `${progressData.progress}%`;
                    if (progressBar && progressData.progress !== undefined) {
                        progressBar.style.width = `${progressData.progress}%`;
                    }

                    if (progressData.progress >= 100 || progressData.state === 'SUCCESS') {
                        clearInterval(interval);
                        setTimeout(() => {
                            if (progressBar) progressBar.style.display = "none";
                            alert("Обучение завершено успешно!");
                        }, 2000);
                    } else if (progressData.state === 'FAILURE') {
                        clearInterval(interval);
                        if (progressBar) progressBar.style.display = "none";
                        alert(`Ошибка в процессе обучения: ${progressData.error || 'Неизвестная ошибка'}`);
                    }
                }
            } catch (error) {
                console.error("Ошибка получения прогресса:", error);
                clearInterval(interval);
                if (progressBar) progressBar.style.display = "none";
            }
        }, 1000);
    } catch (error) {
        console.error("Ошибка запуска обучения:", error);
        alert("Произошла ошибка при запуске обучения. Проверьте консоль для деталей.");
    }
});
}
const modelSelect = document.getElementById("modelSelect");
const loadModelButton = document.getElementById("loadModel");

// Функция для отображения статуса загрузки
function setLoadingState(isLoading, element, originalText) {
    if (isLoading) {
        element.disabled = true;
        element.textContent = "Загрузка...";
        element.classList.add("loading");
    } else {
        element.disabled = false;
        element.textContent = originalText;
        element.classList.remove("loading");
    }
}

// Получение списка моделей с обработкой ошибок
async function loadModelList() {
    try {
        setLoadingState(true, modelSelect, "");

        const response = await fetch("/list_models");
        if (!response.ok) {
            throw new Error(`Ошибка сервера: ${response.status}`);
        }

        const data = await response.json();
        modelSelect.innerHTML = "";

        if (data.models && data.models.length > 0) {
            data.models.forEach(model => {
                const option = document.createElement("option");
                option.value = model;
                option.textContent = model;
                modelSelect.appendChild(option);
            });
            console.log("Загружены модели:", data.models);
        } else {
            const option = document.createElement("option");
            option.textContent = "Модели не найдены";
            option.disabled = true;
            modelSelect.appendChild(option);
            console.warn("Не найдены модели в списке");
        }
    } catch (error) {
        console.error("Ошибка получения списка моделей:", error);
        const option = document.createElement("option");
        option.textContent = "Ошибка загрузки моделей";
        option.disabled = true;
        modelSelect.appendChild(option);
    } finally {
        setLoadingState(false, modelSelect, "");
    }
}

// Загружаем список моделей при загрузке страницы
document.addEventListener('DOMContentLoaded', function() {
    console.log("Страница загружена, запрашиваем список моделей");
    // Даем небольшую задержку для полной инициализации страницы
    setTimeout(loadModelList, 500);
});

// Загрузка выбранной модели с улучшенной обработкой ошибок
loadModelButton.addEventListener("click", async () => {
    const selectedModel = modelSelect.value;
    if (!selectedModel) {
        alert("Пожалуйста, выберите модель");
        return;
    }

    const originalButtonText = loadModelButton.textContent;
    try {
        setLoadingState(true, loadModelButton, originalButtonText);

        const response = await fetch("/load_model", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_name: selectedModel })
        });

        if (!response.ok) {
            throw new Error(`Ошибка сервера: ${response.status}`);
        }

        const data = await response.json();
        alert(data.message || "Модель успешно загружена");
    } catch (error) {
        console.error("Ошибка загрузки модели:", error);
        alert(`Ошибка загрузки модели: ${error.message}`);
    } finally {
        setLoadingState(false, loadModelButton, originalButtonText);
    }
});
  /**
   * Автоматически изменяет высоту текстового поля в зависимости от содержимого
   * @param {HTMLElement} el - Элемент textarea для изменения размера
   * @param {number} minHeight - Минимальная высота в пикселях (по умолчанию 80)
   * @param {number} maxHeight - Максимальная высота в пикселях (0 для неограниченной)
   */
  function autoResize(el, minHeight = 80, maxHeight = 0) {
    if (!el || el.tagName !== 'TEXTAREA') return;

    // Сбрасываем высоту, чтобы корректно просчитать новую
    el.style.height = 'auto';

    // Получаем необходимую высоту для содержимого
    let newHeight = el.scrollHeight;

    // Применяем ограничения по высоте
    if (minHeight && newHeight < minHeight) newHeight = minHeight;
    if (maxHeight && newHeight > maxHeight) newHeight = maxHeight;

    // Устанавливаем высоту
    el.style.height = newHeight + 'px';

    // Если задана максимальная высота и контент больше - добавляем прокрутку
    if (maxHeight && el.scrollHeight > maxHeight) {
        el.style.overflowY = 'auto';
    } else {
        el.style.overflowY = 'hidden';
    }
  }