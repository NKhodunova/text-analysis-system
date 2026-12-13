const language = document.getElementById("language");
const textInput = document.getElementById("textInput");
const charCount = document.getElementById("charCount");
const analyzeBtn = document.getElementById("analyzeBtn");
const clearBtn = document.getElementById("clearBtn");
const apiStatus = document.getElementById("apiStatus");
const statusText = document.getElementById("statusText");
const resultPanel = document.getElementById("resultPanel");
const resultTitle = document.getElementById("resultTitle");
const resultBadge = document.getElementById("resultBadge");
const resultText = document.getElementById("resultText");
const resultMeta = document.getElementById("resultMeta");
const scoreBlock = document.getElementById("scoreBlock");
const scoreValue = document.getElementById("scoreValue");
const thresholdValue = document.getElementById("thresholdValue");
const classValue = document.getElementById("classValue");
const disclaimer = document.getElementById("disclaimer");
const requestDetails = document.getElementById("requestDetails");
const processingValue = document.getElementById("processingValue");
const modelValue = document.getElementById("modelValue");
const textFeatures = document.getElementById("textFeatures");
const featuresNote = document.getElementById("featuresNote");
const modelMetrics = document.getElementById("modelMetrics");
const metricsContent = document.getElementById("metricsContent");
const metricsStatus = document.getElementById("metricsStatus");
const metricsSource = document.getElementById("metricsSource");
let requestId = 0;

const featureElements = {
    text_length: "textLength",
    word_count: "wordCount",
    avg_word_length: "avgWordLength",
    exclamation_count: "exclamationCount",
    question_count: "questionCount",
    digit_count: "digitCount",
    uppercase_count: "uppercaseCount",
    emoji_count: "emojiCount",
};


function updateForm() {
    charCount.textContent = `${textInput.value.length} / 10000`;
    analyzeBtn.disabled = textInput.value.trim().length === 0;
}


function showMessage(title, message) {
    resultPanel.classList.remove("hidden");
    scoreBlock.classList.add("hidden");
    disclaimer.classList.add("hidden");
    requestDetails.classList.add("hidden");
    textFeatures.classList.add("hidden");
    modelMetrics.classList.add("hidden");
    metricsStatus.classList.add("hidden");
    resultTitle.textContent = title;
    resultBadge.textContent = "Информация";
    resultText.textContent = message;
    resultMeta.textContent = "";
}


function showPrediction(data) {
    resultPanel.classList.remove("hidden");
    scoreBlock.classList.remove("hidden");
    disclaimer.classList.remove("hidden");
    requestDetails.classList.remove("hidden");
    textFeatures.classList.remove("hidden");
    textFeatures.open = false;
    modelMetrics.classList.remove("hidden");
    modelMetrics.open = false;
    metricsContent.classList.add("hidden");
    metricsStatus.classList.remove("hidden");
    metricsStatus.textContent = "Загрузка метрик Validation...";

    resultTitle.textContent = "Результат классификации";
    resultBadge.textContent = `Категория ${data.predicted_class}`;
    resultText.textContent = data.predicted_class === 1
        ? "Модель отнесла текст к категории «пресуицидальные сигналы» (класс 1)."
        : "Модель не отнесла текст к категории «пресуицидальные сигналы» (класс 0).";
    const featureSources = {
        redis: "Redis",
        postgres: "PostgreSQL",
        computed: "локальный расчёт",
        prediction_cache: "кэш готового ответа",
    };
    const source = featureSources[data.feature_source];
    resultMeta.textContent =
        `Язык: ${data.language.toUpperCase()} · Символов в запросе: ${data.characters}`
        + (source ? ` · Признаки: ${source}` : "");
    scoreValue.textContent = Number(data.score).toFixed(6);
    thresholdValue.textContent = Number(data.threshold).toFixed(6);
    classValue.textContent = data.class_label;
    processingValue.textContent = `${Number(data.processing_ms).toFixed(1)} мс`;
    modelValue.textContent = data.model;
    featuresNote.textContent = data.language === "ru"
        ? "Восемь числовых признаков используются русской SVM; здесь показаны значения до масштабирования."
        : "Описательные характеристики текста. Английская XLM-RoBERTa не получает эти числовые признаки на вход.";
    for (const [name, id] of Object.entries(featureElements)) {
        const value = data.features[name];
        document.getElementById(id).textContent = name === "avg_word_length"
            ? Number(value).toFixed(2) : String(value);
    }
}


async function showValidationMetrics(selectedLanguage, currentRequest) {
    try {
        const response = await fetch(`/model-metrics/${selectedLanguage}`);
        if (!response.ok) throw new Error("Файл метрик недоступен");
        const metrics = await response.json();
        if (currentRequest !== requestId) return;

        for (const [key, id] of Object.entries({
            recall: "recallValue", fpr: "fprValue",
            precision: "precisionValue", f1: "f1Value",
        })) {
            if (!Number.isFinite(metrics[key])) throw new Error("Некорректные метрики");
            document.getElementById(id).textContent = `${(metrics[key] * 100).toFixed(2)} %`;
        }
        metricsSource.textContent =
            `Источник: ${metrics.source} · Validation. RU и EN — разные корпуса с разной разметкой.`;
        metricsContent.classList.remove("hidden");
        metricsStatus.classList.add("hidden");
    } catch (error) {
        if (currentRequest !== requestId) return;
        metricsStatus.textContent = `Метрики Validation недоступны: ${error.message}`;
    }
}


async function checkHealth() {
    try {
        const response = await fetch("/health");
        if (!response.ok) throw new Error("API недоступен");
        const data = await response.json();
        apiStatus.classList.add("online");
        statusText.textContent = data.models_loaded
            ? "API подключён · модели загружены"
            : "API подключён · модели загружаются по запросу";
    } catch (error) {
        apiStatus.classList.remove("online");
        statusText.textContent = "API недоступен";
    }
}


async function analyzeText() {
    const text = textInput.value.trim();
    if (!text) return;
    const selectedLanguage = language.value;
    const currentRequest = ++requestId;

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Выполняется классификация...";
    resultPanel.classList.add("hidden");

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ language: selectedLanguage, text }),
        });
        const data = await response.json();
        if (currentRequest !== requestId) return;

        if (!response.ok) {
            throw new Error(typeof data.detail === "string" ? data.detail : "Ошибка запроса");
        }
        if (data.status !== "ok" || !Number.isFinite(data.score)
            || !Number.isFinite(data.threshold) || !Number.isFinite(data.processing_ms)
            || !data.features) {
            throw new Error("API вернул неполный результат классификации");
        }

        showPrediction(data);
        showValidationMetrics(selectedLanguage, currentRequest);
        checkHealth();
    } catch (error) {
        if (currentRequest === requestId) showMessage("Ошибка", error.message);
    } finally {
        analyzeBtn.textContent = "Проверить сообщение";
        updateForm();
    }
}


function clearForm() {
    requestId += 1;
    textInput.value = "";
    resultPanel.classList.add("hidden");
    updateForm();
}


textInput.addEventListener("input", updateForm);
language.addEventListener("change", () => {
    requestId += 1;
    resultPanel.classList.add("hidden");
});
analyzeBtn.addEventListener("click", analyzeText);
clearBtn.addEventListener("click", clearForm);

updateForm();
checkHealth();
