const language = document.getElementById("language");
const textInput = document.getElementById("textInput");
const charCount = document.getElementById("charCount");

const analyzeBtn = document.getElementById("analyzeBtn");
const demoBtn = document.getElementById("demoBtn");
const clearBtn = document.getElementById("clearBtn");

const apiStatus = document.getElementById("apiStatus");
const statusText = document.getElementById("statusText");

const resultPanel = document.getElementById("resultPanel");
const resultTitle = document.getElementById("resultTitle");
const resultBadge = document.getElementById("resultBadge");
const resultText = document.getElementById("resultText");
const resultMeta = document.getElementById("resultMeta");

const scoreBlock = document.getElementById("scoreBlock");
const probabilityValue = document.getElementById("probabilityValue");
const probabilityBar = document.getElementById("probabilityBar");
const thresholdValue = document.getElementById("thresholdValue");
const classValue = document.getElementById("classValue");

const disclaimer = document.getElementById("disclaimer");


function updateForm() {
    const length = textInput.value.length;

    charCount.textContent = `${length} / 10000`;
    analyzeBtn.disabled = textInput.value.trim().length === 0;
}


function hideResult() {
    resultPanel.classList.add("hidden");
}


function showMessage(title, message, meta = "") {
    resultPanel.classList.remove("hidden");
    scoreBlock.classList.add("hidden");
    disclaimer.classList.add("hidden");

    resultTitle.textContent = title;
    resultBadge.textContent = "Информация";
    resultText.textContent = message;
    resultMeta.textContent = meta;
}


async function checkHealth() {
    try {
        const response = await fetch("/health");

        if (!response.ok) {
            throw new Error("API unavailable");
        }

        const data = await response.json();

        apiStatus.classList.add("online");

        statusText.textContent = data.models_loaded
            ? "API подключён · модели загружены"
            : "API подключён · модели не загружены";

    } catch (error) {
        apiStatus.classList.remove("online");
        statusText.textContent = "API недоступен";
    }
}


async function analyzeText() {
    const text = textInput.value.trim();

    if (!text) {
        return;
    }

    analyzeBtn.disabled = true;
    analyzeBtn.textContent = "Отправка запроса...";

    hideResult();

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                language: language.value,
                text: text
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Ошибка запроса");
        }

        showMessage(
            "Классификация пока недоступна",
            data.message,
            `Язык: ${data.language.toUpperCase()} · Символов: ${data.characters}`
        );

        resultBadge.textContent = "Модель не подключена";

    } catch (error) {
        showMessage("Ошибка", error.message);
    } finally {
        analyzeBtn.textContent = "Проверить сообщение";
        updateForm();
    }
}


async function showDemo() {
    demoBtn.disabled = true;
    demoBtn.textContent = "Загрузка примера...";

    hideResult();

    try {
        const response = await fetch("/demo-result", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                language: language.value
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Ошибка запроса");
        }

        resultPanel.classList.remove("hidden");

        resultTitle.textContent = "Пример результата классификации";
        resultBadge.textContent = "Демонстрация";
        resultText.textContent = data.message;

        disclaimer.classList.remove("hidden");

        if (data.probability !== null) {
            scoreBlock.classList.remove("hidden");

            probabilityValue.textContent =
                `${(data.probability * 100).toFixed(1)}%`;

            probabilityBar.style.width =
                `${data.probability * 100}%`;

            thresholdValue.textContent =
                data.threshold.toFixed(6);

            classValue.textContent = data.class_label;

        } else {
            scoreBlock.classList.add("hidden");
        }

        resultMeta.textContent =
            `Язык: ${data.language.toUpperCase()} · Демонстрационные данные`;

    } catch (error) {
        showMessage("Ошибка", error.message);
    } finally {
        demoBtn.disabled = false;
        demoBtn.textContent = "Показать пример результата";
    }
}


function clearForm() {
    textInput.value = "";
    hideResult();
    updateForm();
}


textInput.addEventListener("input", updateForm);

analyzeBtn.addEventListener("click", analyzeText);
demoBtn.addEventListener("click", showDemo);
clearBtn.addEventListener("click", clearForm);


updateForm();
checkHealth();