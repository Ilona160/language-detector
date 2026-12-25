/**
 * Визначник мови тексту (Char-level CNN у браузері через TensorFlow.js)
 */

let model = null;
let config = null;

// Українські назви мов для відображення у форматі "English (Англійська)"
const UK_LANGUAGE_NAMES = {
    ar: 'Арабська',
    bg: 'Болгарська',
    cs: 'Чеська',
    de: 'Німецька',
    el: 'Грецька',
    en: 'Англійська',
    es: 'Іспанська',
    fr: 'Французька',
    hi: 'Хінді',
    id: 'Індонезійська',
    it: 'Італійська',
    ja: 'Японська',
    ko: 'Корейська',
    nl: 'Нідерландська',
    pl: 'Польська',
    pt: 'Португальська',
    ro: 'Румунська',
    ru: 'Російська',
    sv: 'Шведська',
    sw: 'Суахілі',
    th: 'Тайська',
    tr: 'Турецька',
    uk: 'Українська',
    ur: 'Урду',
    vi: 'Вʼєтнамська',
    zh: 'Китайська'
};

// Тексти для кнопок швидких прикладів
const SAMPLE_TEXTS = {
    uk: 'Тихого вечора приємно прогулятися старими вуличками міста, слухаючи шелест листя та міркуючи про нові ідеї для проєктів.',
    en: 'In the quiet evening, I enjoy walking alone through the streets of the old town, watching the warm lights reflect on the stone walls.',
    fr: 'Par une soirée paisible, j’aime me promener seul dans les ruelles de la vieille ville et observer les lumières chaudes sur les murs de pierre.',
    de: 'An einem ruhigen Abend gehe ich gerne alleine durch die Straßen der Altstadt und beobachte, wie sich die warmen Lichter an den Steinmauern spiegeln.',
    pl: 'W spokojny wieczór lubię spacerować samotnie uliczkami starego miasta i patrzeć, jak ciepłe światła odbijają się od kamiennych murów.',
    ar: 'في المساء الهادئ، أحب المشي بمفردي في شوارع المدينة القديمة. تتلألأ الأضواء الدافئة على الجدران الحجرية وتعكس جمال التاريخ العريق.',
    ja: '静かな夜には、旧市街の通りを一人で歩くのが好きです。石壁に反射する暖かい光を眺めながら、新しいアイデアに思いを巡らせます。'
};

const statusBanner = document.getElementById('status-banner');
const textInput = document.getElementById('text-input');
const charCounter = document.getElementById('char-counter');
const detectBtn = document.getElementById('detect-btn');
const clearBtn = document.getElementById('clear-btn');
const fileInput = document.getElementById('file-input');
const errorBox = document.getElementById('error-box');
const resultSection = document.getElementById('result-section');
const topLangName = document.getElementById('top-lang-name');
const topLangBadge = document.getElementById('top-lang-badge');
const top3List = document.getElementById('top3-list');
const footerAccuracy = document.getElementById('footer-accuracy');

async function init() {
    try {
        // 1. Завантажуємо словник символів та конфігурацію моделі
        const configResponse = await fetch('model/language_info.json');
        if (!configResponse.ok) {
            throw new Error(`Не вдалося завантажити language_info.json (${configResponse.status})`);
        }
        config = await configResponse.json();

        // 2. Завантажуємо сконвертовану модель TensorFlow.js (SavedModel -> GraphModel)
        model = await tf.loadGraphModel('model/model.json');

        // Прогріваємо модель порожнім тензором (tf.tidy сам очистить пам'ять)
        tf.tidy(() => {
            const dummyInput = tf.zeros([1, config.max_sequence_length], 'float32');
            model.predict(dummyInput);
        });

        const numLanguages = config.languages.length;
        const maxLen = config.max_sequence_length;

        if (typeof config.test_accuracy === 'number') {
            footerAccuracy.textContent = ` • Test Accuracy: ${(config.test_accuracy * 100).toFixed(2)}%`;
        }

        statusBanner.textContent = `Модель готова до роботи (${numLanguages} мов, довжина вікна: ${maxLen} симв.)`;
        statusBanner.className = 'status-banner ready';
        detectBtn.disabled = false;
        updateCharCounter();
    } catch (err) {
        console.error(err);
        statusBanner.textContent = `Помилка завантаження моделі: ${err.message}. Перевірте запуск через локальний сервер або GitHub Pages.`;
        statusBanner.className = 'status-banner error';
    }
}

/**
 * Перетворює текст на індекси так само, як Keras Tokenizer під час навчання:
 * нижній регістр, невідомі символи пропускаються, padding/truncating = 'post'
 */
function preprocessText(rawText) {
    const maxLen = config.max_sequence_length;
    const sequence = new Float32Array(maxLen);
    let length = 0;

    for (const ch of rawText.toLowerCase()) {
        const idx = config.char_to_idx[ch];
        if (idx === undefined) continue;
        sequence[length++] = idx;
        if (length === maxLen) break;
    }

    return sequence;
}

function formatLanguageLabel(code) {
    const enName = (config.language_names && config.language_names[code]) || code.toUpperCase();
    const ukName = UK_LANGUAGE_NAMES[code];
    return ukName ? `${enName} (${ukName})` : enName;
}

async function detectLanguage() {
    const text = textInput.value.trim();
    if (!text) {
        showError('Будь ласка, введіть текст для визначення мови.');
        return;
    }

    hideError();

    // Виконуємо інференс із автоматичним очищенням тензорів у пам'яті GPU/CPU
    const probabilities = tf.tidy(() => {
        const seq = preprocessText(text);
        const inputTensor = tf.tensor2d(seq, [1, config.max_sequence_length], 'float32');
        const outputTensor = model.predict(inputTensor);
        return Array.from(outputTensor.dataSync());
    });

    // Формуємо та сортуємо список мов за спаданням ймовірності
    const predictions = probabilities.map((prob, index) => {
        const code = config.languages[index];
        return {
            code,
            label: formatLanguageLabel(code),
            probability: prob
        };
    }).sort((a, b) => b.probability - a.probability);

    renderResults(predictions);
}

function renderResults(predictions) {
    const top1 = predictions[0];
    const top3 = predictions.slice(0, 3);

    topLangName.textContent = top1.label;
    topLangBadge.textContent = `${(top1.probability * 100).toFixed(2)}%`;

    top3List.innerHTML = top3
        .map(item => `<li>${item.label} ${(item.probability * 100).toFixed(2)}%</li>`)
        .join('');

    resultSection.hidden = false;
}

function updateCharCounter() {
    const maxLen = config ? config.max_sequence_length : 280;
    const currentLen = textInput.value.length;
    charCounter.textContent = `${currentLen} / ${maxLen} симв.`;
}

function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
}

function hideError() {
    errorBox.hidden = true;
}

// Обробники подій
detectBtn.addEventListener('click', detectLanguage);

clearBtn.addEventListener('click', () => {
    textInput.value = '';
    resultSection.hidden = true;
    hideError();
    updateCharCounter();
    textInput.focus();
});

textInput.addEventListener('input', updateCharCounter);

textInput.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && event.ctrlKey && !detectBtn.disabled) {
        detectLanguage();
    }
});

// Кнопки швидких прикладів: вставляють текст і одразу визначають мову
document.getElementById('examples-container').addEventListener('click', (event) => {
    const btn = event.target.closest('.chip-btn');
    if (!btn) return;

    const lang = btn.dataset.lang;
    if (SAMPLE_TEXTS[lang]) {
        textInput.value = SAMPLE_TEXTS[lang];
        updateCharCounter();
        if (!detectBtn.disabled) {
            detectLanguage();
        }
    }
});

// Завантаження текстового файлу (.txt)
fileInput.addEventListener('change', (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = (e) => {
        textInput.value = e.target.result;
        updateCharCounter();
        if (!detectBtn.disabled) {
            detectLanguage();
        }
    };
    reader.readAsText(file, 'UTF-8');
    fileInput.value = '';
});

document.addEventListener('DOMContentLoaded', init);
