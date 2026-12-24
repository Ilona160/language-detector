# Визначник мови тексту (Char-level CNN + TensorFlow.js)

Вебзастосунок для автоматичного розпізнавання мови тексту у реальному часі безпосередньо у браузері за допомогою нейронної мережі, сконвертованої у формат TensorFlow.js.

**Демо на GitHub Pages:** https://ilona160.github.io/language-detector/web/

## Основні характеристики
- **Датасет:** `unklefedor/language-identification` (26 мов, збалансована вибірка).
- **Архітектура:** Символьна згорткова мережа (`Embedding` → `Conv1D` → `GlobalMaxPooling1D` → `Dense` + `Dropout` → `Dense Softmax`), 482 780 параметрів (~1.84 МБ).
- **Якість на тестовій вибірці:** Test Accuracy — **97.81%**, Test Loss — **0.0920**.
- **Довжина вхідного вікна:** 280 символів (95-й перцентиль довжини текстів у датасеті).

## Структура проєкту
- `notebooks/01_data_exploration.ipynb` — завантаження даних та розвідувальний аналіз (EDA).
- `notebooks/02_model_training.ipynb` — токенізація символів, побудова, навчання та оцінка моделі.
- `notebooks/03_model_conversion.ipynb` — експорт у `SavedModel` та конвертація у формат TensorFlow.js (`GraphModel`).
- `web/` — клієнтський вебзастосунок (`index.html`, `css/style.css`, `js/app.js`, `model/`).
