# Классификация планктона · ДЗ 3

Исследуем изображения из [National Data Science Bowl (2014–2015)](https://www.kaggle.com/competitions/datasciencebowl). На вход подаётся снимок изолированного объекта. На выходе — вероятности всех конкурсных классов, включая категории неопределённых объектов.

- [Команда и направления](docs/team.md)
- [Этапы, контракты и приёмка](project_plan.md)
- [Гипотезы и оценка](docs/research.md)
- [Работа с Git и ревью](CONTRIBUTING.md)
- [Данные и сторонние материалы](THIRD_PARTY.md)

## Старт

1. Клонировать репозиторий и создать виртуальное окружение через `python -m venv .venv`.
2. Войти на Kaggle и принять правила соревнования. Скачать `train.zip`, `test.zip` и образец отправки со [страницы данных](https://www.kaggle.com/competitions/datasciencebowl/data). Распаковать в `data/raw/`, сохраняя исходную структуру.
3. Взять свою задачу на доске и открыть ветку по инструкции в CONTRIBUTING.

Пакет обучения и интерфейс появятся в задачах реализации. Код проекта — [MIT](LICENSE).

## GitHub

[Доска проекта](https://github.com/users/alken1t15/projects/3) · [Задачи](https://github.com/alken1t15/comp-graph-plankton/issues)

Начните со своей карточки. У каждого направления есть самостоятельный старт с фикстурой,
заглушкой или чек-листом. Условия завершения описаны в задачах. После принятия приглашения
TL может назначить планового исполнителя через Assignees.

## Разработка на синтетических данных

Установить зависимости командой `python -m pip install -r requirements.txt`.
Затем выполнить `python scripts/make_fixture.py data/fixture` и `python -m unittest discover -s tests -v`.
Форматы обмена между модулями описаны в [контракте](docs/contracts.md).

[Порядок интеграции и состав отчёта](docs/integration.md) · [Черновик согласования с преподавателем](docs/teacher-draft.md)

### Проверка архивов Kaggle

До распаковки положить `train.zip` и `test.zip` в один каталог и выполнить
`python scripts/check_archives.py data/downloads`. Команда показывает количество JPEG
в каждом архиве и число папок классов в train. Проверка читает список файлов;
полный аудит изображений выполняется при построении манифеста.

### Проверка конкурсного CSV

`python scripts/check_submission.py data/downloads/sampleSubmission.csv artifacts/submission.csv`

Передать распакованный образец Kaggle и CSV с прогнозом. Проверка сверяет имена
изображений и столбцы, ищет дубликаты и проверяет распределение вероятностей.

### Базовый прогноз по частотам классов

После создания фикстуры выполнить:

```powershell
python -m scripts.prior_baseline data/fixture/manifest.csv data/fixture/sampleSubmission.csv artifacts/fixture/submission.csv
```

Команда оценивает частоты классов на train, печатает log loss на validation
и проверяет сохранённый CSV. На фикстуре ожидается log loss около 0.6931.
Сравнение моделей на реальных данных фиксируйте отдельно.

### Random Forest на таблице признаков

```powershell
python -m scripts.train_random_forest data/fixture/manifest.csv data/fixture/features.csv data/fixture/sampleSubmission.csv artifacts/forest
```

Команда сохраняет метрики validation, модель с порядком признаков и проверенный
конкурсный CSV. Для сравнения с прогнозом по частотам используйте один манифест.
Загружайте только сохранённые вами артефакты joblib.

### Прогон от JPEG до вероятностей

```powershell
python scripts/make_fixture.py data/fixture
python -m scripts.extract_features data/fixture/manifest.csv data/fixture/raw artifacts/image_features.csv
python -m scripts.train_random_forest data/fixture/manifest.csv artifacts/image_features.csv data/fixture/sampleSubmission.csv artifacts/image_forest
python -m scripts.predict_image artifacts/image_forest/random_forest.joblib data/fixture/raw/test/competition_001.jpg
```

Первая версия выделения использует порог по яркости для тёмного объекта на светлом фоне.
Порог и набор признаков предстоит проверить на настоящих данных. Пакетное извлечение
и одиночный прогноз используют одну функцию.

### Интерфейс

Выполните прогон «От JPEG до вероятностей» выше, затем запустите
`python -m streamlit run app.py`. Можно загрузить JPEG/PNG или открыть встроенный
синтетический пример. Для обученной на Kaggle модели перед запуском укажите путь
к её локальному файлу `random_forest.joblib` в переменной `PLANKTON_MODEL`.

### Полный прогон на данных Kaggle

Распакуйте архивы так, чтобы получились `data/raw/train/<класс>/<снимок>.jpg` и
`data/raw/test/<снимок>.jpg`. Распакуйте также `sampleSubmission.csv.zip`.

```powershell
python -m scripts.run_experiment data/raw data/downloads/sampleSubmission.csv artifacts/kaggle --archives data/downloads
```

Команда сохраняет манифест, признаки, сравнение моделей на validation, модель и CSV.
Точные совпадения декодированных серых изображений внутри размеченной части
попадают в одну выборку. Группы с конфликтующими метками исключаются и учитываются
в отчёте. Holdout резервируется отдельно. При отсутствии метаданных съёмки такая
схема не исключает сходство между соседними кадрами.

Чтобы открыть модель этого прогона в интерфейсе:

```powershell
$env:PLANKTON_MODEL = "artifacts/kaggle/forest/random_forest.joblib"
python -m streamlit run app.py
```

### Замер задержки прогноза

После полного прогона укажите модель и несколько конкурсных JPEG:

```bash
python -m scripts.benchmark_prediction artifacts/kaggle/forest/random_forest.joblib artifacts/performance/before.json data/raw/test/1.jpg data/raw/test/10.jpg data/raw/test/100.jpg
```

Скрипт каждый раз запускает новую сессию Streamlit через AppTest. Он измеряет
серверный путь от получения байтов загруженного JPEG до готовности таблицы
`st.dataframe`. В отчёте отдельно записаны время запуска сессии, первый прогноз
и 30 последовательных запросов. Для повторных запросов сохраняются сырые замеры,
p50 и p95 по этапам, а также число фактических загрузок модели. Для сравнения
до и после используйте ту же машину, модель и JPEG в том же порядке.

### Сравнение групп признаков и разбор ошибок

```powershell
python -m scripts.diagnose_model artifacts/kaggle/manifest.csv artifacts/kaggle/features.csv artifacts/kaggle/forest/random_forest.joblib artifacts/kaggle/diagnostics
```

Команда сравнивает форму, яркость с локальной текстурой и полный набор. Для
разведочного сравнения используется первый стратифицированный групповой fold
внутри train. Одинаковые строки признаков держатся вместе. Результат одного
fold используется для разведки. Отдельно сохраняется таблица ошибок уже
обученной модели на validation. Holdout не читается для оценки.

### Итоговая проверка зафиксированной модели

Порядок уточнения гипотез описан в [протоколе пар](docs/pair-protocol.md).
Для итоговой оценки сначала зафиксируйте SHA-256 выбранной модели. Затем передайте
записанный хеш в переменной `$frozenModelHash` вместе с тремя артефактами:

```powershell
python -m scripts.evaluate_holdout artifacts/kaggle/manifest.csv artifacts/kaggle/features.csv artifacts/kaggle/forest/random_forest.joblib $frozenModelHash artifacts/kaggle/holdout.json
```

Команда сохраняет log loss, accuracy, macro-F1 и SHA-256 файлов исходного прогона.

### Сравнение выделения объекта

```powershell
python -m scripts.compare_masks artifacts/kaggle/manifest.csv data/downloads/train.zip artifacts/kaggle/mask-comparison
```

Команда сравнивает текущий порог с порогом Отсу, который вычисляется отдельно для
каждого снимка. Обе модели используют одни изображения, пять признаков и один
внутренний fold из train. Сохраняются метрики, парный интервал для разницы log loss
и иллюстрации с наибольшим расхождением масок. Интервал оценивает неопределённость
на этом fold при зафиксированных обученных моделях.

[Результаты исследования и итоговая оценка](docs/results.md).

[Таблица 12 разведочных проверок и команды воспроизведения](docs/research-checks.md).

[Сценарий защиты и комплект материалов](docs/demo.md).

### Быстрый локальный интерфейс

Преобразуйте существующую модель и запустите приложение:

```powershell
python -m scripts.compact_forest artifacts/kaggle/forest/random_forest.joblib artifacts/kaggle/forest/random_forest.npz
python -m scripts.fast_app artifacts/kaggle/forest/random_forest.npz
```

Откройте http://127.0.0.1:8505 и выберите JPEG или PNG. Приложение показывает
изображение и вероятности всех классов. Компактный файл хранит те же деревья
и ненулевые вероятности листьев. Его можно также указать в `PLANKTON_MODEL`
для Streamlit или передать в `scripts.predict_image`.

### Кандидат со сглаживанием вероятностей

```powershell
python -m scripts.tune_smoothing artifacts/kaggle/manifest.csv artifacts/kaggle/features.csv artifacts/kaggle/forest/random_forest.joblib artifacts/kaggle/forest/random_forest.npz artifacts/kaggle/smoothing
python -m scripts.fast_app artifacts/kaggle/smoothing/random_forest_smoothed.npz --port 8506
```

Первая команда подбирает вес частот внутри train и сохраняет отдельный артефакт,
если log loss снижается на validation. Исходная модель остаётся доступной.

### Эксперимент с CNN

На машине с CUDA установите PyTorch. Для Windows и CUDA 12.8 использовалась команда:

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m scripts.train_cnn artifacts/kaggle/manifest.csv data/downloads/train.zip artifacts/kaggle/cnn
```

Обучение использует только классы и изображения из train. Контрольная метрика
считается на validation с усреднением вероятностей четырёх поворотов.
Лучшая версия записывается в `best.pt`. Для продолжения того же запуска
повторите команду с `--resume`. История метрик хранится в `history.json`.

Проверка отдельного кандидата на CPU:

```powershell
python -m pip install onnx onnxruntime
python -m scripts.cnn_onnx artifacts/kaggle/cnn/best.pt artifacts/kaggle/cnn/final.onnx
python -m scripts.fast_app artifacts/kaggle/cnn/final.onnx --port 8507
```

Сформировать конкурсный CSV выбранного CNN-чекпойнта:

```powershell
python -m scripts.export_cnn_submission artifacts/kaggle/cnn/best.pt data/downloads/test.zip data/downloads/sampleSubmission.csv artifacts/kaggle/cnn/submission.csv
```

Команда сохраняет порядок классов из образца Kaggle и проверяет готовый CSV.

Для проверки выбранного ONNX-файла на отложенных данных:

```powershell
python -m scripts.evaluate_cnn artifacts/kaggle/cnn/final.onnx artifacts/kaggle/manifest.csv data/downloads/train.zip
python -m scripts.evaluate_cnn artifacts/kaggle/cnn/final.onnx artifacts/kaggle/manifest.csv data/downloads/train.zip --split holdout
```

Сравнение четырёх и восьми преобразований с температурной калибровкой:

```powershell
python -m scripts.tune_cnn_inference artifacts/kaggle/cnn/final.onnx artifacts/kaggle/manifest.csv data/downloads/train.zip artifacts/kaggle/cnn/inference-tuning
```

Команда сохраняет две конфигурации ONNX, сохраняя исходный файл.
Температура подбирается на одной части validation и проверяется на другой.
Для запуска выбранного кандидата можно передать полученный ONNX в
`scripts.fast_app`.
