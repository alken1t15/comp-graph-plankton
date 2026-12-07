# Классификация планктона · ДЗ 3

Исследуем изображения из [National Data Science Bowl (2014–2015)](https://www.kaggle.com/competitions/datasciencebowl). На вход подаётся снимок изолированного объекта. На выходе — вероятности всех конкурсных классов, включая категории неопределённых объектов.

- [Команда и направления](docs/team.md)
- [Этапы, контракты и приёмка](project_plan.md)
- [15 гипотез](docs/research.md) и [результаты проверок](docs/research-checks.md)
- [Работа с Git и ревью](CONTRIBUTING.md)
- [Данные и сторонние материалы](THIRD_PARTY.md)

## Старт

1. Клонировать репозиторий и создать виртуальное окружение через `python -m venv .venv`.
2. Войти на Kaggle и принять правила соревнования. Скачать `train.zip`, `test.zip` и образец отправки со [страницы данных](https://www.kaggle.com/competitions/datasciencebowl/data). Распаковать в `data/raw/`, сохраняя исходную структуру.
3. Взять свою задачу на доске и открыть ветку по инструкции в CONTRIBUTING.

Код проекта распространяется по лицензии [MIT](LICENSE).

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

[Таблица 15 разведочных проверок и команды воспроизведения](docs/research-checks.md).

[Сценарий защиты и комплект материалов](docs/demo.md).

### Быстрый локальный интерфейс

Для сборки интерфейса нужны Node.js 20 или 22 и npm. Выполните один раз
из корня проекта.

```powershell
Push-Location web
npm ci
npm run build
Pop-Location
```

Для демонстрации запустите пространственную CNN в ONNX на CPU.

```powershell
python -m pip install onnxruntime
python -m scripts.fast_app artifacts/kaggle/cnn-spatial-112/averaged.onnx --port 8507
```

Откройте [локальную страницу](http://127.0.0.1:8507). Загрузите или
перетащите JPEG/PNG. Если в `data/downloads/test.zip` есть снимок-пример,
доступна кнопка «Попробовать пример». Интерфейс показывает пять первых
классов и полное распределение с поиском.

Если нужен артефакт модели, экспортируйте `averaged.pt` из предыдущего
эксперимента. Для экспорта потребуются PyTorch и `onnx`. Отчёт сохраняйте
в `averaged-validation.json` рядом с моделью. Сервис сверяет SHA-256
перед показом метрик.

```powershell
python -m scripts.cnn_onnx artifacts/kaggle/cnn-spatial-112/averaged.pt artifacts/kaggle/cnn-spatial-112/averaged.onnx
python -m scripts.evaluate_cnn artifacts/kaggle/cnn-spatial-112/averaged.onnx artifacts/kaggle/manifest.csv data/downloads/train.zip | Set-Content -Encoding utf8 artifacts/kaggle/cnn-spatial-112/averaged-validation.json
```

Ту же страницу можно запустить с компактным Random Forest.

```powershell
python -m scripts.compact_forest artifacts/kaggle/forest/random_forest.joblib artifacts/kaggle/forest/random_forest.npz
python -m scripts.fast_app artifacts/kaggle/forest/random_forest.npz
```

Компактный файл можно также указать в `PLANKTON_MODEL` для Streamlit
или передать в `scripts.predict_image`.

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

### Дообучение CNN для Kaggle

Продолжайте исходный запуск в копии каталога с чекпойнтами. Для эксперимента
с псевдоразметкой создайте отдельный каталог. В обучение попадают только
конкурсные изображения. Для тестовых снимков с максимальной вероятностью
от 0,85 модель учится на полном распределении вероятностей исходного CNN.
Контрольные метки берутся из прежнего разбиения validation.

```powershell
python -m scripts.train_cnn artifacts/kaggle/manifest.csv data/downloads/train.zip artifacts/kaggle/cnn-target-060 --resume --target 0.6
python -m scripts.train_cnn artifacts/kaggle/manifest.csv data/downloads/train.zip artifacts/kaggle/cnn-target-060-pseudo --epochs 12 --target 0.6 --initialize-from artifacts/kaggle/cnn-target-060/best.pt --pseudo-archive data/downloads/test.zip --pseudo-predictions artifacts/kaggle/cnn/inference-tuning/submission-8-calibrated.csv
python -m scripts.compare_cnn_checkpoints artifacts/kaggle/manifest.csv data/downloads/train.zip artifacts/kaggle/cnn/best.pt artifacts/kaggle/cnn-target-060-pseudo/best.pt
```

Для первой команды скопируйте `checkpoint.pt`, `best.pt` и `history.json`
из исходного запуска в `artifacts/kaggle/cnn-target-060`. Сравнение подбирает
температуру и вес ансамбля на 2 250 снимках, а результат считает на других
2 295. Для конкурсного экспорта передайте выбранные значения через
`--views` и `--temperature`. Для ансамбля также укажите второй чекпойнт,
его температуру, число преобразований и вес через `--blend-checkpoint`,
`--blend-temperature`, `--blend-views` и `--blend-weight`.

Для нового раунда псевдоразметки передайте прогнозы более сильной модели
через `--pseudo-predictions`. Параметр `--image-size 112` увеличивает
разрешение входа с 80×80 до 112×112. Размер записывается в чекпойнт и
используется автоматически при сравнении, оценке и экспорте.
Сравнение проверяет до 32 преобразований, включая изменение масштаба.
Чтобы оценить выбранную конфигурацию на holdout, передайте её `.pt` в
`scripts.evaluate_cnn` с `--split holdout` и параметрами экспорта.

Команды ниже воспроизводят обучение, оценку и экспорт ансамбля 80×80
и 112×112. [Результаты ансамбля](docs/results.md#ансамбль-cnn-с-двумя-разрешениями)

```powershell
$root = 'artifacts/kaggle'
python -m scripts.train_cnn "$root/manifest.csv" data/downloads/train.zip "$root/cnn-pseudo-112" --epochs 6 --target 0.6 --image-size 112 --initialize-from "$root/cnn-target-060-pseudo/best.pt" --pseudo-archive data/downloads/test.zip --pseudo-predictions "$root/cnn-target-060-pseudo/submission.csv"
$settings = @('--views','32','--temperature','1.003792292319027','--blend-checkpoint',"$root/cnn-target-060-pseudo/best.pt",'--blend-views','32','--blend-temperature','0.9868457119944493','--blend-weight','0.3498313504937558')
python -m scripts.evaluate_cnn "$root/cnn-pseudo-112/best.pt" "$root/manifest.csv" data/downloads/train.zip --split holdout @settings
python -m scripts.export_cnn_submission "$root/cnn-pseudo-112/best.pt" data/downloads/test.zip data/downloads/sampleSubmission.csv "$root/cnn-pseudo-112/submission.csv" --batch-size 256 @settings
python -m zipfile -c "$root/cnn-pseudo-112/submission-ensemble-80-112.zip" "$root/cnn-pseudo-112/submission.csv"
```

Для конкурсного дообучения используйте отдельную копию манифеста,
в которой строки `holdout` перенесены в `train`. Validation оставьте
в прежнем составе. Команда `scripts.blend_submissions` смешивает
проверенные CSV с уже рассчитанными вероятностями и проверяет итог
по образцу Kaggle.

```powershell
python -m scripts.train_cnn "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-pseudo-112-refit" --epochs 6 --target 0.6 --image-size 112 --initialize-from "$root/cnn-pseudo-112/best.pt" --pseudo-archive data/downloads/test.zip --pseudo-predictions "$root/cnn-pseudo-112/submission.csv"
python -m scripts.export_cnn_submission "$root/cnn-pseudo-112-refit/best.pt" data/downloads/test.zip data/downloads/sampleSubmission.csv "$root/cnn-pseudo-112-refit/candidate.csv" --batch-size 256 --views 32 --temperature 1.000326336529009
python -m scripts.blend_submissions data/downloads/sampleSubmission.csv "$root/cnn-pseudo-112/submission.csv" "$root/cnn-pseudo-112-refit/candidate.csv" "$root/cnn-pseudo-112-refit/submission.csv" --weight 0.8154661143594216
```

Для версии с моделью 128×128 используйте предыдущий конкурсный ансамбль
как источник псевдоразметки и как второй компонент при смешивании.

```powershell
python -m scripts.train_cnn "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-pseudo-128-refit" --epochs 7 --target 0.6 --image-size 128 --seed 137 --initialize-from "$root/cnn-pseudo-112-refit/best.pt" --pseudo-archive data/downloads/test.zip --pseudo-predictions "$root/cnn-pseudo-112-refit/submission.csv"
python -m scripts.export_cnn_submission "$root/cnn-pseudo-128-refit/best.pt" data/downloads/test.zip data/downloads/sampleSubmission.csv "$root/cnn-pseudo-128-refit/candidate.csv" --batch-size 256 --views 32 --temperature 1.0064155547612723
python -m scripts.blend_submissions data/downloads/sampleSubmission.csv "$root/cnn-pseudo-112-refit/submission.csv" "$root/cnn-pseudo-128-refit/candidate.csv" "$root/cnn-pseudo-128-refit/submission.csv" --weight 0.4594836958637028
```

Для нового дообучения используйте прогнозы ансамбля с моделью 128×128.
Опция `--ema-buffers` усредняет статистики BatchNorm вместе с весами.

```powershell
python -m scripts.train_cnn "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-ema-112" --epochs 7 --target 0.6 --image-size 112 --seed 183 --learning-rate 0.00022 --ema-buffers --pseudo-weight 0.5 --pseudo-threshold 0.65 --initialize-from "$root/cnn-pseudo-128-refit/best.pt" --pseudo-archive data/downloads/test.zip --pseudo-predictions "$root/cnn-pseudo-128-refit/submission.csv"
python -m scripts.evaluate_cnn_ensemble "$root/manifest.csv" data/downloads/train.zip "$root/cnn-ema-112/baseline.json" --candidate "$root/cnn-ema-112/best.pt"
```

Файл `baseline.json` содержит список компонентов с полями `checkpoint`,
`views`, `temperature` и `weight`. Веса ансамбля с моделью 128×128
составляют 0,0348934291, 0,0648501447, 0,4407727303 и 0,4594836959
для `cnn-target-060-pseudo`, `cnn-pseudo-112`, `cnn-pseudo-112-refit`
и `cnn-pseudo-128-refit` соответственно. Все четыре компонента используют
32 преобразования и температуры из предыдущих команд экспорта.

В последнем сравнении выбран вес 1 для нового чекпойнта. Поэтому конкурсный
CSV рассчитывается одним запуском экспорта.

```powershell
python -m scripts.export_cnn_submission "$root/cnn-ema-112/best.pt" data/downloads/test.zip data/downloads/sampleSubmission.csv "$root/cnn-ema-112/submission.csv" --batch-size 256 --views 48 --temperature 1.0150890511679345
python -m zipfile -c "$root/cnn-ema-112/submission-ema-48.zip" "$root/cnn-ema-112/submission.csv"
```

Для эксперимента с пространственными признаками используйте
`--spatial-pool`. К глобальным признакам добавляются признаки сетки
2×2. При загрузке весов обычного чекпойнта новые входы классификатора
инициализируются нулями. Экспорт CSV и ONNX считывает архитектуру
из чекпойнта.

```powershell
python -m scripts.train_cnn "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-spatial-112" --epochs 8 --target 0.6 --image-size 112 --seed 321 --learning-rate 0.00026 --ema-buffers --spatial-pool --pseudo-weight 0.5 --pseudo-threshold 0.65 --initialize-from "$root/cnn-ema-112/best.pt" --pseudo-archive data/downloads/test.zip --pseudo-predictions "$root/cnn-ema-112/submission.csv"
python -m scripts.evaluate_cnn_ensemble "$root/manifest.csv" data/downloads/train.zip "$root/cnn-spatial-112/baseline.json" --candidate "$root/cnn-spatial-112/best.pt"
```

Для этого сравнения `baseline.json` содержит один чекпойнт
`artifacts/kaggle/cnn-ema-112/best.pt` с весом 1, 48 преобразованиями
и температурой 1,0150890511679345.

Итоговый вариант усредняет веса EMA второй и восьмой эпох.

```powershell
python -m scripts.average_cnn_checkpoints "$root/cnn-spatial-112/best.pt" "$root/cnn-spatial-112/checkpoint.pt" "$root/cnn-spatial-112/averaged.pt"
python -m scripts.evaluate_cnn_ensemble "$root/manifest.csv" data/downloads/train.zip "$root/cnn-spatial-112/spatial-baseline.json" --candidate "$root/cnn-spatial-112/averaged.pt"
python -m scripts.export_cnn_submission "$root/cnn-spatial-112/averaged.pt" data/downloads/test.zip data/downloads/sampleSubmission.csv "$root/cnn-spatial-112/submission.csv" --batch-size 256 --views 48 --temperature 1.0243071162457391
python -m zipfile -c "$root/cnn-spatial-112/submission-spatial-averaged-48.zip" "$root/cnn-spatial-112/submission.csv"
```

Для второго сравнения файл `spatial-baseline.json` содержит чекпойнт
`artifacts/kaggle/cnn-spatial-112/best.pt` с весом 1, 48 преобразованиями
и температурой 1,0221902567464802.

В следующем эксперименте модель с пространственными признаками
дообучается при разрешении 128×128 на псевдоразметке варианта
`submission-spatial-averaged-48.zip`. Повторяйте `--candidate`, чтобы
сравнить несколько чекпойнтов на одной калибровочной выборке.

```powershell
python -m scripts.train_cnn "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-spatial-128" --epochs 8 --target 0.6 --image-size 128 --seed 521 --learning-rate 0.00022 --ema-buffers --spatial-pool --pseudo-weight 0.65 --pseudo-threshold 0.55 --initialize-from "$root/cnn-spatial-112/averaged.pt" --pseudo-archive data/downloads/test.zip --pseudo-predictions "$root/cnn-spatial-112/submission.csv"
python -m scripts.average_cnn_checkpoints "$root/cnn-spatial-128/best.pt" "$root/cnn-spatial-128/checkpoint.pt" "$root/cnn-spatial-128/averaged.pt"
python -m scripts.evaluate_cnn_ensemble "$root/manifest.csv" data/downloads/train.zip "$root/cnn-spatial-128/baseline.json" --candidate "$root/cnn-spatial-128/best.pt" --candidate "$root/cnn-spatial-128/averaged.pt" --candidate "$root/cnn-spatial-112/averaged.pt"
```

Файл `baseline.json` для этого сравнения содержит чекпойнт
`artifacts/kaggle/cnn-spatial-112/averaged.pt` с весом 1,
48 преобразованиями и температурой 1,0243071162457391.

Для выбранной смеси выгрузите прогнозы модели 128×128 и объедините их
с сохранённым CSV модели 112×112.

```powershell
python -m scripts.export_cnn_submission "$root/cnn-spatial-128/best.pt" data/downloads/test.zip data/downloads/sampleSubmission.csv "$root/cnn-spatial-128/candidate.csv" --batch-size 256 --views 64 --temperature 1.0131898819653564
python -m scripts.blend_submissions data/downloads/sampleSubmission.csv "$root/cnn-spatial-112/submission.csv" "$root/cnn-spatial-128/candidate.csv" "$root/cnn-spatial-128/submission.csv" --weight 0.6773734002837225
python -m zipfile -c "$root/cnn-spatial-128/submission-spatial-optimized.zip" "$root/cnn-spatial-128/submission.csv"
```

Флаг `--robust-augmentation` добавляет к обучающим преобразованиям
γ-коррекцию, растяжение по одному направлению и более широкий диапазон
сдвигов. Эти преобразования изучены в проверках 13–15.
[Результаты проверок](docs/research-checks.md#устойчивость-пространственной-cnn)

```powershell
python -m scripts.train_cnn "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-robust-112" --epochs 8 --target 0.6 --image-size 112 --seed 717 --learning-rate 0.00022 --ema-buffers --spatial-pool --robust-augmentation --pseudo-weight 0.65 --pseudo-threshold 0.55 --initialize-from "$root/cnn-spatial-128/best.pt" --pseudo-archive data/downloads/test.zip --pseudo-predictions "$root/cnn-spatial-128/submission.csv"
python -m scripts.evaluate_cnn_ensemble "$root/manifest.csv" data/downloads/train.zip "$root/cnn-robust-112/baseline.json" --candidate "$root/cnn-robust-112/best.pt"
```

Для нового сравнения `baseline.json` содержит два компонента предыдущего
ансамбля. У модели 112×112 вес 0,3226265997162775, температура
1,0243071162457391 и 48 преобразований. У модели 128×128 вес
0,6773734002837225, температура 1,0131898819653564 и 64 преобразования.

Флаг `--class-balance 0.2` увеличивает вклад редких размеченных классов
в функцию потерь. Вес примера пропорционален обратной частоте класса
в степени 0,2. Псевдоразметка использует собственный коэффициент.
Скрипт сравнения дополнительно рассчитывает log loss для классов с частотой
в train не выше медианы.

```powershell
python -m scripts.train_cnn "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-class-balanced-128" --epochs 8 --target 0.6 --image-size 128 --seed 907 --learning-rate 0.00018 --ema-buffers --spatial-pool --class-balance 0.2 --pseudo-weight 0.45 --pseudo-threshold 0.65 --initialize-from "$root/cnn-spatial-128/best.pt" --pseudo-archive data/downloads/test.zip --pseudo-predictions "$root/cnn-robust-112/submission.csv"
python -m scripts.evaluate_cnn_ensemble "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-robust-112/baseline.json" --candidate "$root/cnn-class-balanced-128/best.pt"
```

Для выбранной конфигурации усредните веса и объедините её прогнозы
с сохранённым CSV ансамбля 112×112 и 128×128.

```powershell
python -m scripts.average_cnn_checkpoints "$root/cnn-class-balanced-128/best.pt" "$root/cnn-class-balanced-128/checkpoint.pt" "$root/cnn-class-balanced-128/averaged.pt"
python -m scripts.evaluate_cnn_ensemble "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-robust-112/baseline.json" --candidate "$root/cnn-class-balanced-128/best.pt" --candidate "$root/cnn-class-balanced-128/averaged.pt"
python -m scripts.export_cnn_submission "$root/cnn-class-balanced-128/averaged.pt" data/downloads/test.zip data/downloads/sampleSubmission.csv "$root/cnn-class-balanced-128/candidate.csv" --batch-size 256 --views 64 --temperature 1.0236331788694315
python -m scripts.blend_submissions data/downloads/sampleSubmission.csv "$root/cnn-spatial-128/submission.csv" "$root/cnn-class-balanced-128/candidate.csv" "$root/cnn-class-balanced-128/submission.csv" --weight 0.294258666897373
python -m zipfile -c "$root/cnn-class-balanced-128/submission-class-balanced.zip" "$root/cnn-class-balanced-128/submission.csv"
```

Для проверки разрешения 144×144 дообучите модель на прогнозах этого
ансамбля. Флаг `--try-skipping-groups` позволяет при подборе проверить
варианты 56 из 64 преобразований. Если выбран такой вариант, передайте
`skip_view_group` из отчёта как `--skip-view-group` при экспорте.

```powershell
python -m scripts.train_cnn "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-spatial-144" --epochs 6 --target 0.6 --image-size 144 --seed 1091 --learning-rate 0.00018 --ema-buffers --spatial-pool --class-balance 0.08 --pseudo-weight 0.60 --pseudo-threshold 0.60 --initialize-from "$root/cnn-class-balanced-128/averaged.pt" --pseudo-archive data/downloads/test.zip --pseudo-predictions "$root/cnn-class-balanced-128/submission.csv"
python -m scripts.evaluate_cnn_ensemble "$root/manifest-kaggle-refit.csv" data/downloads/train.zip "$root/cnn-spatial-144/baseline.json" --try-skipping-groups --candidate "$root/cnn-spatial-144/best.pt" --candidate "$root/cnn-class-balanced-128/averaged.pt"
```

В `baseline.json` для этого сравнения входят оба компонента ансамбля
112×112 и 128×128 с весами, умноженными на 0,705741333102627, и
`cnn-class-balanced-128/averaged.pt` с весом 0,294258666897373,
64 преобразованиями и температурой 1,0236331788694315.

Для выбранной конфигурации расчёт использует 56 преобразований
новой модели. Прогнозы предыдущего ансамбля берутся из его CSV.

```powershell
python -m scripts.export_cnn_submission "$root/cnn-spatial-144/best.pt" data/downloads/test.zip data/downloads/sampleSubmission.csv "$root/cnn-spatial-144/candidate.csv" --batch-size 256 --views 64 --skip-view-group 0 --temperature 1.0226725676308555
python -m scripts.blend_submissions data/downloads/sampleSubmission.csv "$root/cnn-class-balanced-128/submission.csv" "$root/cnn-spatial-144/candidate.csv" "$root/cnn-spatial-144/submission.csv" --weight 0.6251294123819238
python -m zipfile -c "$root/cnn-spatial-144/submission-spatial-optimized.zip" "$root/cnn-spatial-144/submission.csv"
```
