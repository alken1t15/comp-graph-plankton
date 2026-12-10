# Команда проекта

## Вклад, зафиксированный на GitHub

| Участник | Что сделано | Где посмотреть |
| --- | --- | --- |
| [Алексей Зарубин](https://github.com/alken1t15) | Вёл репозиторий и интеграцию. Через его аккаунт опубликованы контракт между модулями и CI, аудит данных, проверки гипотез, обучение CNN, веб-интерфейс и итоговая презентация. | [Контракт и CI](https://github.com/alken1t15/comp-graph-plankton/pull/8), [аудит](https://github.com/alken1t15/comp-graph-plankton/pull/43), [проверки гипотез](https://github.com/alken1t15/comp-graph-plankton/pull/44), [CNN](https://github.com/alken1t15/comp-graph-plankton/pull/42), [веб-интерфейс](https://github.com/alken1t15/comp-graph-plankton/commit/4f23023), [презентация](defense/Plankton-defense-v8.pptx) |
| [Владимир Хмелев](https://github.com/VladimirKhmelev) | Добавил воспроизводимый замер задержки прогноза в Streamlit. Провёл 30 повторных запросов на трёх снимках Kaggle и выявил повторную загрузку модели как самый затратный этап. | [PR с замером](https://github.com/alken1t15/comp-graph-plankton/pull/39), [скрипт замера](../scripts/benchmark_prediction.py) |

## Распределение работы и выступления

В таблице указаны направления, распределённые при планировании, и блоки по сценарию защиты. Личный вклад в реализацию подтверждается ссылками в первой таблице.

| Участник | Направление по плану | Слайды защиты |
| --- | --- | --- |
| [Алексей Зарубин](https://github.com/alken1t15) | Координация проекта, контракты, CI и интеграция | **1–4** · вступление, постановка задачи и датасет |
| [Артем Балышев](https://github.com/prettysorrow) | Воспроизводимость запуска, ручная приёмка и демонстрация | **5–8** · примеры снимков, обзор гипотез и первая проверка |
| [Константин Кривоносов](https://github.com/fUS1ONd) | Протокол гипотез, проверка разбиения и метрик. [Задачи 5](https://github.com/alken1t15/comp-graph-plankton/issues/5) и [23](https://github.com/alken1t15/comp-graph-plankton/issues/23). | **9–16** · статистические методы и результаты экспериментов |
| [Роман Кормильцын](https://github.com/ibmpowerpc) | Аудит изображений, манифест, выделение объекта и извлечение признаков. [Задачи 2](https://github.com/alken1t15/comp-graph-plankton/issues/2) и [16](https://github.com/alken1t15/comp-graph-plankton/issues/16). | **17–19** · предобработка, признаки и Random Forest |
| [Владимир Хмелев](https://github.com/VladimirKhmelev) | Классификатор, метрики и производительность | **20–22** · архитектура CNN, обучение и результаты Kaggle |
| [Николай Яковлев](https://github.com/Nickovlev) | Интерфейс загрузки снимков и пакетный прогноз | **23–28** · веб-демонстрация, метрики, ошибки и выводы. **29–31** · приложение для вопросов |

[Презентация защиты](defense/Plankton-defense-v8.pptx) · [История задач](https://github.com/alken1t15/comp-graph-plankton/issues?q=is%3Aissue) · [История PR](https://github.com/alken1t15/comp-graph-plankton/pulls?q=is%3Apr)
