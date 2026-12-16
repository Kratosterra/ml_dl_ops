# ML DL Ops

Проект на данных Inside Airbnb. Сервис `train` читает объявления из S3 и обучает модель Ridge. После успешного обучения FastAPI загружает готовый Pipeline из общего тома и принимает запросы на `POST /predict`.

## Быстрый старт с Docker Compose

Понадобятся Docker с Compose, свободный порт 8000 и ключи для вычитки данных.

**Windows · PowerShell**

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

**Linux / macOS**

```sh
test -f .env || cp .env.example .env
```

Откройте `.env` и заполните `AWS_ACCESS_KEY_ID` (идентификатор ключа) и `AWS_SECRET_ACCESS_KEY` (секретный ключ). Файл остаётся локально. Остальные параметры уже заполнены в [.env.example](.env.example).

```sh
docker compose up --build
```

Дождитесь сообщения о завершении `train` с кодом 0 и строки `Application startup complete` от `api`. Отправьте запрос из второго терминала или откройте `http://localhost:8000/docs` для интерактивной проверки.

### Пример прогноза

Прогноз для отдельной комнаты в районе Haringey на двух гостей, с одной спальней и одной ванной:

**Windows · PowerShell**

```powershell
$listing = @{ accommodates = 2; bedrooms = 1; bathrooms = 1; neighbourhood_cleansed = 'Haringey'; room_type = 'Private room' }
Invoke-RestMethod -Method Post -Uri 'http://localhost:8000/predict' -ContentType 'application/json' -Body ($listing | ConvertTo-Json)
```

**Linux / macOS**

```sh
curl -sS http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"accommodates":2,"bedrooms":1,"bathrooms":1,"neighbourhood_cleansed":"Haringey","room_type":"Private room"}'
```

Пример ответа после обучения на мартовском снимке 2026 года

```json
{"prediction": 68.92120243049115}
```

Поле `prediction` содержит оценку цены за ночь в единицах исходной выгрузки. Все пять полей запроса обязательны. Для неизвестного числа спален или ванных можно передать `null`.

Остановить сервисы можно командой `docker compose down`. Именованный том `models` сохранится.

### Где хранится обученная модель

| Способ запуска | Где лежит `model.pkl` | Кто читает файл |
|---|---|---|
| Ноутбук `02_pipeline.ipynb` | В корне репозитория | Ноутбук загружает файл и проверяет совпадение прогнозов |
| Docker Compose | В именованном томе `models`, внутри контейнеров по пути `/models/model.pkl` | После успешного завершения `train` сервис `api` открывает тот же том для чтения и загружает модель |

Посмотреть размер и дату файла в томе после обучения можно из корня проекта:

```sh
docker compose run --rm --no-deps train ls -lh /models/model.pkl
```

## Данные и структура проекта

Один CSV содержит три снимка Inside Airbnb London. Оба ноутбука и Docker используют [общую функцию разбиения](src/train.py) по месяцу и году в `snapshot_date`.

| Снимок | Выборка | Назначение |
|---|---|---|
| Март 2026 | train | Обучение предобработки и Ridge, расчёт медианы цены |
| Июнь 2026 | validation | Проверка качества модели |
| Сентябрь 2026 | test | Итоговая оценка качества |

Одно объявление может встречаться в разных месяцах. В признаки не входят ни `listing_id`, ни `snapshot_date`. Если для какого-либо из трёх месяцев нет пригодных строк, обучение завершается с ошибкой.

Данные читаются напрямую из S3.

| Параметр | Значение|
|---|---|
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |

| Каталог | Содержимое |
|---|---|
| [notebooks/](notebooks/) | Обучение и проверка сохранённой модели |
| [src/](src/) | Скрипт обучения и приложение FastAPI |
| [tests/](tests/) | Тесты подготовки данных, Pipeline, сохранения модели и API |
| [docker/](docker/) | Dockerfile каждого сервиса |
| [requirements/](requirements/) | Зависимости сервисов и ноутбуков. Версии библиотек модели общие |

## ДЗ2 · Запуск тестов

Понадобится Python 3.11. Из корня проекта выполните команды для своей системы. Если окружение `.venv` уже есть, используйте его.

**Windows · PowerShell**

```powershell
if (!(Test-Path .venv)) { py -3.11 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements/tests.txt
.\.venv\Scripts\python.exe -m pytest
```

**Linux / macOS**

```sh
test -d .venv || python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements/tests.txt
.venv/bin/python -m pytest
```

В активированном окружении для повторного запуска достаточно команды `pytest`. Тесты работают без `.env`, доступа к S3, Docker, MLflow и заранее обученной модели.

- [test_train.py](tests/test_train.py) подменяет клиент S3 и читает CSV из памяти. Проверяет очистку строк, разбиение по месяцам и обучение только на мартовских данных.
- [test_pipeline.py](tests/test_pipeline.py) проверяет обработку пропусков и новых категорий, число и положительность прогнозов, а также их совпадение после загрузки Pipeline из файла.
- [test_api.py](tests/test_api.py) запускает FastAPI через `TestClient` с временным `model.pkl`. Сравнивает ответ `POST /predict` с прогнозом Pipeline и проверяет ошибку 422 для некорректных запросов.

## Запуск ноутбуков

[01_training.ipynb](notebooks/01_training.ipynb) сравнивает MAE Ridge и прогноза по медиане train на июньском и сентябрьском снимках. [02_pipeline.ipynb](notebooks/02_pipeline.ipynb) объединяет предобработку и регрессию, сохраняет `model.pkl` в корне проекта и проверяет прогнозы после загрузки. Каждый ноутбук самостоятельно читает S3 и запускается из чистого ядра.

Для локального запуска понадобится Python 3.11. После настройки `.env` выполните из корня проекта:

**Windows · PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements/notebooks.txt
.\.venv\Scripts\python.exe -m jupyterlab notebooks/01_training.ipynb
```

**Linux / macOS**

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements/notebooks.txt
.venv/bin/python -m jupyterlab notebooks/01_training.ipynb
```

В JupyterLab выберите **Kernel → Restart Kernel and Run All Cells**.

<details>
<summary>Проверить доступ к S3 отдельно от обучения</summary>

Выполните из корня проекта в Python созданного окружения. Команда `head_object` запрашивает размер CSV в байтах.

```python
import os

import boto3
from dotenv import load_dotenv

load_dotenv(".env")
s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT_URL"])
info = s3.head_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
print(info["ContentLength"])
```

</details>

## Отдельный запуск обучения в Docker

Для этого запуска нужны Docker с Compose и заполненный `.env` в корне проекта. Из корня выполните:

```sh
docker compose up --build --exit-code-from train train
```

Сервис `train` запускает [train.py](src/train.py), читает CSV из S3 и обучает тот же Pipeline, что и второй ноутбук. В логах появятся размеры всех трёх выборок, отдельные MAE для validation и test и путь `/models/model.pkl`. При успешном обучении контейнер завершится с кодом 0. Артефакт сохранится в именованном томе `models`. Следующий успешный запуск обновит файл.

Чтобы проверить сохранённую модель, откройте тот же том в новом контейнере и выведите имена входных признаков:

```sh
docker compose run --rm --no-deps train python -c "import pickle; from pathlib import Path; print(pickle.loads(Path('/models/model.pkl').read_bytes()).feature_names_in_)"
```
