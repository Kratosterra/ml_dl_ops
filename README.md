# ML DL Ops

## Быстрый старт

Понадобятся Python 3.11 и пара ключей для чтения данных из бакета. Команды выполняются из корня репозитория.

**Windows · PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

**Linux / macOS**

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

Откройте `.env` и заполните `AWS_ACCESS_KEY_ID` (идентификатор ключа) и `AWS_SECRET_ACCESS_KEY` (секретный ключ). Файл остаётся локально. Остальные параметры уже заполнены в [.env.example](.env.example).

| Параметр | Значение|
|---|---|
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |

### Проверка доступа к данным

Запустите Python из созданного окружения командой `.\.venv\Scripts\python.exe` в PowerShell или `.venv/bin/python` в Linux / macOS. Вставьте следующий фрагмент.

```python
import os

import boto3
from dotenv import load_dotenv

load_dotenv(".env")
s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT_URL"])
info = s3.head_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
print(info["ContentLength"])
```

Для выданной выгрузки ожидается положительный размер. При ошибке доступа проверьте пару ключей и право чтения объекта.

## Обучение модели

[01_training.ipynb](01_training.ipynb) прогнозирует цену за ночь (`price`) по пяти признакам Inside Airbnb: вместимости (`accommodates`), числу спален и ванных (`bedrooms`, `bathrooms`), району (`neighbourhood_cleansed`) и типу комнаты (`room_type`). Ноутбук сам читает CSV из S3 через `boto3` при каждом запуске.

После настройки `.env` запустите из корня проекта:

**Windows · PowerShell**

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab 01_training.ipynb
```

**Linux / macOS**

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m jupyterlab 01_training.ipynb
```

В JupyterLab выберите **Kernel → Restart Kernel and Run All Cells**.

## Сохранение и загрузка Pipeline

[02_pipeline.ipynb](02_pipeline.ipynb) самостоятельно читает CSV из S3 и повторяет разбиение по объявлениям из первого ноутбука. Подготовка признаков и Ridge объединены в один `sklearn.pipeline.Pipeline`. После обучения ноутбук выводит MAE на тестовой выборке и сохраняет весь Pipeline в `model.pkl` в корне проекта.

Откройте `02_pipeline.ipynb` в JupyterLab и выберите **Kernel → Restart Kernel and Run All Cells**.
