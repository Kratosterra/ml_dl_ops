# ML_DL_OPS: Inside Airbnb London

### Streamlit

```sh
python -m pip install -r requirements/streamlit.txt
streamlit run app.py
```

[localhost:8501](http://localhost:8501) сразу показывает [примеры](examples/) за июнь и сентябрь. Для своих данных загрузите один или два CSV со столбцом `prediction`.

### Тесты

```sh
python -m pip install -r requirements/tests.txt
pytest
```

[GitHub Actions](https://github.com/Kratosterra/ml_dl_ops/actions/workflows/tests.yml) запускает тесты при `push` и `pull_request`.

### MLflow

Нужен доступ к S3. Запуски и модели сохраняются в `.mlflow/` без отдельного сервера.

```sh
python -m pip install -r requirements/mlflow.txt
jupyter lab notebooks/03_mlflow.ipynb
```

В Jupyter выберите **Run → Run All Cells**. В конце появится сравнение четырёх моделей.

### Допзадание (Bootstrap)

[Ridge и Random Forest](notebooks/04_bootstrap.ipynb) на тех же данных из S3. В ноутбуке выберите **Run → Run All Cells**. Предыдущие ноутбуки запускать не нужно.

```sh
python -m pip install -r requirements/bootstrap.txt
jupyter lab notebooks/04_bootstrap.ipynb
```

## S3 для ноутбуков и Docker

Скопируйте [.env.example](.env.example) в `.env` и заполните `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Путь к данным уже задан в шаблоне — `s3://mlops26-course-bucket/prepared/listings.csv`.

Обучение и FastAPI из [src/](src/) запускаются через Docker Compose.

```sh
docker compose up --build
```

В [Swagger](http://localhost:8000/docs) откройте **POST /predict и Try it out**, вставьте JSON и нажмите **Execute**.

```json
{"accommodates": 2, "bedrooms": 1, "bathrooms": 1, "neighbourhood_cleansed": "Haringey", "room_type": "Private room"}
```

Остановка — `docker compose down`.

[Обучение](notebooks/01_training.ipynb) и [сохранение Pipeline](notebooks/02_pipeline.ipynb) можно запустить отдельно.

```sh
python -m pip install -r requirements/notebooks.txt
jupyter lab notebooks
```
