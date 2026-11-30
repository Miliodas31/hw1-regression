# Прогнозирование стоимости автомобилей

Домашнее задание по линейной регрессии. В проекте сравниваются LinearRegression, Lasso, ElasticNet и Ridge, а лучшая модель используется в приложении Streamlit.

**Приложение:** https://hw1-regression-adv76mszgrcmyzrx6duqrh.streamlit.app/

## Результаты

Ridge с категориальными признаками получила **R² = 0,6260** на тестовой выборке. Доля прогнозов с ошибкой не больше 10% составила **24,9%**. Подбор параметров выполнялся по R² на десяти фолдах обучающей выборки. Подробный разбор — в [REPORT.md](REPORT.md).

## Содержимое

| Файл | Назначение |
|---|---|
| `HW1_Regression_solved.ipynb` | Анализ данных, эксперименты, ответы и сохранённые outputs |
| `artifacts/model.pickle` | Обученная модель и параметры предобработки |
| `app.py` | Приложение Streamlit |
| `inference.py` | Проверка и преобразование входных значений |
| `REPORT.md` | Выводы по моделям и оценка приложения |
| `requirements.txt` | Зависимости приложения |
| `requirements-notebook.txt` | Дополнительные зависимости для ноутбука |
| `data/example_input.csv` | Пример CSV для загрузки в приложение |
| `reports/` | Таблицы метрик, графики и HTML-отчёт EDA |
| `test_project.py` | Проверки модели и интерфейса |

## Запуск приложения

Используется **Python 3.12**. Из корня проекта:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

На Windows отдельное окружение можно создать командами:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Приложение загружает готовый `artifacts/model.pickle`. Запускать обучение перед каждым прогнозом не нужно.

## Ноутбук и проверки

Ноутбук запускается сверху вниз в Colab или Jupyter. Первая ячейка устанавливает зависимости. Исходные CSV при отсутствии локальных файлов загружаются по ссылкам из задания.

Для воспроизведения экспериментов и запуска проверок из терминала:

```bash
python -m pip install -r requirements-notebook.txt
python run_notebook.py
python test_project.py
```

## Входные данные

Можно заполнить форму для одной машины или загрузить CSV. Обязательные колонки:

```text
year,km_driven,mileage,engine,max_power,seats,fuel,seller_type,transmission,owner
```

Допускаются числа и строки исходного формата: `1248 CC`, `74 bhp`, `23.4 kmpl`. Пропуски заполняются значениями, рассчитанными на train. Порядок столбцов не важен; дополнительные поля сохраняются в результате, но модель их не использует. Для неизвестных категорий и значений вне обучающего диапазона выводится предупреждение.

Пример — [data/example_input.csv](data/example_input.csv). Результат можно скачать в CSV с дополнительной колонкой `predicted_price`. Цена выражена в исходных единицах датасета, без конвертации валют.

## Развёртывание

Инструкция находится в [DEPLOY.md](DEPLOY.md). Параметры Streamlit Community Cloud: ветка `main`, файл `app.py`, Python **3.12**. API-ключи и другие секреты приложению не требуются.

## Источники данных

- [Задание HW1 (base)](https://github.com/Murcha1990/ML_AI26/blob/main/homeworks/base/HW1_Regression_with_inference_base.ipynb).
- [cars_train.csv](https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_train.csv).
- [cars_test.csv](https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/cars_test.csv).
