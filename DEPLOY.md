# Публикация проекта

## 1. GitHub

1. Открыть [создание репозитория](https://github.com/new).
2. Указать название `hw1-regression`, выбрать Public и создать репозиторий.
3. Выбрать **uploading an existing file** (в существующем репозитории — **Add file → Upload files**).
4. Распаковать ZIP и загрузить **содержимое папки `hw1-regression`**, а не сам ZIP. `app.py`, `README.md`, `requirements.txt` и ноутбук должны находиться в корне репозитория. Папки `artifacts`, `data`, `reports` сохранить с их содержимым.
5. Нажать **Commit changes**. Проверить наличие `artifacts/model.pickle` и `data/eda_train.csv`.

## 2. Streamlit Community Cloud

1. Войти в [Streamlit Community Cloud](https://share.streamlit.io/) и связать свой GitHub-аккаунт, если он ещё не подключён.
2. Нажать **Create app**, затем **Yup, I have an app**.
3. Указать репозиторий `hw1-regression`, ветку `main` и путь **`app.py`**.
4. В **Advanced settings** выбрать **Python 3.12**. Поле Secrets оставить пустым.
5. Нажать **Deploy** и дождаться открытия приложения.
6. Рассчитать цену через форму, затем загрузить `data/example_input.csv`. В таблице должно появиться пять прогнозов. Проверить вкладки с графиками и коэффициентами.
7. Скопировать фактический адрес вида `https://...streamlit.app` в начало README вместо строки об ожидании публикации.

В сдаче должны быть две ссылки: на GitHub-репозиторий и на работающее приложение. Локальный запуск и ZIP сами по себе не заменяют опубликованный сервис.

[Официальная инструкция Streamlit](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).
