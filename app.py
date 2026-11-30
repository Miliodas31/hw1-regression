"""Run with: streamlit run app.py"""
from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from inference import prepare_input

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='AutoValue · регрессия', page_icon='🚘', layout='wide')

@st.cache_resource
def load_bundle():
    # Модель загружается из файла репозитория.
    with (ROOT/'artifacts'/'model.pickle').open('rb') as stream:
        return pickle.load(stream)

@st.cache_data
def load_data():
    return pd.read_csv(ROOT/'data'/'eda_train.csv')

bundle = load_bundle()
data = load_data()
metrics = pd.DataFrame(bundle['metrics']).set_index('model')
selected = metrics.loc[bundle['model_name']]
st.title('Оценка стоимости автомобиля')
st.caption('Прогноз цены подержанного автомобиля · учебный проект по линейной регрессии')
st.caption('Цены приведены в исходных единицах датасета. Модель обучена на исторических объявлениях; пересчёт валют не выполняется.')
col1, col2, col3 = st.columns(3)
col1.metric('R² на test', f"{selected.test_R2:.3f}")
col2.metric('RMSE на test, ед. цены', f"{np.sqrt(selected.test_MSE):,.0f}")
col3.metric('Прогнозы в пределах ±10%', f"{selected.test_business:.1%}")
with st.sidebar:
    st.header('О модели')
    st.write(bundle['model_name'])
    st.caption('Выбрана по среднему R² на 10 фолдах train. Test не используется для настройки параметров.')
    st.write(f'Обучающих объектов: {len(data):,}')
    st.write('Тестовых объектов: 1 000')
    st.caption('name и torque исключены по условию задания. Категориальные признаки кодируются OHE; числовые масштабируются.')
    st.download_button('Скачать пример CSV', (ROOT/'data'/'example_input.csv').read_bytes(),
                       file_name='example_input.csv', mime='text/csv')

eda_tab, predict_tab, weights_tab, quality_tab = st.tabs(['Данные и связи', 'Прогноз цены', 'Коэффициенты', 'Качество и ограничения'])
with eda_tab:
    st.subheader('Что связано с ценой')
    feature = st.selectbox('Числовой признак', bundle['numeric_features'], index=bundle['numeric_features'].index('max_power'), format_func=lambda x: {'year':'Год выпуска','km_driven':'Пробег, км','mileage':'Экономичность','engine':'Объём двигателя, cc','max_power':'Мощность, bhp','seats':'Число мест'}.get(x,x))
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data[feature], bins=40, color='#2563EB', ax=ax)
        ax.set_title(f'Распределение {feature}')
        st.pyplot(fig); plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=data, x=feature, y='selling_price', alpha=0.3, s=15, ax=ax, color='#2563EB')
        ax.set_ylabel('Цена, ед. цены')
        st.pyplot(fig); plt.close(fig)
    st.caption('Графики построены по всему очищенному train. Связь признака с ценой не доказывает причинность.')
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.histplot(data.selling_price, bins=50, color='#0D9488', ax=ax)
        ax.set(xlabel='Цена, ед. цены', title='Распределение цены')
        st.pyplot(fig); plt.close(fig)
    with c2:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=data, x='transmission', y='selling_price', ax=ax, color='#93C5FD')
        ax.set_yscale('log')
        ax.set(ylabel='Цена, ед. цены (логарифмическая шкала)', xlabel='Трансмиссия')
        st.pyplot(fig); plt.close(fig)
    with st.expander('Корреляции числовых признаков'):
        fig, ax = plt.subplots(figsize=(9, 6))
        sns.heatmap(data.corr(numeric_only=True), annot=True, fmt='.2f', cmap='RdBu_r', center=0, vmin=-1, vmax=1, ax=ax)
        st.pyplot(fig); plt.close(fig)
    with st.expander('Первые строки обучающих данных'):
        st.dataframe(data.head(30), hide_index=True)
    profile_path = ROOT/'reports'/'profiling.html'
    if profile_path.exists():
        st.download_button('Скачать полный EDA-отчёт', profile_path.read_bytes(),
                           file_name='profiling.html', mime='text/html')


def show_prediction(frame):
    try:
        prepared, notes = prepare_input(frame, bundle)
        for note in notes: st.warning(note)
        prediction = bundle['model'].predict(prepared)
        output = frame.copy()
        output['predicted_price'] = prediction
        if (prediction < 0).any():
            st.warning('Модель выдала отрицательную цену для части объектов. Линейная модель не ограничивает знак: такие прогнозы экономически непригодны. Значения показаны без скрытого обрезания.')
        if len(output) == 1:
            st.metric('Оценка цены, ед. цены', f'{prediction[0]:,.0f}')
        st.dataframe(output, hide_index=True)
        st.download_button('Скачать прогнозы', output.to_csv(index=False).encode('utf-8-sig'),
                           file_name='predictions.csv', mime='text/csv')
        st.caption('Это точечный прогноз. Доверительный интервал не рассчитывался; ±10% — критерий оценки качества, а не гарантия точности.')
        return output
    except (ValueError, TypeError) as error:
        st.error(str(error))
        return None

with predict_tab:
    mode = st.radio('Способ ввода', ['Один автомобиль', 'CSV-файл'], horizontal=True)
    if mode == 'Один автомобиль':
        with st.form('vehicle'):
            left, right = st.columns(2)
            with left:
                year = st.number_input('Год выпуска', min_value=1900, max_value=2100, value=2017, step=1)
                km_driven = st.number_input('Пробег, км', min_value=0, value=50000, step=1000)
                mileage = st.number_input('Экономичность, kmpl / km/kg', min_value=0.0, value=20.0, step=0.1,
                    help='kmpl — км/л; km/kg — км/кг для газового топлива. Единицы удалены по условию задания, это ограничение модели.')
                engine = st.number_input('Объём двигателя, cc', min_value=1, value=1248, step=1)
                max_power = st.number_input('Мощность, bhp', min_value=0.0, value=74.0, step=1.0)
            with right:
                seats = st.selectbox('Число мест', bundle['categories']['seats'], index=bundle['categories']['seats'].index(5))
                fuel = st.selectbox('Топливо', bundle['categories']['fuel'], index=bundle['categories']['fuel'].index('Diesel'), format_func=lambda x: {'Diesel':'Дизель','Petrol':'Бензин','CNG':'Метан (CNG)','LPG':'Пропан-бутан (LPG)'}.get(x,x))
                seller_type = st.selectbox('Продавец', bundle['categories']['seller_type'], index=bundle['categories']['seller_type'].index('Individual'), format_func=lambda x: {'Individual':'Частное лицо','Dealer':'Дилер','Trustmark Dealer':'Дилер Trustmark'}.get(x,x))
                transmission = st.selectbox('Трансмиссия', bundle['categories']['transmission'], index=bundle['categories']['transmission'].index('Manual'), format_func=lambda x: {'Manual':'Механическая','Automatic':'Автоматическая'}.get(x,x))
                owner = st.selectbox('История владельцев', bundle['categories']['owner'], format_func=lambda x: {'First Owner':'Первый владелец','Second Owner':'Второй владелец','Third Owner':'Третий владелец','Fourth & Above Owner':'Четвёртый и последующие','Test Drive Car':'Автомобиль для тест-драйва'}.get(x,x))
            submitted = st.form_submit_button('Рассчитать цену', type='primary')
        if submitted:
            show_prediction(pd.DataFrame([dict(year=year, km_driven=km_driven, mileage=mileage,
                engine=engine, max_power=max_power, seats=seats, fuel=fuel, seller_type=seller_type,
                transmission=transmission, owner=owner)]))
    else:
        st.write('Обязательные столбцы: ' + ', '.join(bundle['features']))
        st.caption('Разделитель — запятая или точка с запятой; кодировка UTF-8. Можно передать исходные строки «1248 CC», «74 bhp», «23.4 kmpl». Дополнительные столбцы сохраняются в результате, но модель их не использует. Максимум 10 000 строк.')
        upload = st.file_uploader('Загрузить CSV', type=['csv'])
        if upload is not None:
            try:
                if upload.size > 10 * 1024 * 1024:
                    raise ValueError('Размер CSV превышает 10 МБ.')
                frame = pd.read_csv(upload, sep=None, engine='python', nrows=10001)
                if len(frame) > 10000: raise ValueError('В CSV больше 10 000 строк.')
                show_prediction(frame)
            except (ValueError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
                st.error(f'Не удалось прочитать CSV: {error}')

with weights_tab:
    st.subheader('Как признаки меняют прогноз')
    model = bundle['model']
    if 'preprocessor' in model.named_steps:
        names = model.named_steps['preprocessor'].get_feature_names_out()
    else:
        names = bundle['features']
    coefficients = pd.Series(model.named_steps['model'].coef_, index=names).sort_values()
    fig, ax = plt.subplots(figsize=(10, max(5, len(coefficients)*0.28)))
    ax.barh(coefficients.index, coefficients.values, color=['#DC2626' if x<0 else '#2563EB' for x in coefficients])
    ax.axvline(0, color='#475569', lw=1)
    ax.set_xlabel('Изменение прогноза, ед. цены')
    st.pyplot(fig); plt.close(fig)
    st.write(f"Свободный член: {model.named_steps['model'].intercept_:,.0f} ед. цены.")
    st.caption('Числовой коэффициент — изменение цены при росте признака на одно стандартное отклонение train. Коэффициент OHE — отличие от исключённой категории при прочих равных. Эти два масштаба нельзя напрямую ранжировать как универсальную важность.')
    if 'preprocessor' in model.named_steps:
        pre = model.named_steps['preprocessor']
        baselines = {}
        for block, cols in [('cat', ['fuel','seller_type','transmission','owner']), ('seats', ['seats'])]:
            enc = pre.named_transformers_[block].named_steps['encoder']
            for col, categories, drop_index in zip(cols, enc.categories_, enc.drop_idx_):
                baselines[col] = categories[drop_index]
        st.write('Исключённые базовые категории')
        st.dataframe(pd.Series(baselines, name='Базовая категория').astype(str), width='stretch')

with quality_tab:
    st.subheader('Результаты всех экспериментов')
    st.dataframe(metrics.style.format(precision=4), width='stretch')
    st.write('R² — качество относительно константного прогноза среднего на оцениваемой выборке. MSE — средний квадрат ошибки в ед. цены². Business — доля цен с ошибкой не больше 10% от фактической.')
    st.write('CV R², по которому выбрана модель')
    st.dataframe(pd.Series(bundle['cv_scores'], name='CV R²'))
    st.markdown('''**Ограничения.** Исторические данные одного рынка; неполное описание состояния автомобиля; отсутствие марки и torque по условию; смешанные единицы mileage; редкие и неизвестные категории. Возможны отрицательные прогнозы и ненадёжная экстраполяция. Коэффициенты не являются причинными эффектами. Данные train и test могут содержать одинаковые объявления; аудит пересечений приведён в отчёте.''')
    st.link_button('Исходное задание', 'https://github.com/Murcha1990/ML_AI26/blob/main/homeworks/base/HW1_Regression_with_inference_base.ipynb')
    report = ROOT/'REPORT.md'
    if report.exists(): st.download_button('Скачать выводы', report.read_text(), file_name='REPORT.md')
