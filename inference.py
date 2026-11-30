"""Input validation shared by the Streamlit interface and smoke tests."""
import re
import numpy as np
import pandas as pd

UNIT_PATTERNS = {
    'mileage': r'\s*([+-]?\d+(?:\.\d+)?)\s*(?:kmpl|km/kg)?\s*',
    'engine': r'\s*([+-]?\d+(?:\.\d+)?)\s*(?:CC)?\s*',
    'max_power': r'\s*([+-]?\d+(?:\.\d+)?)\s*(?:bhp)?\s*',
}

def prepare_input(frame, bundle):
    if frame.empty:
        raise ValueError('CSV не содержит строк с автомобилями.')
    missing = sorted(set(bundle['features']) - set(frame.columns))
    if missing:
        raise ValueError('Не хватает столбцов: ' + ', '.join(missing))
    result = frame[bundle['features']].copy()
    notes = []
    numeric = [c for c in bundle['numeric_features'] if c in result]
    for col in numeric:
        series = result[col]
        converted = []
        for row, value in enumerate(series, start=2):
            if pd.isna(value) or (isinstance(value, str) and not value.strip()):
                converted.append(np.nan)
                continue
            text = str(value).strip()
            if col in UNIT_PATTERNS:
                match = re.fullmatch(UNIT_PATTERNS[col], text, re.I)
                # A known empty unit is a missing value, as in the original dataset.
                if not match and text.lower() in {'bhp', 'cc', 'kmpl', 'km/kg'}:
                    converted.append(np.nan)
                    continue
                if not match:
                    raise ValueError(f'Строка {row}, {col}: некорректное число или единица «{text}».')
                value = float(match.group(1))
            else:
                try: value = float(text)
                except ValueError:
                    raise ValueError(f'Строка {row}, {col}: ожидается число.') from None
            if not np.isfinite(value):
                raise ValueError(f'Строка {row}, {col}: значение должно быть конечным.')
            if value < 0 or (col in {'year', 'engine', 'seats'} and value <= 0):
                raise ValueError(f'Строка {row}, {col}: недопустимое значение {value}.')
            if col in {'year', 'engine', 'seats'} and value != int(value):
                raise ValueError(f'Строка {row}, {col}: требуется целое число.')
            converted.append(value)
        result[col] = pd.Series(converted, index=result.index, dtype=float)
        lo, hi = bundle['training_bounds'][col]
        out_of_range = result[col].notna() & ~result[col].between(lo, hi)
        if out_of_range.any():
            notes.append(f'{col}: {int(out_of_range.sum())} значений вне диапазона train [{lo:g}; {hi:g}]. Прогноз является экстраполяцией.')
    for col, categories in bundle['categories'].items():
        if col not in result: continue
        if col not in numeric:
            result[col] = result[col].map(lambda v: np.nan if pd.isna(v) or not str(v).strip() else str(v).strip())
        unknown = result[col].notna() & ~result[col].isin(categories)
        if unknown.any():
            notes.append(f'{col}: неизвестные категории {result.loc[unknown, col].unique().tolist()}; OHE использует нулевой блок, точность может снизиться.')
    count = int(result.isna().sum().sum())
    if count:
        notes.append(f'Пропущенных значений: {count}. Они будут заполнены обученным преобразователем по train.')
    return result, notes
