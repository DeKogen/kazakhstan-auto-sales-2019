"""Продажи автомобилей в Казахстане, январь–сентябрь 2019 года.

Запуск: python analysis.py
Для локальной копии: python analysis.py --input autokz2019.csv
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SOURCE_COLUMNS = {
    'Год': 'year', 'Месяц': 'month', 'Компания': 'company', 'Бренд': 'brand',
    'Модель': 'model', 'Модификация': 'trim', 'Год выпуска': 'production_year',
    'Страна-производитель': 'country', 'Вид топлива': 'fuel_type',
    'Объём двиг, л,': 'engine_volume', 'Коробка передач': 'transmission',
    'Тип привода': 'drive_type', 'Сегмент': 'source_segment', 'Регион': 'region',
    'Наименование дилерского центра': 'dealer', 'Тип клиента': 'client_type',
    'Форма расчета': 'payment', 'Количество': 'quantity', 'Цена, USD': 'unit_price',
    'Продажа, USD': 'total_value', 'Область': 'area', 'Сегментация 2013': 'segment_2013',
    'Класс 2013': 'class_2013', 'Сегментация Eng': 'segment_eng',
    'Локализация производства': 'localization',
}
MONTHS = dict(zip(
    'январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь'.split(),
    range(1, 13),
))
COUNTRIES = {
    'республика казахстан': 'KAZ', 'российская федерация': 'RUS', 'япония': 'JPN',
    'турция': 'TUR', 'таиланд': 'THA', 'сша': 'USA', 'германия': 'DEU',
    'uk': 'GBR', 'китай': 'CHN', 'узбекистан': 'UZB', 'австрия': 'AUT',
    'швеция': 'SWE', 'корея': 'KOR', 'нидерланды': 'NLD', 'испания': 'ESP',
    'польша': 'POL', 'бельгия': 'BEL', 'венгрия': 'HUN', 'белоруссия': 'BLR',
}
COMPANY_ALIASES = {
    'mercur auto': 'Меркур Авто', 'mercur autos': 'Меркур Авто', 'меркур авто': 'Меркур Авто',
    'ravon motors kazakstan': 'Равон Моторс Казахстан', 'mmc rus': 'ММС Рус',
    'автокапитал': 'Autokapital', 'hino motors': 'Хино Моторс Казахстан',
    'каспиан моторс': 'Caspian Motors',
}
CATEGORY_COLUMNS = ['fuel_type', 'transmission', 'drive_type', 'segment_2013', 'class_2013']
FINAL_COLUMNS = [
    'sale_date', 'company', 'brand', 'model', 'production_year', 'country', 'fuel_type',
    'engine_volume', 'transmission', 'drive_type', 'region', 'area', 'segment_2013',
    'class_2013', 'quantity', 'unit_price', 'total_value',
]


def number(series, integer=False):
    """Пробелы, включая неразрывные, разделяют разряды. Запятая отделяет дробную часть."""
    values = series.str.replace(r'\s+', '', regex=True).str.replace(',', '.', regex=False)
    result = pd.to_numeric(values, errors='raise')
    return result.astype('Int64' if integer else 'Float64')


def normalize_drive(series):
    key = (series.str.casefold().str.replace('х', 'x', regex=False)
           .str.replace(r'\s+', '', regex=True))
    # Для 2WD неизвестно, какая именно ось ведущая. Сохраняем это различие.
    groups = {
        '4WD': ['4wd', 'awd', 'полный', 'полныйпривод', 'quattro', '4motion', '4x4'],
        '2WD': ['2wd', '4x2', '4x2.2'],
        'FWD': ['fwd', 'ff', 'передний', 'передний(ff)'],
        'RWD': ['rwd', 'задний'],
    }
    return key.map({label: group for group, labels in groups.items() for label in labels})


def normalize_transmission(series):
    key = (series.str.upper().str.translate(str.maketrans('АМТ', 'AMT'))
           .str.replace(r'[\s/]+', '', regex=True))
    gearbox = pd.Series(pd.NA, index=series.index, dtype='string')
    manual = key.str.contains(r'MT|МКП|MКП|MЕХ', na=False)
    manual |= key.str.fullmatch(r'\d+M', na=False)
    automatic = key.str.contains(r'AT|AMT|CVT|DSG|DCT|TRONIC|PDK|AКП|POWERSHIFT', na=False)
    automatic |= series.str.upper().eq('РЕДУКТОР').fillna(False)
    automatic |= key.str.fullmatch(r'\d+A', na=False)
    gearbox.loc[manual] = 'Механика'
    gearbox.loc[automatic] = 'Автомат'
    return gearbox


def clean_powertrain(data, audit):
    fuel = data['fuel_type'].str.casefold()
    fuels = fuel.map({'бензин': 'F', 'дизель': 'D', 'электро': 'E',
                      'электричество': 'E', 'гибрид': 'HYB'}).astype('string')
    volumes = data['engine_volume'].copy()
    gearboxes = data['transmission'].copy()

    # В части строк Renault литраж записан в поле топлива, а коробка — в поле литража.
    shifted = (data['brand'].eq('Renault') & fuel.str.fullmatch(r'[1-9]\d*(?:[,.]\d+)?', na=False)
               & volumes.isin(['AT', 'MT', '0']))
    volumes.loc[shifted] = fuel[shifted]
    gearboxes.loc[shifted] = data.loc[shifted, 'engine_volume']
    audit['renault_shifted_rows'] = int(shifted.sum())

    # Восстанавливаем топливо только для повреждённых строк, если та же комплектация
    # в остальных записях имеет единственное известное значение.
    keys = ['brand', 'model', 'trim']
    known = data[keys].assign(fuel=fuels).dropna().drop_duplicates()
    unique = known.loc[~known.duplicated(keys, keep=False)].set_index(keys)['fuel']
    lookups = pd.MultiIndex.from_frame(data.loc[shifted, keys])
    fuels.loc[shifted] = unique.reindex(lookups).array
    audit['renault_fuel_recovered'] = int(fuels[shifted].notna().sum())
    electric_jaguar = data['brand'].eq('Jaguar') & data['model'].str.casefold().eq('i-pace')
    fuels.loc[electric_jaguar] = 'E'
    hybrid_trim = data['trim'].str.contains(r'\be[- ]hybrid\b', case=False, na=False)
    audit['hybrids_from_trim'] = int((hybrid_trim & fuels.ne('HYB').fillna(True)).sum())
    fuels.loc[hybrid_trim] = 'HYB'
    data['fuel_type'] = fuels

    # kWh и лошадиные силы не переводятся в литры цилиндров.
    lit = (volumes.str.upper().str.replace(',', '.', regex=False)
           .str.extract(r'^(\d+(?:\.\d+)?)(?:\.|\s*(?:L\.?|MPI|G|GDI|T|T-GDI|CRDI(?: [VW]GT)?|H|TURBO))?$', expand=False))
    engine = pd.to_numeric(lit, errors='raise').astype('Float64')
    engine = engine.where(engine.gt(0) & ~fuels.eq('E').fillna(False))
    niva = data['brand'].eq('Chevrolet') & data['model'].eq('Niva')
    # У той же модификации самые частые исходные значения 1,7 л.
    # Последовательность 2,7; 3,7; …; 26,7 похожа на автозаполнение.
    niva_series = niva & volumes.str.fullmatch(r'(?:[2-9]|1\d|2[0-6])[,.]7', na=False)
    engine.loc[niva_series] = 1.7
    # В двух конкретных комплектациях встретилось 8,7 л. Сверяем остальные
    # известные значения этой комплектации, чтобы не менять другие двигатели.
    for brand, model, trim, expected in [
        ('Volkswagen', 'Polo', 'Polo Comfortline MPI 81 кВт (110 л.с.)', 1.6),
        ('Isuzu', 'NMR', 'Isuzu NMR85', 3.0),
    ]:
        same_trim = data['brand'].eq(brand) & data['model'].eq(model) & data['trim'].eq(trim)
        peers = engine.loc[same_trim & engine.ne(8.7)].dropna()
        if len(peers) >= 2 and peers.eq(expected).all():
            engine.loc[same_trim & engine.eq(8.7)] = expected
    data['engine_volume'] = engine
    audit['niva_sequence_fixed'] = int(niva_series.sum())
    audit['jaguar_power_instead_of_volume'] = int((electric_jaguar & volumes.str.contains('400', na=False)).sum())

    transmission = normalize_transmission(gearboxes)
    # «8» у Cayenne обозначает только число ступеней. Заполняем тип, только если
    # все расшифрованные коробки той же модели в данной выгрузке поставлены в одну группу.
    cayenne = data['brand'].eq('Porsche') & data['model'].eq('Cayenne')
    if set(transmission[cayenne].dropna().unique()) == {'Автомат'}:
        transmission.loc[cayenne & gearboxes.eq('8')] = 'Автомат'
    data['transmission'] = transmission
    data['drive_type'] = normalize_drive(data['drive_type'])


def load_and_clean(path):
    """Прочитать исходный CSV и вернуть очищенную таблицу и показатели качества."""
    raw = pd.read_csv(path, sep=';', decimal=',', encoding='utf-8-sig', dtype='string')
    missing = set(SOURCE_COLUMNS).difference(raw.columns)
    if missing:
        raise ValueError(f'В исходном файле отсутствуют столбцы: {sorted(missing)}')

    # Сравниваем исходные записи по всем полям, пока ещё доступны данные о дилере и оплате.
    raw_quantity = number(raw['Количество'], integer=True)
    raw_domestic = raw['Регион'].str.strip().str.casefold().ne('экспорт')
    raw_names = raw['Компания'].str.strip().str.casefold().map(COMPANY_ALIASES)
    audit = {'raw_rows': len(raw), 'raw_columns': len(raw.columns),
             'raw_missing': raw.isna().sum().astype(int).to_dict(),
             'read_types': raw.dtypes.astype(str).to_dict(),
             'raw_net_units': int(raw_quantity.sum()),
             'domestic_raw_net': int(raw_quantity[raw_domestic].sum()),
             'domestic_raw_dealer_net': int(raw_quantity[raw_domestic & raw_names.eq('Меркур Авто')].sum())}
    blank = raw.replace(r'^\s*$', pd.NA, regex=True).isna().all(axis=1)
    nonempty = raw.loc[~blank]
    audit['empty_rows'] = int(blank.sum())
    audit['exact_duplicate_rows'] = int(nonempty.duplicated().sum())
    data = nonempty.drop_duplicates().rename(columns=SOURCE_COLUMNS).copy()
    # Источник использует 25 столбцов. Служебные поля исключаются выбором FINAL_COLUMNS.
    for column in data.columns:
        data[column] = (data[column].str.replace(r'\s+', ' ', regex=True).str.strip()
                        .replace({'': pd.NA, '#Н/Д': pd.NA}))

    dates = pd.DataFrame({'year': number(data['year'], integer=True),
                          'month': data['month'].str.casefold().map(MONTHS), 'day': 1})
    if dates[['year', 'month']].isna().any().any():
        raise ValueError('Отсутствует год продажи или не распознано название месяца.')
    data['sale_date'] = pd.to_datetime(dates) + pd.offsets.MonthEnd(0)
    data['production_year'] = number(data['production_year'], integer=True)
    data['quantity'] = number(data['quantity'], integer=True)
    for column in ['unit_price', 'total_value']:
        data[column] = number(data[column])

    # Если цена положительна и итог равен нулю, из равенства сумма = цена × количество
    # следует нулевой оборот. Такие записи не являются проданными автомобилями.
    no_turnover = data['quantity'].isna() & data['unit_price'].gt(0) & data['total_value'].eq(0)
    data.loc[no_turnover, 'quantity'] = 0
    audit['zero_quantity_recovered'] = int(no_turnover.sum())
    discrepancy = (data['total_value'] - data['quantity'] * data['unit_price']).abs()
    if discrepancy.gt(0.01).any():
        raise ValueError('В исходном файле сумма продажи расходится с количеством × ценой более чем на цент.')

    audit['raw_companies'] = int(raw['Компания'].nunique())
    names = data['company']
    data['company'] = names.str.casefold().map(COMPANY_ALIASES).fillna(names)
    countries = data['country'].str.casefold().map(COUNTRIES)
    unknown_country = data.loc[data['country'].notna() & countries.isna(), 'country'].unique()
    if len(unknown_country):
        raise ValueError(f'Проверьте коды стран для {list(unknown_country)}.')
    data['country'] = countries.astype('string')
    data['region'] = data['region'].str.title()
    data['area'] = (data['area'].str.title().str.replace(r'^Г\.\s*', 'г. ', regex=True)
                    .replace('Экспорт Область', 'Экспорт'))
    clean_powertrain(data, audit)

    for column in CATEGORY_COLUMNS:
        data[column] = data[column].astype('category')
    result = data[FINAL_COLUMNS].reset_index(drop=True)
    audit.update(clean_rows=len(result), clean_columns=len(result.columns),
                 clean_companies=int(result['company'].nunique()),
                 net_units=int(result['quantity'].sum()), return_rows=int(result['quantity'].lt(0).sum()),
                 bulk_rows=int(result['quantity'].gt(1).sum()),
                 clean_missing=result.isna().sum().astype(int).to_dict(),
                 clean_types=result.dtypes.astype(str).to_dict())
    return result, audit


GROUP_LABELS = {
    "brand": "Марка",
    "model": "Модель с указанием марки",
    "region": "Регион",
    "segment_2013": "Сегмент",
    "fuel_type": "Топливо",
    "transmission": "Коробка передач",
}
NUMERIC_LABELS = {
    "unit_price": "Цена за автомобиль, USD",
    "engine_volume": "Объём двигателя, л",
    "production_year": "Год выпуска",
}


def _percent(numerator, denominator):
    return 100 * numerator / denominator if denominator > 0 else np.nan


def _sale_values(frame):
    units = frame["quantity"]
    line_value = frame["total_value"].fillna(frame["unit_price"] * units)
    priced = units.gt(0) & line_value.gt(0)
    return units.where(priced), line_value.where(priced)


def _volume(frame):
    """Средняя цена продажи взвешена числом машин с известной стоимостью."""
    units = frame["quantity"]
    sold = units.gt(0)
    returned = units.lt(0)
    known_units, known_value = _sale_values(frame)
    priced_units = known_units.sum()
    priced_records = known_value.count()
    gross_value = known_value.sum(min_count=1)
    return {
        "sold_units": units[sold].sum(),
        "returned_units": -units[returned].sum(),
        "net_units": units.sum(min_count=1) if len(frame) else 0,
        "priced_sold_units": priced_units,
        "priced_sale_records": priced_records,
        "sales_value": gross_value,
        "mean_sale_record_value": gross_value / priced_records if priced_records else np.nan,
        "mean_sale_price": gross_value / priced_units if priced_units > 0 else np.nan,
    }


def _split_sales(frame, key, company):
    """В каждой группе сопоставляем рынок целиком и продажи выбранного центра."""
    units = frame["quantity"]
    dealer = frame["company"].eq(company).fillna(False)
    priced_units, sale_value = _sale_values(frame)
    parts = pd.DataFrame({
        "group": key,
        "market_net_units": units,
        "dealer_net_units": units.where(dealer, 0),
        "market_priced_units": priced_units,
        "market_value": sale_value,
        "dealer_priced_units": priced_units.where(dealer),
        "dealer_value": sale_value.where(dealer),
    })
    table = parts.groupby("group", observed=True).sum(min_count=1)
    for scope in ("market", "dealer"):
        amount = table.pop(f"{scope}_value")
        priced = table.pop(f"{scope}_priced_units")
        table[f"{scope}_mean_sale_price"] = amount / priced.where(priced > 0)
    market = table["market_net_units"]
    centre = table["dealer_net_units"]
    table["dealer_market_share_pct"] = 100 * centre / market.where(market > 0)
    table["market_mix_pct"] = 100 * market / market.sum() if market.sum() > 0 else np.nan
    table["dealer_mix_pct"] = 100 * centre / centre.sum() if centre.sum() > 0 else np.nan
    return table


def _weighted_values(frame, column):
    # Распределения описывают проданные машины. Оптовая строка весит по количеству машин.
    values = frame[column]
    if column == "unit_price":
        values = values.fillna(frame["total_value"].div(frame["quantity"].where(frame["quantity"].gt(0))))
    eligible = frame["quantity"].gt(0) & values.notna()
    if column == "unit_price":
        eligible &= values.gt(0)
    return values[eligible].astype(float), frame.loc[eligible, "quantity"].astype(float)


def _distribution(frame, column):
    values, weights = _weighted_values(frame, column)
    result = dict.fromkeys(["min", "q25", "median", "q75", "max"], np.nan)
    result["sold_units_with_value"] = int(weights.sum())
    if not values.empty:
        order = np.argsort(values.to_numpy(), kind="stable")
        ordered = values.to_numpy()[order]
        cum = weights.to_numpy()[order].cumsum()
        positions = np.searchsorted(cum, cum[-1] * np.array([0.25, 0.5, 0.75]))
        result.update(zip(["q25", "median", "q75"], ordered[positions]))
        result.update(min=ordered[0], max=ordered[-1])
    return result


def market_tables(data, company):
    """Вернуть сводки overview, monthly, groups и distributions по очищенным данным."""
    required = set(GROUP_LABELS) | set(NUMERIC_LABELS) | {"sale_date", "company", "quantity", "total_value"}
    missing = sorted(required - set(data))
    if missing:
        raise ValueError("В очищенном датасете отсутствуют столбцы: " + ", ".join(missing))
    matched = data["company"].eq(company).fillna(False)
    if not matched.any():
        raise ValueError(f"Компания «{company}» не найдена в очищенном датасете.")
    overview = pd.DataFrame.from_dict(
        {"market": _volume(data), "dealer": _volume(data.loc[matched])}, orient="index"
    )
    overview["share_of_market_pct"] = [
        _percent(n, overview.loc["market", "net_units"]) for n in overview["net_units"]
    ]
    monthly = _split_sales(data, pd.to_datetime(data["sale_date"]).dt.to_period("M"), company).sort_index()
    groups = {}
    for column in GROUP_LABELS:
        key = data[column].astype("string").fillna("Не указано")
        if column == "model":
            key = data["brand"].astype("string").fillna("Не указано") + " " + key
        table = _split_sales(data, key, company)
        groups[column] = table.sort_values("market_net_units", ascending=False, kind="stable")
    distributions = pd.DataFrame.from_dict(
        {col: _distribution(data, col) for col in NUMERIC_LABELS}, orient="index"
    )
    return {"overview": overview, "monthly": monthly, "groups": groups, "distributions": distributions}


def market_figures(data, tables, company):
    """Построить графики в памяти. Возвращает словарь объектов Figure."""
    hist, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    for ax, (column, title) in zip(axes, NUMERIC_LABELS.items()):
        values, weights = _weighted_values(data, column)
        if not values.empty:
            if column == "production_year":
                freq = weights.groupby(values).sum()
                ax.bar(freq.index, freq, color="#406786")
                if len(freq) < 12:
                    ax.set_xticks(freq.index)
                    ax.tick_params(axis="x", labelrotation=35)
            else:
                if column == "unit_price" and values.max() > 20 * values.min():
                    bins = np.geomspace(values.min(), np.nextafter(values.max(), np.inf), 30)
                    ax.set_xscale("log")
                else:
                    bins = 25
                ax.hist(values, weights=weights, bins=bins, color="#406786")
        ax.set(xlabel=title, ylabel="Продано, автомобилей")
    hist.suptitle("Цена, объём двигателя и год выпуска проданных автомобилей")

    structure, axes = plt.subplots(3, 2, figsize=(12, 10), constrained_layout=True)
    for ax, (column, title) in zip(axes.flat, GROUP_LABELS.items()):
        group = tables["groups"][column]
        labels = group.head(5).index.union(
            group.loc[group["dealer_net_units"].gt(0)].nlargest(3, "dealer_net_units").index,
            sort=False,
        )
        table = group.loc[labels].sort_values("market_mix_pct", kind="stable")
        pos = np.arange(len(table))
        ax.barh(pos - 0.18, table["market_mix_pct"], height=0.34, label="Рынок", color="#406786")
        ax.barh(pos + 0.18, table["dealer_mix_pct"], height=0.34, label=company, color="#ce7437")
        ax.set_yticks(pos, table.index)
        ax.set(title=title, xlabel="Доля в продажах, %")
    axes[0, 0].legend()
    structure.suptitle("Структура продаж: ведущие категории рынка и автоцентра")

    trend, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, constrained_layout=True)
    monthly = tables["monthly"]
    labels = monthly.index.astype(str)
    axes[0].bar(labels, monthly["market_net_units"], color="#406786")
    axes[0].set(ylabel="Рынок, автомобилей", title="Продажи по месяцам с учётом возвратов")
    axes[1].plot(labels, monthly["dealer_market_share_pct"], color="#b05926", marker="o")
    axes[1].set(xlabel="Месяц продажи", ylabel=f"Доля «{company}», %")
    axes[1].tick_params(axis="x", labelrotation=35)
    return {"distributions": hist, "structure": structure, "monthly": trend}


SOURCE_URL = (
    "https://code.s3.yandex.net/high-education_higher-data-analytics/"
    "autokz2019.csv?etag=8366c71d33cc137ee3547c8c320a3940"
)


def main():
    parser = argparse.ArgumentParser(description="Очистка данных о продажах автомобилей и анализ внутреннего рынка Казахстана.")
    parser.add_argument("--input", default=SOURCE_URL, help="Путь к исходному CSV или его URL")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(), help="Каталог для очищенного CSV и графиков")
    args = parser.parse_args()
    clean, audit = load_and_clean(args.input)
    # Экспорт сохраняем в итоговом файле. Для сравнения дилера с внутренним рынком
    # используем только записи, у которых указан регион продаж внутри страны.
    domestic = clean.loc[clean["region"].notna() & clean["region"].ne("Экспорт")].copy()
    tables = market_tables(domestic, "Меркур Авто")

    print(f"Размер исходной таблицы: {audit['raw_rows']} × {audit['raw_columns']}")
    print(f"Полностью пустых строк: {audit['empty_rows']}. Точных повторов: {audit['exact_duplicate_rows']}.")
    print(f"Размер очищенной таблицы: {len(clean)} × {len(clean.columns)}")
    print("Исходные столбцы: тип при чтении и число пропусков")
    print(pd.DataFrame({"Тип": audit["read_types"], "Пропуски": audit["raw_missing"]}).to_string())
    print("Очищенные столбцы: тип и число пропусков")
    print(pd.DataFrame({"Тип": audit["clean_types"], "Пропуски": audit["clean_missing"]}).to_string())
    print("Нетто-продажи до удаления повторов (внутренний рынок, Меркур Авто):",
          audit["domestic_raw_net"], audit["domestic_raw_dealer_net"])
    for heading, key in [("Показатели рынка и автоцентра", "overview"),
                         ("Распределения (с весами по числу проданных машин)", "distributions"),
                         ("Месяцы продажи", "monthly")]:
        print("\n" + heading)
        print(tables[key].round(2).to_string())
    for dimension, table in tables["groups"].items():
        print("\n" + GROUP_LABELS[dimension])
        print(table.round(2).to_string())

    figures_dir = args.output_dir / "figures"
    figures_dir.mkdir(exist_ok=True, parents=True)
    clean.to_csv(args.output_dir / "sales_clean.csv", index=False, encoding="utf-8-sig",
                 date_format="%Y-%m-%d", lineterminator="\n")
    for name, figure in market_figures(domestic, tables, "Меркур Авто").items():
        figure.savefig(figures_dir / f"{name}.png", dpi=135, bbox_inches="tight", facecolor="white")
        plt.close(figure)


if __name__ == "__main__":
    main()
