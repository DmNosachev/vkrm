#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Анализ миграции по возрасту и полу (Швеция).

Данные: data/TAB1212_en.csv
  Statistics Sweden, таблица 1212 "Immigrations, outmigrations, net migration and
  internal migrations by age, sex and observation".
  Первые 51409 строк (включая заголовок) соответствуют Швеции; далее идут
  другие регионы, поэтому файл обрезается по количеству строк (nrows=51408).

Разделы:
#  1. Загрузка данных и подготовка (возраст, возрастные группы, типы колонок).
#  2. Динамика Inmigrations по годам, возрастным группам и полу.
#  3. Динамика миграционного сальдо (Inmigrations - Outmigrations)
#     по годам, возрастным группам и полу.

Все графики сохраняются в images/migration/ в форматах PNG, SVG и PDF.
Заголовок сохраняется только в PNG; для SVG и PDF он отключается.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import MultipleLocator

# Корректный вывод кириллицы в консоли Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------
DATA_PATH = Path('data/TAB1212_en.csv')
# Результаты пишутся в images/migration/ (путь относительно каталога code/)
FIG_DIR = Path('..') / 'images' / 'migration'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Швеции соответствуют первые 51409 строк CSV-файла (вместе с заголовком),
# поэтому параметр nrows = 51409 - 1 = 51408
NROWS_SWE = 51408

USECOLS = ['age', 'sex', 'year', 'observations', 'Migration']

# Возрастные группы для анализа (как в migration-ages.ipynb)
AGE_GROUPS = ['15-19', '20-24', '25-29', '30-34', '35-39', '40-44']

# Типы наблюдений (международная миграция)
INMIG = 'Inmigrations'
OUTMIG = 'Outmigrations'

# Выходные файлы графиков
FIG_INMIG = FIG_DIR / 'migration_inmigrations_by_age.pdf'
FIG_NET = FIG_DIR / 'migration_net_by_age.pdf'
FIG_NET_BW = FIG_DIR / 'migration_net_by_age_bw.pdf'

sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False


# ---------------------------------------------------------------------------
# 1. Загрузка данных и подготовка
# ---------------------------------------------------------------------------
def load_data(path: Path, nrows: int) -> pd.DataFrame:
    """Загрузка данных Швеции из CSV и подготовка колонок к анализу.

    Файл обрезается по количеству строк (nrows): первые 51409 строк вместе
    с заголовком соответствуют Швеции. В конце этого блока расположены
    итоговые строки по всем возрастам (age = 'total') — для повозрастного
    анализа они не нужны и исключаются.
    """
    df = pd.read_csv(
        path,
        sep=',',
        quotechar='"',
        nrows=nrows,
        usecols=USECOLS,
    )

    # Проверка количества загруженных строк (51409 строк вместе с заголовком)
    assert len(df) == nrows, \
        f'Ожидалось {nrows} строк данных, получено {len(df)}'

    # Возраст: '100+ years' -> '100', удаляем суффиксы ' years'/' year'
    df['age'] = df['age'].str.replace('100+ years', '100', regex=False)
    df['age'] = df['age'].str.replace(r'\s*years?\s*', '', regex=True)

    # Итоговые строки по всем возрастам (age = 'total') — исключаем
    n_total = int((df['age'] == 'total').sum())
    if n_total:
        print(f'Исключено итоговых строк по всем возрастам (age="total"): {n_total}')
        df = df[df['age'] != 'total']

    df['age'] = df['age'].astype(int)
    df['year'] = df['year'].astype('int16')
    df['Migration'] = df['Migration'].astype(int)

    return df


def get_age_group(age: int) -> str:
    """5-летние возрастные группы: 0-4, 5-9, ..., 95-99, 100+."""
    if age == 100:
        return '100+'
    group_start = (age // 5) * 5
    return f'{group_start}-{group_start + 4}'


# ---------------------------------------------------------------------------
# Оформление графиков
# ---------------------------------------------------------------------------
def style_axes(ax, ylabel: str, title: str) -> None:
    """Общее оформление осей, подписей и тиков для графиков миграции."""
    ax.set_xlabel('Год', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=15, pad=12)
    ax.xaxis.set_major_locator(MultipleLocator(5))      # тики каждые 5 лет
    ax.grid(True, alpha=0.3, linewidth=0.7)


def finalize_figure(fig, path: Path) -> None:
    """Раскладка и сохранение графика в PNG, SVG и PDF.

    Заголовок сохраняется только в PNG; для векторных форматов (SVG, PDF),
    используемых в публикации, он отключается.
    """
    fig.tight_layout()
    stem = path.with_suffix('')
    # PNG — с заголовком
    fig.savefig(stem.with_suffix('.png'), bbox_inches='tight')
    # SVG и PDF — без заголовка
    for ax in fig.axes:
        ax.set_title('')
    fig.savefig(stem.with_suffix('.svg'), bbox_inches='tight')
    fig.savefig(stem.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f'  -> {stem}.[pdf|svg|png]')


def lineplot_migration(data: pd.DataFrame, y: str, path: Path,
                       ylabel: str, title: str, zero_line: bool = False) -> None:
    """Линейный график динамики миграции: hue — возрастная группа, style — пол."""
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.lineplot(
        data=data,
        x='year',
        y=y,
        hue='age_group',
        style='sex',
        markers=True,
        dashes=False,
        palette='tab10',
        linewidth=2.2,
        markersize=6,
        ax=ax,
    )

    if zero_line:
        ax.axhline(0, color='grey', linestyle='--', linewidth=1.2, alpha=0.8)

    style_axes(ax, ylabel, title)

    legend = ax.legend(
        title='Возрастная группа и пол',
        bbox_to_anchor=(1.02, 1),
        loc='upper left',
        fontsize=9,
        title_fontsize=10,
        frameon=True,
    )
    legend.get_title().set_ha('left')

    finalize_figure(fig, path)


# ---------------------------------------------------------------------------
# Чёрно-белая версия: миграционное сальдо, две панели сверху, третья по центру
# ---------------------------------------------------------------------------
# Пары возрастных групп: по две на каждую из трёх панелей
AGE_GROUP_PAIRS = [
    ('15-19', '20-24'),
    ('25-29', '30-34'),
    ('35-39', '40-44'),
]

# Пол кодируется маркером, возрастная группа — стилем линии
SEX_MARKERS = {'men': 'o', 'women': 's'}
SEX_LABELS = {'men': 'Мужчины', 'women': 'Женщины'}
GROUP_LINESTYLES = ('-', '--')
BW_COLOR = '#000000'


def net_by_age_bw_grid(net: pd.DataFrame, path: Path) -> None:
    """Чёрно-белая версия миграционного сальдо.

    Верхний ряд — две панели рядом, нижняя панель по центру.
    По две возрастные группы на панель; стиль линии кодирует возрастную
    группу, маркер — пол.
    """
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 4, hspace=0.32, wspace=0.28)
    axes = [
        fig.add_subplot(gs[0, 0:2]),
        fig.add_subplot(gs[0, 2:4]),
        fig.add_subplot(gs[1, 1:3]),
    ]
    for ax, pair in zip(axes, AGE_GROUP_PAIRS):
        for idx, group in enumerate(pair):
            for sex, marker in SEX_MARKERS.items():
                sub = (net[(net['age_group'] == group) & (net['sex'] == sex)]
                       .sort_values('year'))
                ax.plot(
                    sub['year'],
                    sub['net_migration'],
                    color=BW_COLOR,
                    linestyle=GROUP_LINESTYLES[idx],
                    marker=marker,
                    markersize=4,
                    linewidth=2.0,
                    label=f'{group}, {SEX_LABELS[sex]}',
                )
        ax.axhline(0, color='grey', linestyle=':', linewidth=1.0, alpha=0.8)
        ax.set_title(f'Возрастные группы {pair[0]} и {pair[1]}',
                     fontsize=13, pad=10)
        ax.set_xlabel('Год', fontsize=12)
        ax.set_ylabel('Миграционное сальдо', fontsize=11)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.grid(True, alpha=0.3, linewidth=0.7)
        ax.legend(loc='upper left', fontsize=9, ncol=2, frameon=True,
                  handlelength=3.4, handletextpad=0.8, columnspacing=1.2)
    finalize_figure(fig, path)


# ---------------------------------------------------------------------------
# Основной сценарий
# ---------------------------------------------------------------------------
def main() -> None:
    # 1. Загрузка и подготовка
    df = load_data(DATA_PATH, NROWS_SWE)
    df['age_group'] = df['age'].apply(get_age_group)

    print(f'Загружено строк данных (с заголовком): {NROWS_SWE + 1}')
    print(f'Повозрастных строк после исключения итоговых: {len(df)}')
    print(f'Период наблюдений: {df["year"].min()}–{df["year"].max()}')
    print(f'Типы наблюдений: {sorted(df["observations"].unique())}')
    print(f'Возрастные группы: {sorted(df["age_group"].unique())}')

    # 2. График 1: Inmigrations по годам, возрастным группам и полу
    inmigrations = (
        df[(df['observations'] == INMIG)
           & (df['age_group'].isin(AGE_GROUPS))]
        .groupby(['year', 'sex', 'age_group'], as_index=False)['Migration'].sum()
    )

    lineplot_migration(
        inmigrations,
        y='Migration',
        path=FIG_INMIG,
        ylabel='Количество иммигрантов',
        title='Динамика иммиграции (Inmigrations) по годам, '
              'возрастным группам и полу (Швеция)',
    )

    # 3. График 2: миграционное сальдо (Inmigrations - Outmigrations)
    net = (
        df[df['observations'].isin([INMIG, OUTMIG])]
        .groupby(['year', 'sex', 'age_group', 'observations'], as_index=False)
        ['Migration'].sum()
        .pivot_table(index=['year', 'sex', 'age_group'],
                     columns='observations',
                     values='Migration',
                     aggfunc='sum', fill_value=0)
        .reset_index()
    )
    net['net_migration'] = net[INMIG] - net[OUTMIG]
    net = net[net['age_group'].isin(AGE_GROUPS)]

    lineplot_migration(
        net,
        y='net_migration',
        path=FIG_NET,
        ylabel='Миграционное сальдо (Inmigrations − Outmigrations)',
        title='Динамика миграционного сальдо по годам, '
              'возрастным группам и полу (Швеция)',
        zero_line=True,
    )

    # 4. Чёрно-белая версия сальдо: сетка 3x1, по две возрастные группы
    net_by_age_bw_grid(net, FIG_NET_BW)

    # Контроль целостности: полное сальдо по всем возрастам
    # должно совпадать с показателем "Excess of Immigration"
    full_net = (
        df[df['observations'].isin([INMIG, OUTMIG])]
        .groupby(['year', 'sex', 'observations'], as_index=False)['Migration'].sum()
        .pivot_table(index=['year', 'sex'], columns='observations',
                     values='Migration', aggfunc='sum', fill_value=0)
        .reset_index()
    )
    full_net['net_all_ages'] = full_net[INMIG] - full_net[OUTMIG]

    excess = (
        df[df['observations'] == 'Excess of Immigration']
        .groupby(['year', 'sex'], as_index=False)['Migration'].sum()
        .rename(columns={'Migration': 'excess'})
    )
    check = full_net.merge(excess, on=['year', 'sex'])
    check['diff'] = (check['net_all_ages'] - check['excess']).abs()
    print(f'\nКонтроль целостности: максимальное расхождение полного сальдо '
          f'с показателем "Excess of Immigration": {int(check["diff"].max())}')

    # Контрольная сводка по последнему году данных
    last_year = int(df['year'].max())
    summary = net[net['year'] == last_year].sort_values(
        ['age_group', 'sex'], key=lambda s: s.astype(str))
    print(f'\nМиграционное сальдо за {last_year} г. по возрастным группам:')
    print(summary.pivot_table(index='age_group', columns='sex',
                              values='net_migration'))

    print('\nГотово. Графики сохранены в папку images/migration/.')


if __name__ == '__main__':
    main()