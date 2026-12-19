#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Анализ повозрастных коэффициентов рождаемости (Human Fertility Database, Швеция и Норвегия).

Данные: data/raw/asfrTRbo.txt
  Period fertility rates by calendar year, age, birth cohort and birth order
  (Lexis triangles). Заголовок начинается с 3-й строки; разделитель — пробелы.

Разделы:
#  1. Загрузка данных и отбор по Швеции (Code = 'SWE') и Норвегии (Code = 'NOR').
#  2. Периодные показатели:
#      2.1 TFR и средний возраст материнства по годам;
#      2.2 TFR и средний возраст материнства по очередности рождения (1, 2, 3, 4, 5p);
#      2.3 ASFR по возрастным группам 15-19 ... 50-54.
#  3. Интервалы между рождениями (когортный подход, A1+B1+C1+D1+E1):
#      3.1-3.3 средний интервал для завершённых когорт (MAB_{k+1} - MAB_k);
#      3.4 распределение интервала 1-2 для матерей, родивших 1-го ребёнка
#          в 1980, 1985, 1990, 2000, 2010 гг.;
#      3.5-3.7 динамика отношений числа рождений с интервалом в заданном
#          диапазоне к числу рождений с интервалом 3-4 (периодный подход).
#  4. Когортный анализ (CFR):
#      4.1 CFR 2-го и 3-го ребёнка для когорт 1955, 1960, 1965, 1970, 1975
#          (Швеция и Норвегия);
#      4.2 динамика периодной разницы среднего возраста матери при рождении
#          2-го и 1-го ребёнка (MAB2 - MAB1) по годам (Швеция и Норвегия).
#
# Оформление графиков — публикационный house style figures4papers
# (scientific-figure-making/references/design-theory.md):
#   шрифт Arial/Helvetica с поддержкой кириллицы, кегль 15, оси без верхней и
#   правой рамки, легенды без рамки, минимальная горизонтальная сетка,
#   палитра blue/green/red/neutral, явные пределы оси Y, экспорт PDF dpi=300
#   с редактируемым текстом (pdf.fonttype=42).
#
# Все графики сохраняются в формате PDF в папку figures/.
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.lines import Line2D

# Корректный вывод кириллицы в консоли Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

# ---------------------------------------------------------------------------
# Конфигурация
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent
DATA_PATH = BASE_DIR / 'data' / 'asfrTRbo.txt'
FIG_DIR = ROOT_DIR / 'images' / 'hfd-asfr'
FIG_DIR.mkdir(parents=True, exist_ok=True)

COLS = ['ASFR', 'ASFR1', 'ASFR2', 'ASFR3', 'ASFR4', 'ASFR5p']
ORDER_COLS = ['ASFR1', 'ASFR2', 'ASFR3', 'ASFR4', 'ASFR5p']
ORDER_LABELS = ['1', '2', '3', '4', '5p']

# Диапазоны интервалов между рождениями, полуоткрытые [lo, hi)
RANGES = [
    (0.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0),
    (3.0, 4.0), (4.0, 6.0), (6.0, 8.0), (8.0, np.inf),
]
RANGE_LABELS = ['0-1.5', '1.5-2', '2-2.5', '2.5-3', '3-4', '4-6', '6-8', '8+']
REF_RANGE = (3.0, 4.0)   # базовый диапазон для отношений
REF_LABEL = '3-4'

# Возрастные группы для раздела 2.3
AGE_GROUPS = ['15-19', '20-24', '25-29', '30-34', '35-39', '40-44', '45-49', '50-54']

# Завершённость когорт для 3.1-3.3: женщины старше 50 лет к последнему году данных
COMPLETED_AGE = 50
# Когорты с полным покрытием возрастов (данные с 1970 г. => когорты >= 1958)
COHORT_MIN = 1958

# Годы, для которых строится распределение интервала (3.4)
TARGET_YEARS = [1980, 1985, 1990, 2000, 2010]

# Когорты для когортного анализа CFR (4.1)
TARGET_COHORTS = [1955, 1960, 1965, 1970, 1975]
# Когорта, не полностью покрытая возрастами (данные оканчиваются 2024 г.)
INCOMPLETE_COHORT = 1975

# ---------------------------------------------------------------------------
# Оформление: публикационный стиль figures4papers
# ---------------------------------------------------------------------------
# Единый пресет (design-theory.md, раздел 8)
PUBLICATION_RCPARAMS = {
    'font.family': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
    'font.size': 15,
    'axes.labelsize': 16,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 13,
    'axes.spines.right': False,
    'axes.spines.top': False,
    'axes.linewidth': 2.0,
    'axes.edgecolor': '#272727',
    'axes.labelcolor': '#272727',
    'xtick.color': '#272727',
    'ytick.color': '#272727',
    'legend.frameon': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.unicode_minus': False,
}
plt.rcParams.update(PUBLICATION_RCPARAMS)

# Палитра и семантика цветов (design-theory.md, раздел 9)
PALETTE = {
    'blue_main': '#0F4D92',       # ключевой ряд (TFR, Швеция, 1-й ребёнок)
    'blue_secondary': '#3775BA',  # вспомогательный синий (2-й ребёнок)
    'green_1': '#DDF3DE',
    'green_2': '#AADCA9',
    'green_3': '#8BCF8B',
    'red_1': '#F6CFCB',
    'red_2': '#E9A6A1',
    'red_strong': '#B64342',      # контрастный ряд (MAB, Норвегия, 5+)
    'neutral': '#CFCECE',         # сетка
    'gray': '#767676',            # опорные линии
    'dark': '#272727',            # текст, чёрные хэндлы легенды
    'highlight': '#FFD700',
    'teal': '#42949E',
    'violet': '#9A4D8E',
}

# Контрастная colorblind-safe палитра для категориальных шкал (Okabe-Ito;
# жёлтый заменён на коричневый ради контраста при печати на белом фоне).
CONTRAST_COLORS = [
    '#0072B2',  # синий
    '#D55E00',  # вермильон
    '#009E73',  # зелёный
    '#CC79A7',  # пурпурный
    '#E69F00',  # оранжевый
    '#56B4E9',  # голубой
    '#8C564B',  # коричневый
    '#000000',  # чёрный
]

# Цвета очередности рождения (1, 2, 3, 4, 5p) — контрастная шкала
ORDER_COLORS = CONTRAST_COLORS[:len(ORDER_LABELS)]

# Цвета возрастных групп 15-19 ... 50-54 — контрастная шкала на 8 групп
AGE_COLORS = CONTRAST_COLORS[:len(AGE_GROUPS)]

LINE_WIDTH = 2.5
GRID_KWARGS = dict(axis='y', color=PALETTE['neutral'], linewidth=0.8, alpha=0.6)


# ---------------------------------------------------------------------------
# Вспомогательные функции оформления
# ---------------------------------------------------------------------------
def fmt_number(value, decimals=1):
    """Число в русской типографике: пробел между разрядами, запятая в дробях."""
    text = f'{value:,.{decimals}f}'
    return text.replace(',', ' ').replace('.', ',')


def comma_formatter(decimals=1):
    """FuncFormatter с русской десятичной запятой."""
    return mticker.FuncFormatter(lambda x, _: fmt_number(x, decimals))


def new_axes(figsize=(10, 6)):
    """Фигура и оси в публикационном стиле (без верхней/правой рамки)."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, **GRID_KWARGS)
    ax.set_axisbelow(True)
    return fig, ax


def show_right_spine(ax):
    """Показать правую рамку twin-оси.

    Без рамки тики «висят» в воздухе и читаются как знак минус перед числом
    (например, «-27,0» вместо «27,0»).
    """
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(True)
    ax.spines['right'].set_linewidth(2.0)
    ax.spines['right'].set_color(PALETTE['dark'])


def tighten_y(ax, *series, pad=0.05):
    """Явные пределы оси Y по данным с небольшим запасом (design-theory, п. 4)."""
    values = np.concatenate([np.asarray(s, dtype=float).ravel() for s in series])
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    low, high = float(values.min()), float(values.max())
    span = high - low
    if span == 0:
        span = abs(high) if high else 1.0
    ax.set_ylim(low - span * pad, high + span * pad)


def style_xaxis(ax, series, step=10):
    """Ограничить ось X по данным и задать редкие подписи годов."""
    start, stop = int(series.index.min()), int(series.index.max())
    ax.set_xlim(start - 1, stop + 1)
    ax.set_xticks(np.arange(start // step * step, stop + 1, step))


def plot_series(ax, series, label, color, linestyle='-',
                linewidth=LINE_WIDTH, **kwargs):
    """Линия временного ряда с едиными параметрами стиля."""
    return ax.plot(series.index, series.values, label=label, color=color,
                   linestyle=linestyle, linewidth=linewidth,
                   solid_capstyle='round', **kwargs)


def save_fig(fig, filename):
    """Сохранить фигуру в PDF и закрыть её."""
    # Оси, созданные twinx()/add_axes(), формально несовместимы с tight_layout
    # (matplotlib выдаёт UserWarning, хотя положение осей совпадает с базовой).
    with warnings.catch_warnings():
        warnings.filterwarnings(
            'ignore', message='.*not compatible with tight_layout.*')
        fig.tight_layout(pad=2)
    path = FIG_DIR / filename
    fig.savefig(path, bbox_inches='tight', pad_inches=0.05)
    plt.close(fig)
    print(f'Сохранён: {path}')

# ---------------------------------------------------------------------------
# 1. Загрузка данных
# ---------------------------------------------------------------------------
# Заголовок начинается с 3-й строки (skiprows=2). Разделитель — пробелы
# (в файле фактически 3-6 пробелов, поэтому используем регулярное выражение \s+).
df = pd.read_csv(DATA_PATH, sep=r'\s+', skiprows=2)
df.columns = ['Code', 'Year', 'Age', 'Cohort'] + COLS

# 1.2 Загрузка и подготовка данных по странам

# Парсинг возраста: '12-' -> 12, '55+' -> 55, остальные — целые
def parse_age(a):
    if a == '12-':
        return 12
    if a == '55+':
        return 55
    return int(a)

def load_country(code):
    """Отбор данных по коду страны и подготовка (возраст, когорта, вес)."""
    d = df[df['Code'] == code].copy()
    d['age'] = d['Age'].map(parse_age)
    d['Cohort'] = pd.to_numeric(d['Cohort'], errors='coerce')
    for col in COLS:
        d[col] = pd.to_numeric(d[col], errors='coerce')

    # Дробный возраст из треугольников Лексиса:
    #   когорта Year - Age     -> возраст a + 0.25 (рождения в 1-й половине года)
    #   когорта Year - Age - 1 -> возраст a + 0.75 (рождения во 2-й половине года)
    #   строки без когорты (12-, 55+) -> целый возраст
    d['age_frac'] = d['age'].astype(float)
    mask_upper = d['Cohort'] == d['Year'] - d['age']        # когорта Year - Age
    mask_lower = d['Cohort'] == d['Year'] - d['age'] - 1    # когорта Year - Age - 1
    d.loc[mask_upper, 'age_frac'] = d.loc[mask_upper, 'age'] + 0.25
    d.loc[mask_lower, 'age_frac'] = d.loc[mask_lower, 'age'] + 0.75

    # Вес для периодных показателей: ставки треугольников Лексиса рассчитаны на
    # половину года экспозиции ("двойные" ставки), поэтому для периодных ASFR их
    # берут с весом 0.5; строки 12-/55+ (без когорты) — с весом 1.
    d['weight'] = np.where(d['Cohort'].notna(), 0.5, 1.0)
    return d

swe = load_country('SWE')
nor = load_country('NOR')

print(f'Загружено строк всего: {len(df)}, по Швеции: {len(swe)}, '
      f'по Норвегии: {len(nor)}')
print(f'Годы: Швеция {swe["Year"].min()}-{swe["Year"].max()}, '
      f'Норвегия {nor["Year"].min()}-{nor["Year"].max()}\n')

# ---------------------------------------------------------------------------
# 2. Периодные показатели
# ---------------------------------------------------------------------------

# --- 2.1 TFR и средний возраст материнства по годам -------------------------
tfr = (swe['ASFR'] * swe['weight']).groupby(swe['Year']).sum()
mab = ((swe['age_frac'] * swe['ASFR'] * swe['weight'])
       .groupby(swe['Year']).sum() / tfr)

fig, ax1 = new_axes(figsize=(10, 6))
plot_series(ax1, tfr, 'TFR', PALETTE['blue_main'])
ax1.set_xlabel('Год')
ax1.set_ylabel('TFR (суммарный коэффициент рождаемости)',
               color=PALETTE['blue_main'])
ax1.tick_params(axis='y', colors=PALETTE['blue_main'])
ax1.yaxis.set_major_formatter(comma_formatter(2))
tighten_y(ax1, tfr)
style_xaxis(ax1, tfr)

ax2 = ax1.twinx()
show_right_spine(ax2)
ax2.plot(mab.index, mab.values, color=PALETTE['red_strong'],
         linewidth=LINE_WIDTH, linestyle='--', solid_capstyle='round')
ax2.set_ylabel('Средний возраст материнства, лет',
               color=PALETTE['red_strong'])
ax2.tick_params(axis='y', colors=PALETTE['red_strong'])
ax2.yaxis.set_major_formatter(comma_formatter(1))
tighten_y(ax2, mab)
save_fig(fig, 'fig2_1_tfr_mab.pdf')

# --- 2.2 TFR и средний возраст материнства по очередностям рождения ---------
def compute_mab_by_order(d):
    """Средний возраст материнства по очередности рождения (периодный)."""
    return pd.DataFrame({
        col: (d['age_frac'] * d[col] * d['weight']).groupby(d['Year']).sum()
             / (d[col] * d['weight']).groupby(d['Year']).sum()
        for col in ORDER_COLS
    })

asfr_order_weighted = swe[ORDER_COLS].mul(swe['weight'], axis=0)
tfr_by_order = asfr_order_weighted.groupby(swe['Year']).sum()
mab_by_order = compute_mab_by_order(swe)

# Легенда вынесена в отдельную панель над полем графика (common-patterns.md,
# dedicated legend panel): 10 линий не должны перекрывать данные.
fig = plt.figure(figsize=(12, 8.2))
gs = fig.add_gridspec(2, 1, height_ratios=[1.6, 10.0], hspace=0.05)
ax_leg = fig.add_subplot(gs[0])
ax_leg.set_axis_off()
ax1 = fig.add_subplot(gs[1])
ax2 = ax1.twinx()
show_right_spine(ax2)
ax1.grid(True, **GRID_KWARGS)
ax1.set_axisbelow(True)

# Сплошные линии — TFR (левая ось), пунктирные — MAB (правая ось),
# цвет кодирует очередность рождения.
for i, col in enumerate(ORDER_COLS):
    plot_series(ax1, tfr_by_order[col], ORDER_LABELS[i], ORDER_COLORS[i])
for i, col in enumerate(ORDER_COLS):
    plot_series(ax2, mab_by_order[col], ORDER_LABELS[i], ORDER_COLORS[i],
                linestyle='--')

ax1.set_xlabel('Год')
ax1.set_ylabel('TFR по очередности рождения')
ax2.set_ylabel('Средний возраст материнства, лет')
ax1.yaxis.set_major_formatter(comma_formatter(2))
ax2.yaxis.set_major_formatter(comma_formatter(1))
tighten_y(ax1, tfr_by_order.values.T)
tighten_y(ax2, mab_by_order.values.T)
style_xaxis(ax1, tfr_by_order)

# Блок 1: цвета = очередность рождения (только цифры, без слова «очередность»)
order_handles = [
    Line2D([], [], color=ORDER_COLORS[i], linewidth=LINE_WIDTH,
           solid_capstyle='round', label=ORDER_LABELS[i])
    for i in range(len(ORDER_COLS))
]
leg_order = ax_leg.legend(handles=order_handles, title='Очередность', ncol=5,
                          loc='upper left', bbox_to_anchor=(0.0, 1.0),
                          borderaxespad=0.0, handlelength=2.2,
                          columnspacing=1.6, title_fontsize=13,
                          alignment='left')
ax_leg.add_artist(leg_order)

# Блок 2: тип линии = показатель (TFR — сплошная, MAB — пунктирная)
style_handles = [
    Line2D([], [], color=PALETTE['dark'], linewidth=LINE_WIDTH,
           linestyle='-', label='TFR'),
    Line2D([], [], color=PALETTE['dark'], linewidth=LINE_WIDTH,
           linestyle='--', label='MAB'),
]
ax_leg.legend(handles=style_handles, ncol=2, loc='lower left',
              bbox_to_anchor=(0.0, 0.0), borderaxespad=0.0,
              handlelength=2.2, columnspacing=1.6)
save_fig(fig, 'fig2_2_tfr_mab_by_order.pdf')

# --- 2.3 ASFR по возрастным группам 15-19 ... 50-54 -------------------------
def age_group(a):
    """Возрастная группа: возраст < 15 -> 15-19, возраст > 55 -> 50-54."""
    if a < 15:
        return '15-19'
    if a > 54:
        return '50-54'
    lo = (a // 5) * 5
    return f'{lo}-{lo + 4}'

swe['age_group'] = swe['age'].map(age_group)
asfr_groups = (swe['ASFR'] * swe['weight']).groupby(
    [swe['Year'], swe['age_group']]
).sum().unstack()[AGE_GROUPS]

fig, ax = new_axes(figsize=(12, 7))
for i, g in enumerate(AGE_GROUPS):
    plot_series(ax, asfr_groups[g], g, AGE_COLORS[i])
ax.set_xlabel('Год')
ax.set_ylabel('ASFR')
ax.yaxis.set_major_formatter(comma_formatter(2))
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), ncol=4,
          borderaxespad=0.0, handlelength=1.8, columnspacing=1.6,
          title='Возрастная группа', title_fontsize=13, alignment='left')
tighten_y(ax, asfr_groups.values.T)
style_xaxis(ax, asfr_groups)
save_fig(fig, 'fig2_3_asfr_age_groups.pdf')

print(f'\nКонтрольные значения TFR: '
      f'1970 = {tfr.loc[1970]:.2f}, 1980 = {tfr.loc[1980]:.2f}, '
      f'1990 = {tfr.loc[1990]:.2f}, 2000 = {tfr.loc[2000]:.2f}, '
      f'2010 = {tfr.loc[2010]:.2f}, 2023 = {tfr.loc[2023]:.2f}\n')


# ---------------------------------------------------------------------------
# 4. Когортный анализ (CFR)
# ---------------------------------------------------------------------------

# --- 4.1 CFR 2-го и 3-го ребёнка для когорт 1955-1975 -----------------------
# Когортный CFR очередности k: сумма ASFRk с весом 0.5 по всем треугольникам
# Лексиса когорты (строки 12-/55+ без когорты в сумму не попадают).
# Когорты 1955-1970 полностью покрыты возрастами до 55+; когорта 1975 в 2024 г.
# имеет возраст 49, поэтому формально не завершена (вклад рождаемости в 50+
# пренебрежимо мал, но на графике это отмечено).
def cohort_cfr(d, order_col):
    """Когортный CFR очередности order_col для целевых когорт."""
    sub = d[d['Cohort'].isin(TARGET_COHORTS)]
    return (sub[order_col] * sub['weight']).groupby(sub['Cohort']).sum()

cfr2_swe = cohort_cfr(swe, 'ASFR2')
cfr3_swe = cohort_cfr(swe, 'ASFR3')
cfr2_nor = cohort_cfr(nor, 'ASFR2')
cfr3_nor = cohort_cfr(nor, 'ASFR3')

fig, ax = new_axes(figsize=(10, 6))
plot_series(ax, cfr2_swe, 'Швеция, $CFR_2$', PALETTE['blue_main'])
plot_series(ax, cfr3_swe, 'Швеция, $CFR_3$', PALETTE['blue_main'],
            linestyle='--')
plot_series(ax, cfr2_nor, 'Норвегия, $CFR_2$', PALETTE['red_strong'])
plot_series(ax, cfr3_nor, 'Норвегия, $CFR_3$', PALETTE['red_strong'],
            linestyle='--')
# Пометка незавершённой когорты: звёздочка над маркером и пояснение в легенде
# ax.annotate('*', xy=(INCOMPLETE_COHORT, cfr2_swe.loc[INCOMPLETE_COHORT]),
#            xytext=(0, 14), textcoords='offset points', fontsize=14,
#            ha='center', fontweight='bold')
# ax.plot([], [], ' ',
#        label=f'* когорта {INCOMPLETE_COHORT} не завершена (возраст 50+ вне данных)')
ax.set_xlabel('Когорта')
ax.set_ylabel('КР')
ax.set_xticks(TARGET_COHORTS)
ax.set_xlim(min(TARGET_COHORTS) - 3, max(TARGET_COHORTS) + 3)
ax.yaxis.set_major_formatter(comma_formatter(2))
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), ncol=4,
          borderaxespad=0.0, handlelength=2.2, columnspacing=1.6)
tighten_y(ax, cfr2_swe.values, cfr3_swe.values,
          cfr2_nor.values, cfr3_nor.values)
save_fig(fig, 'fig4_1_cfr2_3_by_cohort.pdf')

# --- 4.2 Динамика разницы MAB2 - MAB1 по годам ------------------------------
# Периодная разница среднего возраста матери при рождении 2-го и 1-го ребёнка,
# на основе mab_by_order из раздела 2.2. Включает композиционный эффект
# смешения когорт, свойственный периодным показателям по очередности.
mab_by_order_nor = compute_mab_by_order(nor)
mab_diff = mab_by_order['ASFR2'] - mab_by_order['ASFR1']
mab_diff_nor = mab_by_order_nor['ASFR2'] - mab_by_order_nor['ASFR1']

fig, ax = new_axes(figsize=(10, 6))
plot_series(ax, mab_diff, 'Швеция', PALETTE['blue_main'])
plot_series(ax, mab_diff_nor, 'Норвегия', PALETTE['red_strong'])
ax.set_xlabel('Год')
ax.set_ylabel(r'$\mathrm{MAB}_2 - \mathrm{MAB}_1$, лет')
ax.yaxis.set_major_formatter(comma_formatter(1))
ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), ncol=2,
          borderaxespad=0.0, handlelength=2.2, columnspacing=1.6)
tighten_y(ax, mab_diff.values, mab_diff_nor.values)
style_xaxis(ax, mab_diff)
save_fig(fig, 'fig4_2_mab_age_diff_2_1.pdf')

print('\nКогортный CFR (раздел 4.1):')
print(pd.DataFrame({
    'CFR2 Швеция': cfr2_swe, 'CFR3 Швеция': cfr3_swe,
    'CFR2 Норвегия': cfr2_nor, 'CFR3 Норвегия': cfr3_nor,
}).round(3).to_string())
print(f'\nРазница MAB2 - MAB1 (Швеция): 1970 = {mab_diff.loc[1970]:.2f}, '
      f'2024 = {mab_diff.loc[2024]:.2f}, средняя = {mab_diff.mean():.2f}')
print(f'Разница MAB2 - MAB1 (Норвегия): 1970 = {mab_diff_nor.loc[1970]:.2f}, '
      f'2024 = {mab_diff_nor.loc[2024]:.2f}, средняя = {mab_diff_nor.mean():.2f}\n')
