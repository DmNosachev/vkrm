# -*- coding: utf-8 -*-
"""
Анализ демографической статистики Швеции (1960–2025).

Источник данных: data/tab8samdrag2025_mars_ny.csv
  - разделитель ';', показатели в строках, годы в столбцах (в обратном порядке),
  - пропуски обозначены '..'.

Оформление графиков следует публикационному стилю репозитория figures4papers
(scientific-figure-making/references/design-theory.md):
  - шрифт Arial/Helvetica с поддержкой кириллицы, кегль 15, толщина осей 2;
  - верхняя и правая рамки скрыты, легенды без рамки, сетка минимальная;
  - палитра blue/green/red/neutral, явные пределы оси Y;
  - экспорт PDF с dpi=300 и pdf.fonttype=42 (редактируемый текст).

Все графики сохраняются в images/gen-stats/ в форматах PNG, SVG и PDF.
Заголовок сохраняется только в PNG; для SVG и PDF он отключается.
Подписи осей — на русском языке, общие заголовки отсутствуют.
"""

import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---------------------------------------------------------------------------
# Настройки: house style figures4papers
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join('data', 'tab8samdrag2025_mars_ny.csv')
# Результаты пишутся в images/gen-stats/ (путь относительно каталога code/)
OUT_DIR = os.path.join('..', 'images', 'gen-stats')

os.makedirs(OUT_DIR, exist_ok=True)

# Единый пресет публикационного стиля (design-theory.md, раздел 8)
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
    'blue_main': '#0F4D92',      # ключевой ряд: население, рождения, иммиграция
    'blue_secondary': '#3775BA',  # вспомогательный синий
    'green_1': '#DDF3DE',
    'green_2': '#AADCA9',
    'green_3': '#8BCF8B',
    'red_1': '#F6CFCB',
    'red_2': '#E9A6A1',
    'red_strong': '#B64342',     # контраст: смерти, женщины, разводы, эмиграция
    'neutral': '#CFCECE',
    'gray': '#767676',
    'dark': '#272727',
    'highlight': '#FFD700',
    'teal': '#42949E',
    'violet': '#9A4D8E',
}

LINE_WIDTH = 2.5
GRID_KWARGS = dict(axis='y', color=PALETTE['neutral'], linewidth=0.8, alpha=0.6)

# ---------------------------------------------------------------------------
# Загрузка и подготовка данных
# ---------------------------------------------------------------------------
# Показатели в строках, годы в столбцах (2025 -> 1960), пропуски '..' -> NaN
raw = pd.read_csv(DATA_PATH, sep=';', index_col=0, na_values='..', encoding='utf-8-sig')

# Транспонируем: строки = годы, столбцы = показатели
df = raw.T
df.index = df.index.astype(int)   # годы как целые числа
df = df.sort_index()              # по возрастанию: 1960 -> 2025

YEARS = df.index
YEAR_MIN = int(YEARS.min())
YEAR_MAX = int(YEARS.max())

# ---------------------------------------------------------------------------
# Вспомогательные функции
# ---------------------------------------------------------------------------
def fmt_number(value, decimals=0):
    """Число в русской типографике: пробел между разрядами, запятая в дробях."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ''
    text = f'{value:,.{decimals}f}'
    text = text.replace(',', ' ')       # разделитель тысяч -> пробел
    return text.replace('.', ',')       # десятичная точка -> запятая


def comma_formatter(decimals=1):
    """FuncFormatter с русской десятичной запятой."""
    return mticker.FuncFormatter(lambda x, _: fmt_number(x, decimals))


def integer_formatter():
    """FuncFormatter для целых чисел: 10 000 без дробной части."""
    return mticker.FuncFormatter(lambda x, _: fmt_number(x, 0))


def millions(x, _):
    """Формат подписей оси Y: значения в миллионах."""
    return fmt_number(x / 1e6, 1) + ' млн'


def new_axes(figsize=(10, 6)):
    """Создать фигуру и оси в публикационном стиле."""
    fig, ax = plt.subplots(figsize=figsize)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, **GRID_KWARGS)
    ax.set_axisbelow(True)
    return fig, ax


def tighten_y(ax, *series, pad=0.05, include_zero=False):
    """Явные пределы оси Y по данным с небольшим запасом (design-theory, п. 4)."""
    chunks = [np.asarray(s, dtype=float).ravel() for s in series]
    values = np.concatenate(chunks)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return
    low, high = float(values.min()), float(values.max())
    if include_zero:
        low, high = min(low, 0.0), max(high, 0.0)
    span = high - low
    if span == 0:
        span = abs(high) if high else 1.0
    ax.set_ylim(low - span * pad, high + span * pad)


def style_xaxis(ax, start=YEAR_MIN, stop=YEAR_MAX, step=10):
    """Ограничить ось X и задать редкие подписи годов."""
    ax.set_xlim(start - 1, stop + 1)
    ax.set_xticks(np.arange(start, stop + 1, step))


def plot_series(ax, values, label, color, linestyle='-', linewidth=LINE_WIDTH, **kwargs):
    """Линия временного ряда с едиными параметрами стиля."""
    return ax.plot(YEARS, values, label=label, color=color, linestyle=linestyle,
                   linewidth=linewidth, solid_capstyle='round', **kwargs)


def zero_line(ax):
    """Опорная линия нуля."""
    ax.axhline(0, color=PALETTE['dark'], linewidth=1.0, zorder=1)


def legend_above(ax, ncol=3):
    """Легенда без рамки над полем графика — чтобы не перекрывать данные."""
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.02), ncol=ncol,
              borderaxespad=0.0, handlelength=1.8, columnspacing=1.4)


def _clear_titles(fig):
    """Временно скрыть заголовки осей и suptitle (для PDF/SVG)."""
    for ax in fig.axes:
        title = ax.get_title()
        if title:
            ax._saved_title = title
            ax.set_title('')
    suptitle = getattr(fig, '_suptitle', None)
    if suptitle is not None and suptitle.get_text():
        fig._saved_suptitle = suptitle.get_text()
        suptitle.set_text('')


def _restore_titles(fig):
    """Вернуть заголовки, скрытые функцией _clear_titles."""
    for ax in fig.axes:
        if hasattr(ax, '_saved_title'):
            ax.set_title(ax._saved_title)
            del ax._saved_title
    if hasattr(fig, '_saved_suptitle'):
        fig._suptitle.set_text(fig._saved_suptitle)
        del fig._saved_suptitle


def save_fig(fig, filename):
    """Сохранить фигуру в PNG, SVG и PDF и закрыть её.

    Заголовок сохраняется только в PNG; для векторных форматов (SVG, PDF),
    используемых в публикации, он отключается.
    """
    fig.tight_layout(pad=2)
    stem = os.path.splitext(filename)[0]
    base = os.path.join(OUT_DIR, stem)
    # PNG — с заголовком
    fig.savefig(base + '.png', bbox_inches='tight', pad_inches=0.05)
    # SVG и PDF — без заголовка
    _clear_titles(fig)
    fig.savefig(base + '.svg', bbox_inches='tight', pad_inches=0.05)
    fig.savefig(base + '.pdf', bbox_inches='tight', pad_inches=0.05)
    _restore_titles(fig)
    plt.close(fig)
    print(f'Сохранено: {base}.[pdf|svg|png]')


# ---------------------------------------------------------------------------
# 1. Динамика общей численности населения
# ---------------------------------------------------------------------------
def figure_population(bw=False):
    """Динамика численности населения (цветная или чёрно-белая версия)."""
    color = PALETTE['dark'] if bw else PALETTE['blue_main']
    fig, ax = new_axes()
    plot_series(ax, df['Population'], 'Численность населения', color)
    ax.set_xlabel('Год')
    ax.set_ylabel('Численность населения, человек')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(millions))
    tighten_y(ax, df['Population'])
    style_xaxis(ax)
    return fig


save_fig(figure_population(), '01_population.pdf')
save_fig(figure_population(bw=True), '01_population_bw.pdf')

# ---------------------------------------------------------------------------
# 2. Численность мужчин и женщин (с заливкой разницы)
# ---------------------------------------------------------------------------
men = df['Men']
women = df['Women']

fig, ax = new_axes()
plot_series(ax, men, 'Мужчины', PALETTE['blue_main'])
plot_series(ax, women, 'Женщины', PALETTE['red_strong'])
ax.fill_between(YEARS, men, women, color=PALETTE['neutral'], alpha=0.45,
                linewidth=0, label='Разница (женщины − мужчины)')
ax.set_xlabel('Год')
ax.set_ylabel('Численность, человек')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(millions))
tighten_y(ax, men, women)
style_xaxis(ax)
ax.legend(loc='upper left')
save_fig(fig, '02_men_women.pdf')

# ---------------------------------------------------------------------------
# 3. Рождения и смерти
# ---------------------------------------------------------------------------
fig, ax = new_axes()
plot_series(ax, df['Births'], 'Рождения', PALETTE['blue_main'])
plot_series(ax, df['Deaths'], 'Смерти', PALETTE['red_strong'])
ax.set_xlabel('Год')
ax.set_ylabel('Число событий, человек')
ax.yaxis.set_major_formatter(integer_formatter())
tighten_y(ax, df['Births'], df['Deaths'])
style_xaxis(ax)
ax.legend(loc='upper right')
save_fig(fig, '03_births_deaths.pdf')

# ---------------------------------------------------------------------------
# 4. Иммиграция и эмиграция
# ---------------------------------------------------------------------------
def figure_migration(bw=False):
    """Иммиграция и эмиграция (цветная или чёрно-белая версия)."""
    fig, ax = new_axes()
    if bw:
        plot_series(ax, df['In-migration'], 'Иммиграция', PALETTE['dark'],
                    linestyle='-')
        plot_series(ax, df['Out-migration'], 'Эмиграция', PALETTE['dark'],
                    linestyle='--')
    else:
        plot_series(ax, df['In-migration'], 'Иммиграция', PALETTE['blue_main'])
        plot_series(ax, df['Out-migration'], 'Эмиграция', PALETTE['violet'])
    ax.set_xlabel('Год')
    ax.set_ylabel('Число человек')
    ax.yaxis.set_major_formatter(integer_formatter())
    tighten_y(ax, df['In-migration'], df['Out-migration'])
    style_xaxis(ax)
    ax.legend(loc='upper left')
    return fig


save_fig(figure_migration(), '04_migration.pdf')
save_fig(figure_migration(bw=True), '04_migration_bw.pdf')

# ---------------------------------------------------------------------------
# 5. Относительные возрастные показатели
# ---------------------------------------------------------------------------
fig, ax = new_axes()
plot_series(ax, df['Persons aged 0-17 years in % of total population'],
            '0–17 лет', PALETTE['teal'])
plot_series(ax, df['Persons aged 65 years and above in % of total population'],
            '65 лет и старше', PALETTE['red_strong'])
plot_series(ax, df['Persons aged 70 years and above in % of total population'],
            '70 лет и старше', PALETTE['violet'])
ax.set_xlabel('Год')
ax.set_ylabel('Доля от общей численности населения, %')
ax.yaxis.set_major_formatter(comma_formatter(0))
tighten_y(ax, df['Persons aged 0-17 years in % of total population'],
          df['Persons aged 65 years and above in % of total population'],
          df['Persons aged 70 years and above in % of total population'])
style_xaxis(ax)
ax.legend(loc='upper left')
save_fig(fig, '05_age_shares.pdf')

# ---------------------------------------------------------------------------
# 6. Лица, получившие гражданство Швеции
# ---------------------------------------------------------------------------
fig, ax = new_axes()
plot_series(ax, df['Persons who became Swedish citizens'],
            'Получили гражданство Швеции', PALETTE['blue_main'])
ax.set_xlabel('Год')
ax.set_ylabel('Число человек')
ax.yaxis.set_major_formatter(integer_formatter())
tighten_y(ax, df['Persons who became Swedish citizens'], include_zero=True)
style_xaxis(ax)
save_fig(fig, '06_new_citizens.pdf')

# ---------------------------------------------------------------------------
# 6.1. Доля получивших гражданство в населении и среди иностранных граждан
# ---------------------------------------------------------------------------
new_citizens = df['Persons who became Swedish citizens']
share_in_population = new_citizens / df['Population'] * 100
share_in_foreign = new_citizens / df['Foreign citizens'] * 100

fig, ax = new_axes()
plot_series(ax, share_in_population, 'Доля в общей численности населения',
            PALETTE['blue_main'])
plot_series(ax, share_in_foreign, 'Доля среди иностранных граждан',
            PALETTE['red_strong'])
ax.set_xlabel('Год')
ax.set_ylabel('Доля, %')
ax.yaxis.set_major_formatter(comma_formatter(0))
tighten_y(ax, share_in_population, share_in_foreign, include_zero=True)
style_xaxis(ax)
ax.legend(loc='upper left')
save_fig(fig, '06_1_new_citizens_share.pdf')

# ---------------------------------------------------------------------------
# 7. Суммарный коэффициент рождаемости
# ---------------------------------------------------------------------------
tfr = df['Total fertility rate']


def figure_tfr(bw=False):
    """Суммарный коэффициент рождаемости (цветная или чёрно-белая версия)."""
    color = PALETTE['dark'] if bw else PALETTE['blue_main']
    ref_style = ':' if bw else '--'
    fig, ax = new_axes()
    plot_series(ax, tfr, 'Суммарный коэффициент рождаемости', color)
    ax.axhline(2.1, color=PALETTE['gray'], linestyle=ref_style, linewidth=1.5)
    ax.set_xlabel('Год')
    ax.set_ylabel('Суммарный коэффициент рождаемости')
    ax.yaxis.set_major_formatter(comma_formatter(1))
    tighten_y(ax, tfr)
    style_xaxis(ax)
    return fig


save_fig(figure_tfr(), '07_tfr.pdf')
save_fig(figure_tfr(bw=True), '07_tfr_bw.pdf')

# ---------------------------------------------------------------------------
# 8. Относительные показатели рождаемости, смертности, миграции и прироста
# ---------------------------------------------------------------------------
fig, ax = new_axes()
plot_series(ax, df['Crude birth rate (per 1000)'], 'Рождаемость', PALETTE['blue_main'])
plot_series(ax, df['Crude death rate (per 1000)'], 'Смертность', PALETTE['red_strong'])
plot_series(ax, df['In-migrations per 1000 inhabitants'], 'Иммиграция',
            PALETTE['teal'])
plot_series(ax, df['Out-migrations per 1000 inhabitants'], 'Эмиграция',
            PALETTE['violet'])
plot_series(ax, df['Population growth per 1000 inhabitants'], 'Прирост населения',
            PALETTE['dark'], linestyle='--')
ax.set_xlabel('Год')
ax.set_ylabel('На 1000 человек населения')
ax.yaxis.set_major_formatter(comma_formatter(0))
tighten_y(ax, df['Crude birth rate (per 1000)'], df['Crude death rate (per 1000)'],
          df['In-migrations per 1000 inhabitants'],
          df['Out-migrations per 1000 inhabitants'],
          df['Population growth per 1000 inhabitants'])
style_xaxis(ax)
legend_above(ax, ncol=3)
save_fig(fig, '08_crude_rates.pdf')

# ---------------------------------------------------------------------------
# 9. Ожидаемая продолжительность жизни
# ---------------------------------------------------------------------------
def figure_life_expectancy(bw=False):
    """Ожидаемая продолжительность жизни (цветная или чёрно-белая версия)."""
    fig, ax = new_axes()
    if bw:
        plot_series(ax, df['Life expectancy, men'], 'Мужчины', PALETTE['dark'],
                    linestyle='-')
        plot_series(ax, df['Life expectancy, women'], 'Женщины', PALETTE['dark'],
                    linestyle='--')
    else:
        plot_series(ax, df['Life expectancy, men'], 'Мужчины', PALETTE['blue_main'])
        plot_series(ax, df['Life expectancy, women'], 'Женщины', PALETTE['red_strong'])
    ax.set_xlabel('Год')
    ax.set_ylabel('Ожидаемая продолжительность жизни, лет')
    ax.yaxis.set_major_formatter(comma_formatter(0))
    tighten_y(ax, df['Life expectancy, men'], df['Life expectancy, women'])
    style_xaxis(ax)
    ax.legend(loc='upper left')
    return fig


save_fig(figure_life_expectancy(), '09_life_expectancy.pdf')
save_fig(figure_life_expectancy(bw=True), '09_life_expectancy_bw.pdf')

# ---------------------------------------------------------------------------
# 10. Младенческая смертность
# ---------------------------------------------------------------------------
fig, ax = new_axes()
plot_series(ax, df['Infant mortality rate (per 1000)'],
            'Младенческая смертность', PALETTE['red_strong'])
ax.set_xlabel('Год')
ax.set_ylabel('Младенческая смертность, на 1000 родившихся')
ax.yaxis.set_major_formatter(comma_formatter(1))
tighten_y(ax, df['Infant mortality rate (per 1000)'], include_zero=True)
style_xaxis(ax)
save_fig(fig, '10_infant_mortality.pdf')

# ===========================================================================
# Дополнительные исследования
# ===========================================================================

# ---------------------------------------------------------------------------
# 11. Декомпозиция прироста населения:
#     естественный прирост и миграционный прирост
# ---------------------------------------------------------------------------
natural_increase = df['Births'] - df['Deaths']
net_migration = df['In-migration'] - df['Out-migration']
population_growth = df['Population growth']


def figure_growth_decomposition(bw=False):
    """Декомпозиция прироста (цветная или чёрно-белая версия)."""
    fig, ax = new_axes()
    if bw:
        plot_series(ax, natural_increase, 'Естественный прирост (рождения − смерти)',
                    PALETTE['dark'], linestyle='-')
        plot_series(ax, net_migration, 'Миграционный прирост (иммиграция − эмиграция)',
                    PALETTE['dark'], linestyle='--')
        plot_series(ax, population_growth, 'Общий прирост населения', PALETTE['dark'],
                    linestyle='-.')
    else:
        plot_series(ax, natural_increase, 'Естественный прирост (рождения − смерти)',
                    PALETTE['teal'])
        plot_series(ax, net_migration, 'Миграционный прирост (иммиграция − эмиграция)',
                    PALETTE['blue_main'])
        plot_series(ax, population_growth, 'Общий прирост населения', PALETTE['dark'],
                    linestyle='--')
    zero_line(ax)
    ax.set_xlabel('Год')
    ax.set_ylabel('Число человек')
    ax.yaxis.set_major_formatter(integer_formatter())
    tighten_y(ax, natural_increase, net_migration, population_growth, include_zero=True)
    style_xaxis(ax)
    ax.legend(loc='upper left')
    return fig


save_fig(figure_growth_decomposition(), '11_growth_decomposition.pdf')
save_fig(figure_growth_decomposition(bw=True), '11_growth_decomposition_bw.pdf')

# ---------------------------------------------------------------------------
# 12. Домохозяйства — исключено из набора графиков
#     (12_households.pdf, 12_1_household_size.pdf больше не строятся)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 13. Браки и разводы — относительные показатели, на 1000 человек населения
# ---------------------------------------------------------------------------
marriages_rate = df['Marriages'] / df['Population'] * 1000
divorces_rate = df['Divorces'] / df['Population'] * 1000

fig, ax = new_axes()
plot_series(ax, marriages_rate, 'Браки', PALETTE['blue_main'])
plot_series(ax, divorces_rate, 'Разводы', PALETTE['red_strong'])
ax.set_xlabel('Год')
ax.set_ylabel('На 1000 человек населения')
ax.yaxis.set_major_formatter(comma_formatter(1))
tighten_y(ax, marriages_rate, divorces_rate, include_zero=True)
style_xaxis(ax)
ax.legend(loc='upper right')

# Пометка аномального всплеска регистрации браков в 1989 г.
# (перед изменением правил налогообложения и социальных пособий)
peak_year = int(marriages_rate.idxmax())
peak_value = float(marriages_rate.loc[peak_year])
ax.annotate(f'{peak_year} г.',
            xy=(peak_year, peak_value), xytext=(peak_year + 6, peak_value - 1.5),
            fontsize=13, color=PALETTE['dark'], ha='left', va='center',
            arrowprops=dict(arrowstyle='-|>', color=PALETTE['gray'],
                            linewidth=1.2, shrinkA=2, shrinkB=4))
save_fig(fig, '13_marriages_divorces.pdf')

# ---------------------------------------------------------------------------
# 14. Иностранное население: граждане, родившиеся за рубежом,
#     лица с иностранным происхождением
# ---------------------------------------------------------------------------
fig, ax = new_axes()
plot_series(ax, df['Foreign citizens'], 'Иностранные граждане', PALETTE['blue_main'])
plot_series(ax, df['Foreign-born'], 'Родившиеся за рубежом', PALETTE['teal'])
plot_series(ax, df['Foreign background'], 'Иностранное происхождение',
            PALETTE['violet'])
ax.set_xlabel('Год')
ax.set_ylabel('Число человек')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(millions))
tighten_y(ax, df['Foreign citizens'], df['Foreign-born'], df['Foreign background'])
style_xaxis(ax)
ax.legend(loc='upper left')
save_fig(fig, '14_foreign_population.pdf')

# ---------------------------------------------------------------------------
# 15. Коэффициент демографической нагрузки
#     (дети 0–17 и пожилые 65+ на 1000 человек 18–64 лет)
# ---------------------------------------------------------------------------
young = df['Number of persons, 0-17 years']
old = df['Number of persons, 65 years and above']
working_age = df['Population'] - young - old

dep_young = young / working_age * 1000
dep_old = old / working_age * 1000
dep_total = (young + old) / working_age * 1000

fig, ax = new_axes()
plot_series(ax, dep_young, 'Дети (0–17 лет)', PALETTE['teal'])
plot_series(ax, dep_old, 'Пожилые (65 лет и старше)', PALETTE['red_strong'])
plot_series(ax, dep_total, 'Суммарная нагрузка', PALETTE['dark'], linestyle='--')
ax.set_xlabel('Год')
ax.set_ylabel('На 1000 человек в возрасте 18–64 лет')
ax.yaxis.set_major_formatter(comma_formatter(0))
tighten_y(ax, dep_young, dep_old, dep_total, include_zero=True)
style_xaxis(ax)
ax.legend(loc='lower right')
save_fig(fig, '15_dependency_ratio.pdf')

# ---------------------------------------------------------------------------
# 16. Разрыв в ожидаемой продолжительности жизни между полами
# ---------------------------------------------------------------------------
life_gap = df['Life expectancy, women'] - df['Life expectancy, men']

fig, ax = new_axes()
plot_series(ax, life_gap, 'Разница (женщины − мужчины)', PALETTE['violet'])
ax.set_xlabel('Год')
ax.set_ylabel('Разница (женщины − мужчины), лет')
ax.yaxis.set_major_formatter(comma_formatter(1))
tighten_y(ax, life_gap, include_zero=True)
style_xaxis(ax)
save_fig(fig, '16_life_expectancy_gap.pdf')

# ---------------------------------------------------------------------------
# 17. Миграционное сальдо по годам
# ---------------------------------------------------------------------------
fig, ax = new_axes()
bar_colors = np.where(net_migration >= 0, PALETTE['blue_main'], PALETTE['red_strong'])
ax.bar(YEARS, net_migration, width=0.8, color=bar_colors,
       edgecolor=PALETTE['dark'], linewidth=0.6)
zero_line(ax)
ax.set_xlabel('Год')
ax.set_ylabel('Миграционное сальдо, человек')
ax.yaxis.set_major_formatter(integer_formatter())
tighten_y(ax, net_migration, include_zero=True)
style_xaxis(ax)
save_fig(fig, '17_net_migration.pdf')

# ---------------------------------------------------------------------------
# 18. Возрастная структура населения (0–17, 18–64, 65+), %
# ---------------------------------------------------------------------------
young_pct = young / df['Population'] * 100
old_pct = old / df['Population'] * 100
working_pct = 100 - young_pct - old_pct

fig, ax = new_axes()
ax.stackplot(YEARS, young_pct, working_pct, old_pct,
             labels=['0–17 лет', '18–64 года', '65 лет и старше'],
             colors=[PALETTE['teal'], PALETTE['blue_secondary'],
                     PALETTE['red_strong']],
             alpha=0.9, edgecolor='white', linewidth=0.8)
ax.set_xlabel('Год')
ax.set_ylabel('Доля от общей численности населения, %')
ax.yaxis.set_major_formatter(comma_formatter(0))
ax.set_ylim(0, 100)
style_xaxis(ax)
legend_above(ax, ncol=3)
save_fig(fig, '18_age_structure.pdf')

# ---------------------------------------------------------------------------
# 19. Суммарный коэффициент рождаемости и младенческая смертность
#     (две оси: связь демографического перехода)
# ---------------------------------------------------------------------------
fig, ax1 = new_axes()
line1 = plot_series(ax1, df['Total fertility rate'],
                    'Суммарный коэффициент рождаемости', PALETTE['blue_main'])
ax1.set_xlabel('Год')
ax1.set_ylabel('Суммарный коэффициент рождаемости', color=PALETTE['blue_main'])
ax1.tick_params(axis='y', colors=PALETTE['blue_main'])
ax1.yaxis.set_major_formatter(comma_formatter(1))
tighten_y(ax1, df['Total fertility rate'])

ax2 = ax1.twinx()
ax2.spines['top'].set_visible(False)
line2 = ax2.plot(YEARS, df['Infant mortality rate (per 1000)'],
                 label='Младенческая смертность', color=PALETTE['red_strong'],
                 linewidth=LINE_WIDTH, solid_capstyle='round')
ax2.set_ylabel('Младенческая смертность, на 1000 родившихся',
               color=PALETTE['red_strong'])
ax2.tick_params(axis='y', colors=PALETTE['red_strong'])
ax2.yaxis.set_major_formatter(comma_formatter(1))
tighten_y(ax2, df['Infant mortality rate (per 1000)'], include_zero=True)
style_xaxis(ax1)
ax1.legend(handles=[line1[0], line2[0]], loc='upper right')
save_fig(fig, '19_tfr_infant_mortality.pdf')

# ---------------------------------------------------------------------------
# 20. Доля миграционного прироста в общем приросте населения
#     (общий прирост = естественный + миграционный)
# ---------------------------------------------------------------------------
total_component = natural_increase + net_migration

# Если естественный прирост отрицательный, прирост населения полностью
# обеспечивается миграцией, поэтому доля миграционного прироста = 100 %.
# Отрицательный вклад миграции при положительном естественном приросте
# ограничивается нулём: миграция не участвует в приросте.
with np.errstate(divide='ignore', invalid='ignore'):
    share_migration = (net_migration / total_component * 100).to_numpy()
share_migration = pd.Series(
    np.clip(np.where(natural_increase.to_numpy() < 0, 100.0, share_migration),
            0.0, 100.0),
    index=YEARS,
)

fig, ax = new_axes()
plot_series(ax, share_migration, 'Доля миграционного прироста', PALETTE['blue_main'])
ax.axhline(100, color=PALETTE['gray'], linestyle=':', linewidth=1.2)
ax.set_xlabel('Год')
ax.set_ylabel('Доля в общем приросте населения, %')
ax.yaxis.set_major_formatter(comma_formatter(0))
ax.set_ylim(0, 110)
style_xaxis(ax)
save_fig(fig, '20_growth_share_decomposition.pdf')

# ---------------------------------------------------------------------------
# 21. Годовые приросты числа рождений и иммиграции:
#     изменения к предыдущему году (только для соседних лет)
# ---------------------------------------------------------------------------
births = df['Births']
inmigration = df['In-migration']

# В исходных данных есть разрывы (1960 -> 1970 -> 1975 -> 1980),
# поэтому изменение считается только для последовательных лет.
# Разности считаются по позициям (numpy), т.к. вычитание Series
# выравнивается по индексу (годам) и дало бы некорректный результат.
consec = np.diff(YEARS) == 1
delta_births = pd.Series(np.nan, index=YEARS)
delta_inmigration = pd.Series(np.nan, index=YEARS)
delta_births.iloc[1:] = np.where(consec,
                                 births.to_numpy()[1:] - births.to_numpy()[:-1],
                                 np.nan)
delta_inmigration.iloc[1:] = np.where(consec,
                                      inmigration.to_numpy()[1:] - inmigration.to_numpy()[:-1],
                                      np.nan)

# Отображаем период с 1980 года: с него ряд становится непрерывным (ежегодным)
plot_mask = YEARS >= 1980
plot_years = YEARS[plot_mask]
plot_delta_births = delta_births[plot_mask]
plot_delta_inmigration = delta_inmigration[plot_mask]

fig, ax = new_axes()
ax.bar(plot_years - 0.175, plot_delta_births.values, width=0.35,
       label='Прирост числа рождений', color=PALETTE['blue_main'],
       edgecolor=PALETTE['dark'], linewidth=0.5)
ax.bar(plot_years + 0.175, plot_delta_inmigration.values, width=0.35,
       label='Прирост иммиграции', color=PALETTE['teal'],
       edgecolor=PALETTE['dark'], linewidth=0.5)
zero_line(ax)
ax.set_xlabel('Год')
ax.set_ylabel('Изменение к предыдущему году, человек')
ax.yaxis.set_major_formatter(integer_formatter())
tighten_y(ax, plot_delta_births, plot_delta_inmigration, include_zero=True)
style_xaxis(ax, start=1980, stop=YEAR_MAX, step=5)
ax.legend(loc='upper left', ncol=1)
save_fig(fig, '21_births_immigration_changes.pdf')

# ---------------------------------------------------------------------------
# 22. Общие коэффициенты рождаемости и смертности, на 1000 человек
# ---------------------------------------------------------------------------
birth_rate = df['Crude birth rate (per 1000)']
death_rate = df['Crude death rate (per 1000)']

fig, ax = new_axes()
plot_series(ax, birth_rate, 'Рождаемость', PALETTE['blue_main'])
plot_series(ax, death_rate, 'Смертность', PALETTE['red_strong'])

# Периоды превышения смертности над рождаемостью (с 1980 г. ряд непрерывный)
above = (YEARS >= 1980) & (death_rate > birth_rate).to_numpy()
ax.fill_between(YEARS, birth_rate, death_rate, where=above, interpolate=True,
                color=PALETTE['red_1'], alpha=0.9, linewidth=0)

ax.set_xlabel('Год')
ax.set_ylabel('На 1000 человек населения')
ax.yaxis.set_major_formatter(comma_formatter(0))
tighten_y(ax, birth_rate, death_rate, include_zero=True)
style_xaxis(ax)
ax.legend(loc='lower left')
save_fig(fig, '22_birth_death_rates.pdf')

# ---------------------------------------------------------------------------
# 23. Естественный и миграционный прирост, на 1000 человек
# ---------------------------------------------------------------------------
natural_rate = natural_increase / df['Population'] * 1000
migration_rate = net_migration / df['Population'] * 1000

fig, ax = new_axes()
plot_series(ax, natural_rate, 'Естественный прирост', PALETTE['teal'])
plot_series(ax, migration_rate, 'Миграционный прирост', PALETTE['blue_main'])

# Заливки только для непрерывного участка ряда (с 1980 г.)
continuous = YEARS >= 1980
ax.fill_between(YEARS, 0,
                pd.Series(np.where(continuous, natural_rate, np.nan), index=YEARS),
                color=PALETTE['teal'], alpha=0.18, linewidth=0)
ax.fill_between(YEARS, 0,
                pd.Series(np.where(continuous, migration_rate, np.nan), index=YEARS),
                color=PALETTE['blue_main'], alpha=0.15, linewidth=0)

zero_line(ax)
ax.set_xlabel('Год')
ax.set_ylabel('На 1000 человек населения')
ax.yaxis.set_major_formatter(comma_formatter(0))
tighten_y(ax, natural_rate, migration_rate, include_zero=True)
style_xaxis(ax)
ax.legend(loc='upper left')

# Пометка года максимального миграционного прироста
peak_year = int(migration_rate.idxmax())
peak_value = float(migration_rate.loc[peak_year])
ax.annotate(f'{peak_year} г.',
            xy=(peak_year, peak_value), xytext=(peak_year + 4, peak_value - 2.0),
            fontsize=13, color=PALETTE['dark'], ha='left', va='center',
            arrowprops=dict(arrowstyle='-|>', color=PALETTE['gray'],
                            linewidth=1.2, shrinkA=2, shrinkB=4))
save_fig(fig, '23_natural_migration_rates.pdf')

# ---------------------------------------------------------------------------
# Итог
# ---------------------------------------------------------------------------
print('\nГотово. Все графики сохранены в папку', os.path.abspath(OUT_DIR))
