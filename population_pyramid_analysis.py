import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns

DATA_PATH = Path('data/TAB5890_en.csv')
FIG_DIR = Path('figures')
FIG_DIR.mkdir(exist_ok=True)

FIG_PYRAMIDS = FIG_DIR / 'population_pyramids.pdf'

YEARS = [1980, 1990, 2000, 2010, 2015, 2024]

POP_COL = 'Population, number'

# Цвета: светло-синий/красный — полные численности,
# тёмно-синий/красный — разница (избыток одного пола над другим)
COL_MEN = '#7FB3D5'        # светло-синий (мужчины)
COL_MEN_DARK = '#1F4E79'   # тёмно-синий (избыток мужчин)
COL_WOMEN = '#F1948A'      # светло-красный (женщины)
COL_WOMEN_DARK = '#922B21'  # тёмно-красный (избыток женщин)

sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

def load_population() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    df['age_num'] = pd.to_numeric(
        df['age'].str.replace(r'\+? years?$', '', regex=True),
        errors='coerce',
    )
    df = df.dropna(subset=['age_num']).copy()
    df['age_num'] = df['age_num'].astype(int)
    # "110+ years" схлопывается в 110 — на всякий случай убираем дубликаты
    df = df.drop_duplicates(subset=['age_num', 'sex', 'year'])

    return df[['age_num', 'sex', 'year', POP_COL]].rename(
        columns={'age_num': 'age'}
    )

def pyramid_ax(data: pd.DataFrame, **kwargs) -> None:
    ax = plt.gca()

    wide = (data
            .pivot(index='age', columns='sex', values=POP_COL)
            .reindex(columns=['men', 'women'])
            .sort_index())
    y = wide.index.to_numpy()
    n_men = wide['men'].to_numpy()
    n_women = wide['women'].to_numpy()

    bar_h = 1.0

    ax.barh(y, -n_men, height=bar_h, color=COL_MEN, lw=0,
            antialiased=False, zorder=2)

    ax.barh(y, n_women, height=bar_h, color=COL_WOMEN, lw=0,
            antialiased=False, zorder=2)

    diff_men = n_men - n_women  # >0: мужчин больше
    ax.barh(y[diff_men > 0], -(diff_men[diff_men > 0]),
            left=-n_men[diff_men > 0], height=bar_h,
            color=COL_MEN_DARK, lw=0, zorder=3)

    diff_women = n_women - n_men  # >0: женщин больше
    ax.barh(y[diff_women > 0], diff_women[diff_women > 0],
            left=n_women[diff_women > 0] - diff_women[diff_women > 0],
            height=bar_h, color=COL_WOMEN_DARK, lw=0, zorder=3)

    ax.grid(True, lw=0.3, color='lightgray', zorder=0)
    ax.set_axisbelow(True)

    xmax = max(n_men.max(), n_women.max()) * 1.05
    ax.set_xlim(-xmax, xmax)
    ax.axvline(0, color='black', lw=0.8, zorder=4)
    ax.set_ylim(-1, 112)
    ax.set_yticks(range(0, 111, 10))
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f'{abs(v) / 1000:g}'))
    # ax.set_xlabel('Population, thousands')
    ax.set_ylabel('')


def plot_pyramids(df: pd.DataFrame) -> None:
    sub = df[df['year'].isin(YEARS)]

    g = sns.FacetGrid(
        sub,
        col='year', col_order=YEARS,
        col_wrap=3, height=3.8, aspect=1.15,
    )
    g.map_dataframe(pyramid_ax)

    g.set_titles('{col_name}', size=12, weight='bold')
    # g.fig.suptitle(
    #    'Population pyramid of Sweden by year', fontsize=15, y=0.995)
    g.fig.subplots_adjust(top=0.90, hspace=0.35, wspace=0.30)

    handles = [
        mpatches.Patch(color=COL_MEN, label='Men'),
        mpatches.Patch(color=COL_MEN_DARK, label='Men − Women (excess men)'),
        mpatches.Patch(color=COL_WOMEN, label='Women'),
        mpatches.Patch(color=COL_WOMEN_DARK,
                       label='Women − Men (excess women)'),
    ]
    # g.fig.legend(handles=handles, loc='lower center', ncol=4,
    #             fontsize=9, frameon=True, bbox_to_anchor=(0.5, 0.0))
    g.fig.subplots_adjust(bottom=0.13)

    g.savefig(FIG_PYRAMIDS)

def main() -> None:
    df = load_population()
    print(f'Загружено {len(df)} строк за годы '
          f'{df["year"].min()}–{df["year"].max()}')
    plot_pyramids(df)

if __name__ == '__main__':
    main()
