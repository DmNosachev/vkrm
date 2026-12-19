from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
DATA = BASE / "data"
OUT = BASE / "results"
FIG = ROOT / "images" / "model3"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

PARITIES = [1, 2, 3]
ASFR_COLS = {1: "ASFR1", 2: "ASFR2", 3: "ASFR3"}
PARITY_LABELS = {1: "Первая", 2: "Вторая", 3: "Третья"}
COLORS = {1: "#0F4D92", 2: "#D55E00", 3: "#009E73"}

CYCLE_PERIOD = 20.0
CYCLE_PEAK = 2030.0
PROJ_END = 2035
COHORT_MIN = 1955
COHORT_MAX = 1975
SCHEDULE_START = 2015
SCHEDULE_END = 2024
FIT_START = 1980
VAL_TRAIN_END = 2010
VAL_TEST_START = 2011

SCENARIOS = {
    "base": {"a_scale": 1.0, "peak": CYCLE_PEAK, "period": CYCLE_PERIOD,
             "label": "Базовый (пик 2030)"},
    "weak": {"a_scale": 0.5, "peak": CYCLE_PEAK, "period": CYCLE_PERIOD,
             "label": "Слабый цикл (0,5a)"},
    "strong": {"a_scale": 1.5, "peak": CYCLE_PEAK, "period": CYCLE_PERIOD,
               "label": "Сильный цикл (1,5a)"},
    "delayed": {"a_scale": 1.0, "peak": 2033.0, "period": CYCLE_PERIOD,
                "label": "Запаздывающий (пик 2033)"},
}
SCEN_COLORS = {
    "base": "#0F4D92",
    "weak": "#56B4E9",
    "strong": "#B64342",
    "delayed": "#009E73",
}

# Параметры для графиков
plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans", "sans-serif"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 1.2,
    "axes.edgecolor": "#272727",
    "axes.labelcolor": "#272727",
    "xtick.color": "#272727",
    "ytick.color": "#272727",
    "axes.grid": True,
    "grid.color": "#D9D9D9",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.8,
    "legend.frameon": False,
    "figure.dpi": 100,
    "savefig.dpi": 110,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


def fmt(value: float, decimals: int = 2) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def save_fig(fig, stem: str) -> None:
    fig.tight_layout()
    pdf_path = FIG / f"{stem}.pdf"
    png_path = FIG / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.04, dpi=110)
    plt.close(fig)
    print(f"Сохранён: {pdf_path}")
    print(f"Сохранён: {png_path}")



# Загрузка данных HFD
def parse_age(value: str) -> int:
    if value == "12-":
        return 12
    if value == "55+":
        return 55
    return int(value)


def load_cohort_asfr() -> pd.DataFrame:
    """Когортные ASFR по возрасту, когорте и очередности (Lexis triangles)."""
    path = DATA / "asfrTRbo.txt"
    df = pd.read_csv(path, sep=r"\s+", skiprows=2)
    df.columns = [
        "Code", "Year", "Age", "Cohort",
        "ASFR", "ASFR1", "ASFR2", "ASFR3", "ASFR4", "ASFR5p",
    ]
    df = df[df["Code"] == "SWE"].copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["age"] = df["Age"].map(parse_age)
    df["Cohort"] = pd.to_numeric(df["Cohort"], errors="coerce")
    for col in ["ASFR", "ASFR1", "ASFR2", "ASFR3", "ASFR4", "ASFR5p"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # Ставки в треугольниках Лексиса рассчитаны на половину года экспозиции.
    df["weight"] = np.where(df["Cohort"].notna(), 0.5, 1.0)
    return df


def load_period_tfr() -> pd.DataFrame:
    """Периодные TFR по очередности (Lexis squares)."""
    path = DATA / "asfrRRbo.txt"
    df = pd.read_csv(path, sep=r"\s+", skiprows=2)
    df.columns = [
        "Code", "Year", "Age",
        "ASFR", "ASFR1", "ASFR2", "ASFR3", "ASFR4", "ASFR5p",
    ]
    df = df[df["Code"] == "SWE"].copy()
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df["age"] = df["Age"].map(parse_age)
    for col in ["ASFR", "ASFR1", "ASFR2", "ASFR3", "ASFR4", "ASFR5p"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    period = df.groupby("Year")[["ASFR1", "ASFR2", "ASFR3", "ASFR4", "ASFR5p"]].sum()
    period.columns = ["tfr1", "tfr2", "tfr3", "tfr4", "tfr5p"]
    period["tfr4p"] = period["tfr4"] + period["tfr5p"]
    period["tfr_total"] = period[["tfr1", "tfr2", "tfr3", "tfr4p"]].sum(axis=1)
    period.index = period.index.astype(int)
    return period


# ---------------------------------------------------------------------------
# Когортный квантум и возрастное расписание
# ---------------------------------------------------------------------------
def cohort_cfr(df: pd.DataFrame) -> pd.DataFrame:
    """Когортный CFR по очередности для завершённых когорт."""
    sub = df[df["Cohort"].between(COHORT_MIN, COHORT_MAX)].copy()
    for parity in PARITIES:
        sub[f"cfr{parity}"] = sub[ASFR_COLS[parity]] * sub["weight"]
    cfr = sub.groupby("Cohort")[[f"cfr{p}" for p in PARITIES]].sum()
    cfr.index = cfr.index.astype(int)
    cfr.index.name = "cohort"
    return cfr


def age_schedules(df: pd.DataFrame) -> dict[int, pd.Series]:
    """Среднее возрастное распределение рождений по очередности."""
    recent = df[(df["Year"] >= SCHEDULE_START) & (df["Year"] <= SCHEDULE_END)]
    schedules: dict[int, pd.Series] = {}
    for parity in PARITIES:
        sched = (
            recent.groupby("age")[ASFR_COLS[parity]]
            .mean()
            .reindex(range(12, 56), fill_value=0.0)
            .astype(float)
        )
        total = float(sched.sum())
        schedules[parity] = sched / total if total > 0 else sched
    return schedules


def quantum_series(cfr: pd.DataFrame, parity: int,
                   cohorts: range = range(1900, 2036)) -> pd.Series:
    """Q_i(c): наблюдения 1955--1975, постоянный уровень вне этого окна."""
    q = cfr[f"cfr{parity}"].reindex(cohorts)
    return q.ffill().bfill()


def baseline_series(years, q: pd.Series, phi: pd.Series) -> pd.Series:
    """B_i(t) = sum_a Q_i(t-a) * phi_i(a)."""
    values: dict[int, float] = {}
    for year in years:
        year = int(year)
        total = 0.0
        for age, weight in phi.items():
            cohort = year - int(age)
            total += float(q.get(cohort, 0.0)) * float(weight)
        values[year] = total
    return pd.Series(values, dtype=float)


def fit_cycle(period: pd.DataFrame, parity: int, years) -> dict:
    """МНК: log TFR_i(t) = alpha + beta*t + a*cos(2*pi*(t-2030)/20)."""
    years_int = np.asarray(list(years), dtype=int)
    y = period.loc[years_int, f"tfr{parity}"].to_numpy(dtype=float)
    mask = np.isfinite(y) & (y > 0)
    t = years_int[mask].astype(float)
    y = np.log(y[mask])
    design = np.column_stack([
        np.ones_like(t),
        t - 2000.0,
        np.cos(2.0 * np.pi * (t - CYCLE_PEAK) / CYCLE_PERIOD),
    ])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    yhat = design @ coef
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return {
        "alpha": float(coef[0]),
        "beta": float(coef[1]),
        "a": float(coef[2]),
        "r2": float(r2),
        "years": t.astype(int),
        "log_obs": y,
        "log_fit": yhat,
    }


def cycle_factor(years, amplitude: float, peak: float = CYCLE_PEAK,
                 period: float = CYCLE_PERIOD, anchor: int = 2024) -> np.ndarray:
    years_arr = np.asarray(years, dtype=float)
    anchor_term = np.cos(2.0 * np.pi * (anchor - peak) / period)
    return np.exp(
        amplitude
        * (np.cos(2.0 * np.pi * (years_arr - peak) / period) - anchor_term)
    )


def forecast_parity(period: pd.DataFrame, cfr: pd.DataFrame,
                    schedules: dict[int, pd.Series], parity: int,
                    fit_years, proj_years, base_year: int) -> tuple[pd.DataFrame, dict, float]:
    """Прогноз одной очередности по всем сценариям."""
    q = quantum_series(cfr, parity)
    baseline = baseline_series(proj_years, q, schedules[parity])
    fit = fit_cycle(period, parity, fit_years)

    tfr_base = float(period.loc[base_year, f"tfr{parity}"])
    b_base = float(baseline.loc[base_year])
    k = tfr_base / b_base if b_base > 0 else 1.0

    rows = []
    for scenario, cfg in SCENARIOS.items():
        amplitude = fit["a"] * cfg["a_scale"]
        factor = cycle_factor(
            proj_years, amplitude, cfg["peak"], cfg["period"], base_year
        )
        tfr = k * baseline.to_numpy(dtype=float) * factor
        for year, value, cyc in zip(proj_years, tfr, factor):
            rows.append({
                "year": int(year),
                "parity": parity,
                "scenario": scenario,
                "tfr": float(value),
                "baseline": float(baseline.loc[int(year)]),
                "cycle": float(cyc),
            })
    return pd.DataFrame(rows), fit, k


def validate_parity(period: pd.DataFrame, cfr: pd.DataFrame,
                    schedules: dict[int, pd.Series], parity: int,
                    train_years, test_years) -> dict:
    """Валидация: обучение на train_years, проверка на test_years."""
    q = quantum_series(cfr, parity)
    all_years = list(train_years) + list(test_years)
    baseline = baseline_series(all_years, q, schedules[parity])
    fit = fit_cycle(period, parity, train_years)

    anchor = int(max(train_years))
    k = float(period.loc[anchor, f"tfr{parity}"]) / float(baseline.loc[anchor])
    factor = cycle_factor(
        test_years, fit["a"], CYCLE_PEAK, CYCLE_PERIOD, anchor
    )
    predicted = (
        k * baseline.loc[list(test_years)].to_numpy(dtype=float) * factor
    )
    actual = period.loc[list(test_years), f"tfr{parity}"].to_numpy(dtype=float)
    error = predicted - actual
    return {
        "parity": parity,
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "mape": float(np.mean(np.abs(error) / actual) * 100.0),
        "predicted": predicted,
        "actual": actual,
    }


# Вспомогательные функции для вывода
def to_python(obj):
    """Рекурсивно привести numpy-типы к обычным Python-типам."""
    if isinstance(obj, dict):
        return {k: to_python(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_python(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def md_table(header: list[str], rows: list[list[str]]) -> str:
    """Простая markdown-таблица."""
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join(["---"] * len(header)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main() -> None:
    print("Загрузка данных HFD...")
    cohort_df = load_cohort_asfr()
    period = load_period_tfr()

    base_year = 2024 if 2024 in period.index else int(period.index.max())
    print(f"Базовый год: {base_year}; данные: {period.index.min()}--{period.index.max()}")

    cfr = cohort_cfr(cohort_df)
    schedules = age_schedules(cohort_df)

    fit_years = np.arange(FIT_START, base_year + 1)
    proj_years = np.arange(base_year, PROJ_END + 1)

    # Постоянная добавка 4-й и последующих очередностей.
    tfr4p_const = float(period.loc[SCHEDULE_START:base_year, "tfr4p"].mean())
    print(f"Средняя добавка 4+ очередности (2015--{base_year}): {fmt(tfr4p_const, 3)}")

    projections = []
    parameters = []
    fits = {}
    ks = {}

    for parity in PARITIES:
        proj_p, fit, k = forecast_parity(
            period, cfr, schedules, parity, fit_years, proj_years, base_year
        )
        projections.append(proj_p)
        fits[parity] = fit
        ks[parity] = k

        q_1975 = float(cfr.loc[COHORT_MAX, f"cfr{parity}"])
        mean_age = float(np.sum(
            schedules[parity].index.to_numpy(dtype=float)
            * schedules[parity].to_numpy(dtype=float)
        ))
        parameters.append({
            "parity": parity,
            "q_1975": q_1975,
            "mean_age": mean_age,
            "a": fit["a"],
            "alpha": fit["alpha"],
            "beta": fit["beta"],
            "r2": fit["r2"],
            "k": k,
        })

    projection = pd.concat(projections, ignore_index=True)
    params = pd.DataFrame(parameters)

    total = (
        projection.groupby(["year", "scenario"], as_index=False)["tfr"]
        .sum()
        .rename(columns={"tfr": "tfr1_3"})
    )
    total["tfr4p"] = tfr4p_const
    total["tfr_total"] = total["tfr1_3"] + total["tfr4p"]

    # Валидация 1980--2010 -> 2011--base_year.
    train_years = np.arange(FIT_START, VAL_TRAIN_END + 1)
    test_years = np.arange(VAL_TEST_START, base_year + 1)
    validation_rows = []
    predicted_total = np.zeros(len(test_years), dtype=float)

    for parity in PARITIES:
        result = validate_parity(
            period, cfr, schedules, parity, train_years, test_years
        )
        validation_rows.append({
            "parity": str(parity),
            "rmse": result["rmse"],
            "mae": result["mae"],
            "mape": result["mape"],
        })
        predicted_total += result["predicted"]

    predicted_total += tfr4p_const
    actual_total = period.loc[list(test_years), "tfr_total"].to_numpy(dtype=float)
    error_total = predicted_total - actual_total
    validation_rows.append({
        "parity": "total",
        "rmse": float(np.sqrt(np.mean(error_total ** 2))),
        "mae": float(np.mean(np.abs(error_total))),
        "mape": float(np.mean(np.abs(error_total) / actual_total) * 100.0),
    })
    validation = pd.DataFrame(validation_rows)

    # -----------------------------------------------------------------------
    # Сохранение CSV
    # -----------------------------------------------------------------------
    params.to_csv(OUT / "model3_parameters.csv", index=False, encoding="utf-8-sig")
    projection.to_csv(OUT / "model3_projection.csv", index=False, encoding="utf-8-sig")
    total.to_csv(OUT / "model3_total.csv", index=False, encoding="utf-8-sig")
    validation.to_csv(OUT / "model3_validation.csv", index=False, encoding="utf-8-sig")

    # -----------------------------------------------------------------------
    # JSON и Markdown
    # -----------------------------------------------------------------------
    base_proj = projection[projection["scenario"] == "base"]
    base_pivot = base_proj.pivot(index="year", columns="parity", values="tfr")
    total_pivot = total.pivot(index="year", columns="scenario", values="tfr_total")

    key_years = [y for y in [base_year, 2025, 2030, 2035] if y in base_pivot.index]
    forecast_rows = []
    for year in key_years:
        row = [str(year)]
        row += [fmt(float(base_pivot.loc[year, p]), 3) for p in PARITIES]
        total_value = float(total.loc[
            (total["year"] == year) & (total["scenario"] == "base"), "tfr_total"
        ].iloc[0])
        row.append(fmt(total_value, 3))
        forecast_rows.append(row)

    scenario_rows = []
    for year in [y for y in [2030, 2035] if y in total_pivot.index]:
        row = [str(year)]
        for scenario in SCENARIOS:
            if scenario in total_pivot.columns:
                row.append(fmt(float(total_pivot.loc[year, scenario]), 3))
            else:
                row.append("—")
        scenario_rows.append(row)

    validation_rows_md = [
        [row["parity"], fmt(row["rmse"], 3), fmt(row["mae"], 3), fmt(row["mape"], 1)]
        for _, row in validation.iterrows()
    ]

    summary = {
        "base_year": base_year,
        "projection_end": PROJ_END,
        "cycle_period": CYCLE_PERIOD,
        "cycle_peak": CYCLE_PEAK,
        "tfr4p_const": tfr4p_const,
        "parameters": params.to_dict(orient="records"),
        "forecast_base": {
            "years": key_years,
            "parities": {str(p): [float(base_pivot.loc[y, p]) for y in key_years]
                         for p in PARITIES},
            "total": [float(total.loc[
                (total["year"] == y) & (total["scenario"] == "base"), "tfr_total"
            ].iloc[0]) for y in key_years],
        },
        "scenarios_total": {
            year: {scenario: float(total_pivot.loc[year, scenario])
                   for scenario in SCENARIOS if scenario in total_pivot.columns}
            for year in [y for y in [2030, 2035] if y in total_pivot.index]
        },
        "validation": validation.to_dict(orient="records"),
    }
    with open(OUT / "model3_summary.json", "w", encoding="utf-8") as handle:
        json.dump(to_python(summary), handle, ensure_ascii=False, indent=2)

    md_lines = [
        "# Когортно-циклическая модель рождаемости: сводка",
        "",
        f"Базовый год: {base_year}; горизонт прогноза: {base_year + 1}--{PROJ_END}; "
        f"цикл: {fmt(CYCLE_PERIOD, 0)} лет, пик {fmt(CYCLE_PEAK, 0)}.",
        "",
        "## Параметры модели",
        "",
        md_table(
            ["Очередность", "Q(1975)", "Средний возраст", "a_i", "R²", "k_i"],
            [[str(row["parity"]), fmt(row["q_1975"], 3), fmt(row["mean_age"], 2),
              fmt(row["a"], 3), fmt(row["r2"], 3), fmt(row["k"], 3)]
             for _, row in params.iterrows()],
        ),
        "",
        "## Базовый прогноз TFR по очередности",
        "",
        md_table(
            ["Год", "TFR1", "TFR2", "TFR3", "TFR всего"],
            forecast_rows,
        ),
        "",
        "## Сценарии для суммарного TFR",
        "",
        md_table(
            ["Год"] + [cfg["label"] for cfg in SCENARIOS.values()],
            scenario_rows,
        ),
        "",
        "## Валидация (обучение 1980–2010, проверка 2011–2024)",
        "",
        md_table(
            ["Очередность", "RMSE", "MAE", "MAPE, %"],
            validation_rows_md,
        ),
        "",
        "Примечание: 4-я и последующие очередности добавлены к суммарному TFR",
        f"константой {fmt(tfr4p_const, 3)} (среднее за 2015–{base_year} гг.).",
    ]
    with open(OUT / "model3_summary.md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(md_lines))

    # -----------------------------------------------------------------------
    # Рисунок 1. Когортные CFR по очередности
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    for parity in PARITIES:
        observed = cfr.loc[COHORT_MIN:COHORT_MAX, f"cfr{parity}"]
        q = quantum_series(cfr, parity, range(COHORT_MIN, 2011))
        ax.plot(q.index, q.values, color=COLORS[parity], lw=1.8, ls="--")
        ax.plot(observed.index, observed.values, color=COLORS[parity], lw=2.6)
    ax.axvline(COHORT_MAX, color="#767676", lw=1.0, ls=":")
    ax.text(COHORT_MAX + 1.0, 0.55,
            "1975: последняя\nзавершённая когорта",
            fontsize=9, color="#555555", va="center")
    ax.set_xlabel("Год рождения когорты")
    ax.set_ylabel("Когортный CFR")
    ax.set_xlim(COHORT_MIN - 1, 2012)
    ax.set_xticks(range(1960, 2011, 10))
    handles = [
        Line2D([], [], color=COLORS[p], lw=2.6, label=PARITY_LABELS[p])
        for p in PARITIES
    ]
    handles += [
        Line2D([], [], color="#272727", lw=2.6, label="наблюдения 1955–1975"),
        Line2D([], [], color="#272727", lw=1.8, ls="--", label="постоянный уровень"),
    ]
    ax.legend(handles=handles, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    save_fig(fig, "fig1_cohort_cfr")

    # -----------------------------------------------------------------------
    # Рисунок 2. Историческая подгонка: тренд + цикл
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    for ax, parity in zip(axes, PARITIES):
        fit = fits[parity]
        years = fit["years"]
        ax.plot(years, np.exp(fit["log_obs"]), color=COLORS[parity],
                lw=2.0, label="факт")
        ax.plot(years, np.exp(fit["log_fit"]), color="#272727",
                lw=1.5, ls="--", label="тренд + цикл")
        ax.set_title(f"{PARITY_LABELS[parity]} очередность")
        ax.set_xlabel("Год")
        ax.set_ylabel("TFR")
        ax.legend(loc="upper right")
    save_fig(fig, "fig2_cycle_fit")

    # -----------------------------------------------------------------------
    # Рисунок 3. Прогноз по очередности (базовый сценарий)
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for parity in PARITIES:
        observed = period.loc[2015:base_year, f"tfr{parity}"]
        ax.plot(observed.index, observed.values, color=COLORS[parity], lw=2.0)
        forecast = projection[
            (projection["parity"] == parity)
            & (projection["scenario"] == "base")
            & (projection["year"] >= base_year)
        ]
        ax.plot(forecast["year"], forecast["tfr"], color=COLORS[parity],
                lw=2.0, ls="--")
        ax.scatter([base_year], [period.loc[base_year, f"tfr{parity}"]],
                   color=COLORS[parity], zorder=5, s=28)
    ax.axvline(base_year, color="#767676", lw=1.0, ls=":")
    ax.axvline(CYCLE_PEAK, color="#B64342", lw=1.0, ls=":")
    ax.set_xlabel("Год")
    ax.set_ylabel("TFR по очередности")
    ax.set_xticks(range(2015, 2036, 5))
    handles = [
        Line2D([], [], color=COLORS[p], lw=2.2, label=PARITY_LABELS[p])
        for p in PARITIES
    ]
    handles += [
        Line2D([], [], color="#272727", lw=2.0, ls="-", label="факт"),
        Line2D([], [], color="#272727", lw=2.0, ls="--", label="прогноз"),
    ]
    ax.legend(handles=handles, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    save_fig(fig, "fig3_forecast_parity")

    # -----------------------------------------------------------------------
    # Рисунок 4. Суммарный TFR: сценарии
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    observed_total = period.loc[1990:base_year, "tfr_total"]
    ax.plot(observed_total.index, observed_total.values,
            color="#272727", lw=2.2, label="факт")

    band = total[total["year"] >= base_year].groupby("year")["tfr_total"].agg(
        ["min", "max"]
    )
    ax.fill_between(band.index, band["min"], band["max"],
                    color="#D9D9D9", alpha=0.6, label="диапазон сценариев")

    for scenario, cfg in SCENARIOS.items():
        data = total[(total["scenario"] == scenario) & (total["year"] >= base_year)]
        ax.plot(data["year"], data["tfr_total"], color=SCEN_COLORS[scenario],
                lw=2.0 if scenario == "base" else 1.6,
                ls="-" if scenario == "base" else "--",
                label=cfg["label"])
    ax.axvline(base_year, color="#767676", lw=1.0, ls=":")
    ax.axvline(CYCLE_PEAK, color="#B64342", lw=1.0, ls=":")
    ax.set_xlabel("Год")
    ax.set_ylabel("Суммарный коэффициент рождаемости")
    ax.set_xticks(range(1990, 2036, 10))
    y_min = ax.get_ylim()[0]
    ax.text(CYCLE_PEAK + 0.3, y_min + 0.02, "2030",
            color="#B64342", fontsize=9, va="bottom")
    ax.legend(ncol=2, loc="upper right")
    save_fig(fig, "fig4_total_forecast")

    # -----------------------------------------------------------------------
    # Рисунок 5. Валидация
    # -----------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.plot(test_years, actual_total, color="#272727", lw=2.2, label="факт")
    ax.plot(test_years, predicted_total, color="#B64342", lw=2.0, ls="--",
            label="модель (обучение 1980–2010)")
    total_rmse = float(validation.loc[validation["parity"] == "total", "rmse"].iloc[0])
    ax.set_title(f"Проверка на 2011–{base_year} гг., RMSE = {fmt(total_rmse, 3)}")
    ax.set_xlabel("Год")
    ax.set_ylabel("TFR (сумма очередностей)")
    ax.legend(loc="upper right")
    save_fig(fig, "fig5_validation")

    # -----------------------------------------------------------------------
    # Итоги в консоль
    # -----------------------------------------------------------------------
    print("\nПараметры модели:")
    print(params.round(3).to_string(index=False))
    print("\nБазовый прогноз TFR по очередности:")
    print(base_pivot.loc[key_years].round(3).to_string())
    print("\nСуммарный TFR по сценариям:")
    print(total_pivot.loc[[y for y in [2030, 2035] if y in total_pivot.index]].round(3).to_string())
    print("\nВалидация:")
    print(validation.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
