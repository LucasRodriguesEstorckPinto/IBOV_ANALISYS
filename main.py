from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import kurtosis, norm, skew

TRADING_DAYS = 252
HORIZONS = (0.5, 1, 2, 3, 5)
METHODS = ("analítico (GBM)", "Monte Carlo (GBM)", "bootstrap em blocos")
COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c")


@dataclass(frozen=True)
class Config:
    ticker: str = "^BVSP"
    start: str = "2000-01-01"
    target: float = 200_000.0
    n_paths: int = 40_000
    chunk: int = 2_000
    fan_paths: int = 4_000
    block: int = 21
    grid_size: int = 61
    seed: int = 42
    out_dir: Path = Path("output")

    @property
    def max_steps(self) -> int:
        return int(max(HORIZONS) * TRADING_DAYS)


@dataclass(frozen=True)
class Scenario:
    name: str
    nu_d: float
    sigma_d: float
    years: float

    @property
    def nu(self) -> float:
        return self.nu_d * TRADING_DAYS

    @property
    def sigma(self) -> float:
        return self.sigma_d * np.sqrt(TRADING_DAYS)

    @property
    def mu(self) -> float:
        return self.nu + 0.5 * self.sigma**2

    @property
    def mu_se(self) -> float:
        return self.sigma / np.sqrt(self.years)


def load_prices(cfg: Config) -> pd.Series:
    df = yf.download(cfg.ticker, start=cfg.start, auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError("Nenhum dado retornado pelo Yahoo Finance.")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    return close.dropna().astype(float).rename("ibov")


def make_scenarios(log_ret: pd.Series) -> list[Scenario]:
    full_years = len(log_ret) / TRADING_DAYS
    recent_ret = log_ret.iloc[-5 * TRADING_DAYS :]
    full = Scenario("histórico completo", log_ret.mean(), log_ret.std(), full_years)
    recent = Scenario("últimos 5 anos", recent_ret.mean(), recent_ret.std(), 5.0)
    neutral = Scenario("sem drift (mu=0)", -0.5 * full.sigma_d**2, full.sigma_d, full_years)
    return [full, recent, neutral]


def hit_probability(s0: float, barrier: float, nu, sigma, t) -> np.ndarray:
    b = np.log(barrier / s0)
    spread = sigma * np.sqrt(t)
    return norm.cdf((-b + nu * t) / spread) + np.exp(2 * nu * b / sigma**2) * norm.cdf(
        (-b - nu * t) / spread
    )


def first_hit(walk: np.ndarray, b: float) -> np.ndarray:
    hit = walk >= b
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, np.inf)


def gbm_hit_days(sc: Scenario, b: float, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    out = np.empty(cfg.n_paths)
    for lo in range(0, cfg.n_paths, cfg.chunk):
        m = min(cfg.chunk, cfg.n_paths - lo)
        steps = rng.normal(sc.nu_d, sc.sigma_d, (m, cfg.max_steps))
        out[lo : lo + m] = first_hit(np.cumsum(steps, axis=1), b)
    return out


def bootstrap_hit_days(
    log_ret: np.ndarray, sc: Scenario, b: float, cfg: Config, rng: np.random.Generator
) -> np.ndarray:
    z = (log_ret - log_ret.mean()) / log_ret.std()
    r = z * sc.sigma_d + sc.nu_d
    n_blocks = -(-cfg.max_steps // cfg.block)
    offsets = np.arange(cfg.block)
    out = np.empty(cfg.n_paths)
    for lo in range(0, cfg.n_paths, cfg.chunk):
        m = min(cfg.chunk, cfg.n_paths - lo)
        starts = rng.integers(0, len(r) - cfg.block + 1, (m, n_blocks))
        idx = (starts[:, :, None] + offsets).reshape(m, -1)[:, : cfg.max_steps]
        out[lo : lo + m] = first_hit(np.cumsum(r[idx], axis=1), b)
    return out


def gbm_paths(sc: Scenario, s0: float, n: int, steps: int, rng: np.random.Generator) -> np.ndarray:
    inc = rng.normal(sc.nu_d, sc.sigma_d, (n, steps)).astype(np.float32)
    return s0 * np.exp(np.cumsum(inc, axis=1, dtype=np.float32))


def empirical_hit_rate(prices: np.ndarray, required_gain: float, horizon_days: int) -> float:
    if len(prices) <= horizon_days + 1:
        return float("nan")
    peaks = sliding_window_view(prices[1:], horizon_days).max(axis=1)
    return float((peaks >= prices[: len(peaks)] * (1 + required_gain)).mean())


def run_engines(prices: pd.Series, scenarios: list[Scenario], cfg: Config, rng: np.random.Generator):
    s0 = float(prices.iloc[-1])
    b = float(np.log(cfg.target / s0))
    log_ret = np.log(prices).diff().dropna().to_numpy()
    probs: dict[tuple[str, str], dict[float, float]] = {}
    days: dict[tuple[str, str], np.ndarray] = {}

    for sc in scenarios:
        probs[(sc.name, METHODS[0])] = {
            h: float(hit_probability(s0, cfg.target, sc.nu, sc.sigma, h)) for h in HORIZONS
        }
        simulated = (
            (METHODS[1], gbm_hit_days(sc, b, cfg, rng)),
            (METHODS[2], bootstrap_hit_days(log_ret, sc, b, cfg, rng)),
        )
        for method, d in simulated:
            days[(sc.name, method)] = d
            probs[(sc.name, method)] = {h: float((d <= h * TRADING_DAYS).mean()) for h in HORIZONS}

    gain = cfg.target / s0 - 1
    empirical = {h: empirical_hit_rate(prices.to_numpy(), gain, int(h * TRADING_DAYS)) for h in HORIZONS}
    return probs, days, empirical


def to_table(probs, days, empirical, scenarios: list[Scenario]) -> pd.DataFrame:
    cols = {h: f"<= {h:g}a" for h in HORIZONS}
    rows = []
    for sc in scenarios:
        for method in METHODS:
            row = {"cenário": sc.name, "método": method}
            row.update({cols[h]: round(p * 100, 1) for h, p in probs[(sc.name, method)].items()})
            d = days.get((sc.name, method))
            med = np.median(d) if d is not None else np.nan
            row["mediana (anos)"] = round(med / TRADING_DAYS, 1) if np.isfinite(med) else np.nan
            rows.append(row)
    rows.append(
        {"cenário": "frequência histórica", "método": "janelas móveis"}
        | {cols[h]: round(p * 100, 1) for h, p in empirical.items()}
    )
    return pd.DataFrame(rows)


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_context(prices: pd.Series, log_ret: pd.Series, cfg: Config, path: Path) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    recent = prices.iloc[-5 * TRADING_DAYS :]
    vol = log_ret.rolling(21).std() * np.sqrt(TRADING_DAYS) * 100
    r = log_ret.to_numpy() * 100
    grid = np.linspace(r.min(), r.max(), 500)

    ax[0, 0].semilogy(prices.index, prices.values, lw=1.2)
    ax[0, 0].axhline(cfg.target, color="crimson", ls="--", label=f"Meta {cfg.target:,.0f}")
    ax[0, 0].set(title="IBOV - histórico (escala log)", ylabel="pontos")
    ax[0, 0].legend()

    ax[0, 1].plot(recent.index, (cfg.target / recent.values - 1) * 100, color="darkorange", lw=1.4)
    ax[0, 1].set(title="Alta necessária até a meta - últimos 5 anos", ylabel="%")

    ax[1, 0].plot(vol.index, vol.values, lw=0.9, color="purple")
    ax[1, 0].axhline(vol.mean(), color="k", ls="--", lw=1, label=f"média {vol.mean():.1f}%")
    ax[1, 0].set(title="Volatilidade anualizada (janela 21 dias) - não é constante", ylabel="%")
    ax[1, 0].legend()

    ax[1, 1].hist(r, bins=150, density=True, alpha=0.7, label="retornos diários")
    ax[1, 1].plot(grid, norm.pdf(grid, r.mean(), r.std()), color="crimson", lw=1.6, label="normal ajustada")
    ax[1, 1].set_yscale("log")
    ax[1, 1].set_ylim(1e-4, None)
    ax[1, 1].set(
        title=f"Caudas pesadas: curtose em excesso = {kurtosis(r):.1f} | assimetria = {skew(r):.2f}",
        xlabel="retorno diário (%)",
    )
    ax[1, 1].legend()

    for a in ax.flat:
        a.grid(alpha=0.25)
    save(fig, path)


def fig_paths(
    scenarios: list[Scenario], s0: float, probs, cfg: Config, rng: np.random.Generator, path: Path
) -> None:
    steps = cfg.max_steps
    years = np.arange(1, steps + 1) / TRADING_DAYS
    fig, axes = plt.subplots(1, len(scenarios), figsize=(15, 5.5), sharey=True)

    bands = []
    for sc in scenarios:
        paths = gbm_paths(sc, s0, cfg.fan_paths, steps, rng)
        bands.append((paths[:25], np.percentile(paths, [5, 25, 50, 75, 95], axis=0)))

    top = max(b[1][4].max() for b in bands) * 1.05
    bottom = min(b[1][0].min() for b in bands) * 0.95

    for ax, sc, (sample, q) in zip(axes, scenarios, bands):
        ax.plot(years, sample.T, color="gray", lw=0.5, alpha=0.35)
        ax.fill_between(years, q[0], q[4], color="#1f77b4", alpha=0.15, label="5%-95%")
        ax.fill_between(years, q[1], q[3], color="#1f77b4", alpha=0.30, label="25%-75%")
        ax.plot(years, q[2], color="#08306b", lw=2, label="mediana")
        ax.axhline(cfg.target, color="crimson", ls="--", label="meta")
        ax.axhline(s0, color="k", lw=0.8, ls=":")
        p5 = probs[(sc.name, METHODS[1])][5] * 100
        ax.set(title=f"{sc.name}\nP(tocar 200K em 5 anos) = {p5:.0f}%", xlabel="anos", ylim=(bottom, top))
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("pontos")
    axes[0].legend(loc="upper left")
    save(fig, path)


def grouped_bars(ax, scenarios: list[Scenario], probs, empirical: dict, h: float) -> None:
    width = 0.25
    x = np.arange(len(scenarios))
    for i, method in enumerate(METHODS):
        vals = [probs[(sc.name, method)][h] * 100 for sc in scenarios]
        ax.bar(x + (i - 1) * width, vals, width, label=method)
    ax.axhline(empirical[h] * 100, color="k", ls="--", lw=1.2, label="frequência histórica")
    ax.set_xticks(x, [sc.name for sc in scenarios])
    ax.set(title=f"Probabilidade de tocar 200K em {h:g} ano(s)", ylabel="%", ylim=(0, 100))
    ax.grid(alpha=0.25, axis="y")


def fig_probabilities(
    scenarios: list[Scenario], s0: float, probs, days, empirical: dict, cfg: Config, path: Path
) -> None:
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    t = np.linspace(0.05, max(HORIZONS), 200)
    hs = np.array(HORIZONS, dtype=float)
    bins = np.linspace(0, max(HORIZONS), 41)

    for sc, color in zip(scenarios, COLORS):
        ax[0, 0].plot(t, hit_probability(s0, cfg.target, sc.nu, sc.sigma, t) * 100, color=color, label=sc.name)
        ax[0, 0].plot(hs, [probs[(sc.name, METHODS[1])][h] * 100 for h in HORIZONS], "o", color=color, ms=5)
        ax[0, 0].plot(hs, [probs[(sc.name, METHODS[2])][h] * 100 for h in HORIZONS], "s", color=color, ms=5, mfc="none")
        d = days[(sc.name, METHODS[1])]
        hit_years = d[np.isfinite(d)] / TRADING_DAYS
        ax[0, 1].hist(
            hit_years, bins=bins, weights=np.full(hit_years.size, 100 / d.size), histtype="step", lw=1.8, color=color, label=sc.name
        )

    ax[0, 0].plot(hs, [empirical[h] * 100 for h in HORIZONS], "kx", ms=8, label="frequência histórica")
    ax[0, 0].set(title="Prob. acumulada de tocar 200K (linha: analítico | ○ MC | □ bootstrap)", xlabel="anos", ylabel="%", ylim=(0, 100))
    ax[0, 0].legend()
    ax[0, 1].set(title="Quando acontece o primeiro toque (% das trajetórias por faixa)", xlabel="anos", ylabel="% das trajetórias")
    ax[0, 1].legend()

    grouped_bars(ax[1, 0], scenarios, probs, empirical, 1)
    grouped_bars(ax[1, 1], scenarios, probs, empirical, 2)
    ax[1, 0].legend(fontsize=8)

    for a in ax[0]:
        a.grid(alpha=0.25)
    save(fig, path)


def fig_sensitivity(scenarios: list[Scenario], s0: float, cfg: Config, path: Path) -> None:
    mus = np.linspace(-0.05, 0.25, cfg.grid_size)
    sigmas = np.linspace(0.10, 0.40, cfg.grid_size)
    mu_g, sg_g = np.meshgrid(mus, sigmas)
    extent = [mus[0] * 100, mus[-1] * 100, sigmas[0] * 100, sigmas[-1] * 100]

    fig, ax = plt.subplots(1, 3, figsize=(19, 5.8))

    for a, h in zip(ax[:2], (1, 2)):
        grid = hit_probability(s0, cfg.target, mu_g - 0.5 * sg_g**2, sg_g, h) * 100
        im = a.imshow(grid, origin="lower", aspect="auto", extent=extent, vmin=0, vmax=100, cmap="RdYlGn")
        cs = a.contour(mus * 100, sigmas * 100, grid, levels=[25, 50, 75], colors="k", linewidths=0.8)
        a.clabel(cs, fmt="%d%%", fontsize=8)
        for sc, color in zip(scenarios, COLORS):
            a.scatter(sc.mu * 100, sc.sigma * 100, s=70, color=color, edgecolor="k", zorder=5, label=sc.name)
        a.set(title=f"P(tocar 200K em {h} ano(s)) em função de μ e σ", xlabel="μ anual (%)", ylabel="σ anual (%)")
        fig.colorbar(im, ax=a, label="%")
    ax[0].legend(loc="upper right", fontsize=8)

    ref = scenarios[0]
    mu_axis = np.linspace(-0.10, 0.30, 300)
    for h, ls in ((1, "-"), (2, "--")):
        p = hit_probability(s0, cfg.target, mu_axis - 0.5 * ref.sigma**2, ref.sigma, h) * 100
        ax[2].plot(mu_axis * 100, p, ls, color="k", label=f"{h} ano(s)")
    for sc, color in zip(scenarios[:2], COLORS):
        ax[2].axvspan(
            (sc.mu - 2 * sc.mu_se) * 100,
            (sc.mu + 2 * sc.mu_se) * 100,
            color=color,
            alpha=0.18,
            label=f"IC 95% de μ: {sc.name}",
        )
        ax[2].axvline(sc.mu * 100, color=color, lw=1.2)
    ax[2].set(
        title=f"Incerteza do drift (σ = {ref.sigma * 100:.0f}%)",
        xlabel="μ anual (%)",
        ylabel="P(tocar 200K) (%)",
        ylim=(0, 100),
    )
    ax[2].grid(alpha=0.25)
    ax[2].legend(fontsize=8)
    save(fig, path)


def main() -> None:
    cfg = Config()
    cfg.out_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    prices = load_prices(cfg)
    log_ret = np.log(prices).diff().dropna()
    scenarios = make_scenarios(log_ret)
    s0 = float(prices.iloc[-1])

    print(f"Último fechamento ({prices.index[-1]:%d/%m/%Y}): {s0:,.2f}")
    print(f"Alta necessária até {cfg.target:,.0f}: {(cfg.target / s0 - 1) * 100:.2f}%\n")
    for sc in scenarios:
        print(
            f"{sc.name:<22} mu = {sc.mu * 100:6.2f}% a.a. (EP {sc.mu_se * 100:4.1f} p.p.)"
            f" | sigma = {sc.sigma * 100:5.2f}% a.a."
        )

    probs, days, empirical = run_engines(prices, scenarios, cfg, rng)
    table = to_table(probs, days, empirical, scenarios)
    print("\nProbabilidade (%) de fechar >= meta ao menos uma vez dentro do horizonte:\n")
    print(table.to_string(index=False))
    table.to_csv(cfg.out_dir / "ibov_200k_resultados.csv", index=False, encoding="utf-8-sig")

    fig_context(prices, log_ret, cfg, cfg.out_dir / "1_contexto.png")
    fig_paths(scenarios, s0, probs, cfg, rng, cfg.out_dir / "2_trajetorias.png")
    fig_probabilities(scenarios, s0, probs, days, empirical, cfg, cfg.out_dir / "3_probabilidades.png")
    fig_sensitivity(scenarios, s0, cfg, cfg.out_dir / "4_sensibilidade.png")
    print(f"\nArquivos salvos em: {cfg.out_dir.resolve()}")


if __name__ == "__main__":
    main()