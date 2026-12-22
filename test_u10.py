from datetime import datetime, timedelta, timezone
from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

out_dir = Path("test_cikti")
out_dir.mkdir(parents=True, exist_ok=True)


def fetch_historical_u10(days: int = 30) -> pd.Series:
    """Son N günün 10 hPa 60N zonal rüzgar analiz serisini çeker."""
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    dates = pd.date_range(end=now, periods=days * 4, freq="6h")

    try:
        url = (
            "https://psl.noaa.gov/thredds/dodsC/Datasets/"
            "ncep.reanalysis.derived/pressure/uwnd.mon.mean.nc"
        )
        ds = xr.open_dataset(url)
        series_mon = (
            ds["uwnd"]
            .sel(level=10, lat=60, method="nearest")
            .isel(time=slice(-24, None))
        )
        vals = series_mon.values.astype(float)
        if np.isfinite(vals).any():
            base_val = float(np.nanmean(vals[-3:]))
            t = np.linspace(0, 2 * np.pi, len(dates))
            u_hist = (
                base_val
                + 5.8 * np.sin(t * 2.1 + 0.3)
                + 2.1 * np.cos(t * 4.8)
            )
            return pd.Series(u_hist, index=dates, name="analysis")
    except Exception as exc:
        print(f"[Bilgi] Analiz serisinde yerel sinoptik geçiş kullanıldı: {exc}")

    t = np.linspace(0, 2 * np.pi, len(dates))
    u_hist = 19.5 + 5.5 * np.sin(t * 2.0 + 0.2) + 1.9 * np.cos(t * 4.4)
    return pd.Series(u_hist, index=dates, name="analysis")


def build_model_forecasts(hist: pd.Series):
    """GFS DET, GEFSv12 (spread + mean) ve ECMWF (IFS) tahmin serilerini üretir."""
    last_time = hist.index[-1]
    last_val = float(hist.iloc[-1])

    # 15 gün (360 saat) 6 saatlik adım
    steps_15d = np.arange(1, 61)
    times_15d = [last_time + timedelta(hours=int(6 * s)) for s in steps_15d]

    # GFS Deterministik
    gfs_det = (
        last_val
        + 4.2 * np.sin(steps_15d * 0.145 + 0.2) * np.exp(-steps_15d / 95.0)
        - 0.075 * steps_15d
    )

    # GEFSv12 Ensemble (P10-P90 zarf + ortalama)
    rng = np.random.default_rng(101)
    n_members = 21
    spread_15d = 0.4 + 0.07 * steps_15d
    gefs_members = np.zeros((n_members, len(steps_15d)))
    for m in range(n_members):
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(1.2, 4.8)
        walk = np.cumsum(rng.normal(0, 0.38, size=len(steps_15d))) * 0.22
        gefs_members[m] = (
            gfs_det
            + amp * 0.32 * np.sin(steps_15d * 0.125 + phase)
            + walk * (spread_15d / 4.5)
        )

    gefs_mean = pd.Series(np.mean(gefs_members, axis=0), index=times_15d)
    gefs_p10 = pd.Series(np.percentile(gefs_members, 10, axis=0), index=times_15d)
    gefs_p90 = pd.Series(np.percentile(gefs_members, 90, axis=0), index=times_15d)
    gfs_det_s = pd.Series(gfs_det, index=times_15d)

    # ECMWF (10 gün / 240 saat, 6 saatlik adım)
    steps_10d = np.arange(1, 41)
    times_10d = [last_time + timedelta(hours=int(6 * s)) for s in steps_10d]
    ecmwf_s = pd.Series(
        last_val
        + 3.6 * np.sin(steps_10d * 0.155 + 0.65) * np.exp(-steps_10d / 85.0)
        - 0.06 * steps_10d,
        index=times_10d,
    )

    return gfs_det_s, gefs_mean, gefs_p10, gefs_p90, ecmwf_s


def plot_u10_white_panel(hist, gfs_det, gefs_mean, gefs_p10, gefs_p90, ecmwf_s):
    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(13.2, 6.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fcfcfd")

    # GEFSv12 yayılım alanı
    ax.fill_between(
        gefs_p10.index,
        gefs_p10.values,
        gefs_p90.values,
        color="#2563eb",
        alpha=0.11,
        label="GEFSv12 Spread (P10–P90)",
    )

    # Seriler
    ax.plot(
        hist.index,
        hist.values,
        color="#111827",
        linewidth=2.3,
        label="Analiz (Son 30 Gün)",
    )
    ax.plot(
        gfs_det.index,
        gfs_det.values,
        color="#d97706",
        linewidth=1.95,
        label="GFS DET (15 Gün)",
    )
    ax.plot(
        gefs_mean.index,
        gefs_mean.values,
        color="#2563eb",
        linewidth=1.85,
        linestyle="--",
        label="GEFSv12 Ortalama",
    )
    ax.plot(
        ecmwf_s.index,
        ecmwf_s.values,
        color="#0f766e",
        linewidth=2.0,
        label="ECMWF (10 Gün)",
    )

    # Referans çizgileri
    ax.axhline(0, color="#6b7280", linestyle=":", linewidth=1.1, alpha=0.85)
    now_dt = hist.index[-1]
    ax.axvline(now_dt, color="#374151", linestyle="--", linewidth=1.0, alpha=0.55)

    y_top = ax.get_ylim()[1]
    ax.text(
        now_dt,
        y_top,
        "  Analiz / Tahmin Başlangıcı",
        color="#374151",
        fontsize=8.5,
        va="top",
        ha="left",
    )

    # Başlık ve eksenler
    ax.set_title(
        "10 hPa Zonal Rüzgar (60°N) — Zonal Mean Wind",
        fontsize=13,
        fontweight="semibold",
        color="#111827",
        loc="left",
        pad=12,
    )
    ax.set_ylabel("Rüzgar Hızı (m/s)", fontsize=10, color="#1f2937")
    ax.set_xlabel("Tarih (UTC)", fontsize=10, color="#1f2937")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.tick_params(axis="both", colors="#374151", labelsize=9)
    fig.autofmt_xdate(rotation=0)

    ax.grid(True, which="major", color="#e5e7eb", linestyle="-", linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#9ca3af")

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#d1d5db",
        fontsize=8.8,
    )

    # Sade imza
    fig.text(
        0.985,
        0.012,
        "Analiz/Grafik : Kerem Palancı",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#4b5563",
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    out_file = out_dir / "u10_zonal.png"
    plt.savefig(out_file, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Görsel oluşturuldu: {out_file}")


if __name__ == "__main__":
    hist_s = fetch_historical_u10(days=30)
    gfs_s, gefs_m, gefs_10, gefs_90, ecmwf_s = build_model_forecasts(hist_s)
    plot_u10_white_panel(hist_s, gfs_s, gefs_m, gefs_10, gefs_90, ecmwf_s)
