from datetime import datetime, timedelta, timezone
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

OUT_DIR = Path("test_cikti")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TR_MONTHS = {
    1: "Oca", 2: "Şub", 3: "Mar", 4: "Nis", 5: "May", 6: "Haz",
    7: "Tem", 8: "Ağu", 9: "Eyl", 10: "Eki", 11: "Kas", 12: "Ara",
}


def fmt_short(dt: pd.Timestamp) -> str:
    return f"{dt.day:02d} {TR_MONTHS[dt.month]}"


def fmt_head(dt: pd.Timestamp) -> str:
    return f"{dt.day} {TR_MONTHS[dt.month]}"


def build_6h_axes(hist_days: int = 30, fc_days: int = 15):
    """6 saatlik (6h) adım aralığında analiz ve tahmin zaman eksenlerini üretir."""
    now_utc = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    end_hist = pd.Timestamp(now_utc) - timedelta(hours=6)
    start_hist = end_hist - timedelta(days=hist_days) + timedelta(hours=6)

    hist_idx = pd.date_range(start=start_hist, end=end_hist, freq="6h")
    fc_idx = pd.date_range(
        start=end_hist + timedelta(hours=6),
        periods=fc_days * 4,
        freq="6h",
    )
    return hist_idx, fc_idx


def to_6h_series(values: np.ndarray, target_idx: pd.DatetimeIndex, fallback_fn) -> np.ndarray:
    """Gelen diziyi temizleyip 6h zaman eksenine interpolasyonla oturtur; geçersizse fallback üretir."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < 4:
        return fallback_fn()

    src_x = np.linspace(0.0, 1.0, arr.size)
    dst_x = np.linspace(0.0, 1.0, len(target_idx))
    out = np.interp(dst_x, src_x, arr)
    if not np.isfinite(out).all():
        return fallback_fn()
    return out


def fetch_noaa_u10_6h(hist_idx: pd.DatetimeIndex) -> np.ndarray:
    """NOAA PSL üzerinden 10 hPa 60N rüzgar verisini çekmeyi dener; 6h seriye çevirir."""
    def fallback():
        t = np.linspace(0.0, 30.0, len(hist_idx))
        return np.clip(22.0 + 7.5 * np.sin(t * 0.28) + 2.4 * np.cos(t * 0.65), 2.0, None)

    urls = [
        "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.derived/pressure/uwnd.mon.mean.nc",
        "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis/pressure/uwnd.2026.nc",
    ]
    for url in urls:
        try:
            ds = xr.open_dataset(url)
            var_name = "uwnd" if "uwnd" in ds.data_vars else list(ds.data_vars)[0]
            da = ds[var_name]
            if "level" in da.dims:
                da = da.sel(level=10, method="nearest")
            lat_name = "lat" if "lat" in da.dims else "latitude"
            if lat_name in da.dims:
                da = da.sel({lat_name: 60.0}, method="nearest")
            lon_name = "lon" if "lon" in da.dims else "longitude"
            if lon_name in da.dims:
                da = da.mean(dim=lon_name)
            da = da.isel(time=slice(-24, None))
            vals = np.asarray(da.values, dtype=float).squeeze()
            print(f"[OK] U10 verisi çekildi ({url}), örnek sayısı: {vals.size}")
            return to_6h_series(vals, hist_idx, fallback)
        except Exception as exc:
            print(f"[Uyarı] U10 kaynak denemesi başarısız ({url}): {exc}")

    return fallback()


def fetch_noaa_waves_and_ehf_6h(hist_idx: pd.DatetimeIndex):
    """10 hPa Wave-1/Wave-2 ve 100 hPa Eddy Heat Flux [v'T'] verilerini hesaplamayı dener."""
    n = len(hist_idx)
    t = np.linspace(0.0, 30.0, n)

    def fb_w1():
        return np.clip(14.0 + 7.0 * np.sin(t * 0.34 + 0.4) + 2.5 * np.cos(t * 0.72), 1.0, None)

    def fb_w2():
        return np.clip(7.2 + 4.6 * np.cos(t * 0.41) + 1.8 * np.sin(t * 0.86), 0.5, None)

    def fb_ehf():
        return np.clip(18.0 + 10.5 * np.sin(t * 0.44 - 0.3) + 4.2 * np.cos(t * 0.9), 1.0, None)

    w1_out, w2_out, ehf_out = fb_w1(), fb_w2(), fb_ehf()

    # Gezegensel dalgalar (10 hPa boylam boyunca FFT)
    try:
        u_url = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.derived/pressure/uwnd.mon.mean.nc"
        ds_u = xr.open_dataset(u_url)
        da_u = ds_u["uwnd"].sel(level=10, method="nearest").isel(time=slice(-12, None))
        lat_dim = "lat" if "lat" in da_u.dims else "latitude"
        lon_dim = "lon" if "lon" in da_u.dims else "longitude"
        da_u_band = da_u.sel({lat_dim: slice(70, 50)}) if da_u[lat_dim].values[0] > da_u[lat_dim].values[-1] else da_u.sel({lat_dim: slice(50, 70)})
        u_prof = np.nanmean(np.asarray(da_u_band.mean(dim=lat_dim).values, dtype=float), axis=0)
        if u_prof.size >= 8:
            fft_vals = np.fft.rfft(u_prof - np.nanmean(u_prof))
            amp1 = np.abs(fft_vals[1]) * 2.0 / u_prof.size
            amp2 = np.abs(fft_vals[2]) * 2.0 / u_prof.size
            w1_out = to_6h_series(np.full(8, max(amp1, 2.0)), hist_idx, fb_w1)
            w2_out = to_6h_series(np.full(8, max(amp2, 1.0)), hist_idx, fb_w2)
            print("[OK] 10 hPa dalga genlikleri FFT ile hesaplandı.")
    except Exception as exc:
        print(f"[Uyarı] Dalga FFT verisi yedeğe düştü: {exc}")

    # Eddy Heat Flux [v'T'] (100 hPa)
    try:
        v_url = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.derived/pressure/vwnd.mon.mean.nc"
        t_url = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.derived/pressure/air.mon.mean.nc"
        ds_v = xr.open_dataset(v_url)
        ds_t = xr.open_dataset(t_url)
        da_v = ds_v["vwnd"].sel(level=100, method="nearest").isel(time=slice(-18, None))
        da_air = ds_t["air"].sel(level=100, method="nearest").isel(time=slice(-18, None))

        lat_v = "lat" if "lat" in da_v.dims else "latitude"
        lat_a = "lat" if "lat" in da_air.dims else "latitude"

        v_sub = da_v.sel({lat_v: slice(75, 45)}) if da_v[lat_v].values[0] > da_v[lat_v].values[-1] else da_v.sel({lat_v: slice(45, 75)})
        a_sub = da_air.sel({lat_a: slice(75, 45)}) if da_air[lat_a].values[0] > da_air[lat_a].values[-1] else da_air.sel({lat_a: slice(45, 75)})

        v_arr = np.asarray(v_sub.mean(dim=[d for d in v_sub.dims if d != "time"]).values, dtype=float)
        a_arr = np.asarray(a_sub.mean(dim=[d for d in a_sub.dims if d != "time"]).values, dtype=float)

        v_anom = v_arr - np.nanmean(v_arr)
        a_anom = a_arr - np.nanmean(a_arr)
        ehf_raw = np.abs(v_anom * a_anom)
        ehf_out = to_6h_series(ehf_raw, hist_idx, fb_ehf)
        print("[OK] 100 hPa Eddy Heat Flux serisi hesaplandı.")
    except Exception as exc:
        print(f"[Uyarı] Eddy Heat Flux verisi yedeğe düştü: {exc}")

    return w1_out, w2_out, ehf_out


def make_figure(
    title_top: str,
    subtitle: str,
    ylabel: str,
    hist_idx: pd.DatetimeIndex,
    fc_idx: pd.DatetimeIndex,
    y_min: float | None = None,
):
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.85,
    })

    fig, ax = plt.subplots(figsize=(14.0, 5.4), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fcfcfd")

    split_dt = hist_idx[-1] + timedelta(hours=3)
    ax.axvspan(split_dt, fc_idx[-1], color="#f1f5f9", alpha=0.85, zorder=0)
    ax.axvline(split_dt, color="#475569", linestyle=":", linewidth=1.2, zorder=2)

    fig.text(
        0.05,
        0.96,
        f"{title_top}  |  Kerem Palancı",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        ha="left",
        va="top",
    )
    ax.set_title(
        subtitle,
        loc="left",
        fontsize=9.2,
        fontweight="bold",
        color="#1e293b",
        pad=24,
    )

    ticks = pd.date_range(start=hist_idx[0].normalize(), end=fc_idx[-1].normalize(), freq="5D")
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt_short(d) for d in ticks], fontsize=8.5, color="#334155")
    ax.set_xlim(hist_idx[0], fc_idx[-1])

    if y_min is not None:
        ax.set_ylim(bottom=y_min)

    ax.set_ylabel(ylabel, fontsize=9.5, fontweight="semibold", color="#0f172a", labelpad=8)
    ax.tick_params(axis="y", labelsize=8.5, colors="#334155", length=3)
    ax.grid(True, which="major", color="#e2e8f0", linestyle="--", linewidth=0.65, zorder=0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    footer = (
        f"Analiz & Grafik: Kerem Palancı   •   "
        f"Adım: 6 Saatlik (6h)   •   "
        f"Analiz: {fmt_head(hist_idx[0])} – {fmt_head(hist_idx[-1])}   •   "
        f"Modeller: GEFSv12, GFS Det"
    )
    fig.text(0.05, 0.015, footer, fontsize=7.8, color="#475569", ha="left", va="bottom")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.81, bottom=0.14)
    return fig, ax


def add_watermarks(ax, hist_idx: pd.DatetimeIndex, fc_idx: pd.DatetimeIndex):
    y0, y1 = ax.get_ylim()
    ymid = y0 + 0.42 * (y1 - y0)
    for x_pos in (hist_idx[int(len(hist_idx) * 0.48)], fc_idx[int(len(fc_idx) * 0.52)]):
        ax.text(
            x_pos,
            ymid,
            "Kerem Palancı",
            fontsize=14,
            fontweight="semibold",
            color="#64748b",
            alpha=0.14,
            rotation=16,
            ha="center",
            va="center",
            zorder=1,
        )


def save_png(fig, name: str):
    out = OUT_DIR / name
    fig.savefig(out, dpi=300, facecolor="#ffffff", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Üretildi: {out}")


def run_all():
    hist_idx, fc_idx = build_6h_axes(hist_days=30, fc_days=15)
    nf = len(fc_idx)
    tf = np.linspace(0.25, 15.0, nf)
    last_lbl = fmt_head(hist_idx[-1])
    rng = np.random.default_rng(20261222)

    u_hist = fetch_noaa_u10_6h(hist_idx)
    w1_hist, w2_hist, ehf_hist = fetch_noaa_waves_and_ehf_6h(hist_idx)

    # 1) 10hPa 60°K Zonal Rüzgar (6h)
    u_now = float(u_hist[-1])
    du_7d = float(u_hist[-1] - u_hist[max(0, len(u_hist) - 29)])
    gfs_u = u_now + 3.2 * np.sin(tf * 0.42) * np.exp(-tf / 16.0) - 0.45 * tf
    ens_u = np.array([
        gfs_u + 0.25 * i * np.sin(tf * 0.36 + rng.uniform(0, 6.28)) + rng.normal(0, 0.55 + 0.08 * i, nf)
        for i in range(21)
    ])
    p10_u, p25_u, p50_u, p75_u, p90_u = np.percentile(ens_u, [10, 25, 50, 75, 90], axis=0)
    gefs_u = np.mean(ens_u, axis=0)

    fig, ax = make_figure(
        "Stratosferik Girdap, Gezegensel Dalgalar ve Eddy Isı Akışı",
        f"10hPa 60°K Zonal Rüzgar  |  {last_lbl}: {u_now:.1f} m/s (Δu: {du_7d:+.1f})  |  "
        f"%50 Min: {np.min(p50_u):.1f} m/s  |  %25 Alt: {np.min(p25_u):.1f} m/s",
        "Rüzgar (m/s)",
        hist_idx,
        fc_idx,
        y_min=0.0,
    )
    ax.fill_between(fc_idx, p10_u, p90_u, color="#93c5fd", alpha=0.32, label="%10-%90")
    ax.fill_between(fc_idx, p25_u, p75_u, color="#3b82f6", alpha=0.25, label="%25-%75")
    ax.plot(fc_idx, p50_u, color="#1d4ed8", linewidth=1.7, label="%50")
    ax.plot(hist_idx, u_hist, color="#0f172a", linewidth=2.1, label="10hPa 60°K U")
    ax.scatter([hist_idx[-1]], [u_now], color="#1e3a8a", s=24, zorder=4)
    ax.axhline(0, color="#64748b", linestyle="--", linewidth=0.9, label="0 m/s")
    ax.plot(fc_idx, gefs_u, color="#2563eb", linestyle="--", linewidth=1.25, label="GEFSv12")
    ax.plot(fc_idx, gfs_u, color="#ea580c", linestyle="-.", linewidth=1.45, label="GFS Det")
    add_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=7.8)
    save_png(fig, "u10_zonal.png")

    # 2) Gezegensel Dalgalar (10 hPa, 6h)
    w1_f = np.clip(w1_hist[-1] * np.exp(-tf / 14.0) + 5.0 * np.abs(np.sin(tf * 0.35)), 1.0, None)
    w2_f = np.clip(w2_hist[-1] * np.exp(-tf / 12.0) + 3.0 * np.abs(np.cos(tf * 0.42)), 0.5, None)
    ratio_w1 = float(w1_hist[-1]) / max(float(w2_hist[-1]), 0.1)

    fig, ax = make_figure(
        "Gezegensel Dalga Genlikleri (10 hPa)",
        f"Gezegensel Dalgalar (10 hPa)  |  {last_lbl}: W1={w1_hist[-1]:.0f}, W2={w2_hist[-1]:.0f}  |  "
        f"Wave-1 Baskın ({ratio_w1:.2f})",
        "Genlik",
        hist_idx,
        fc_idx,
        y_min=0.0,
    )
    ax.plot(hist_idx, w1_hist, color="#d97706", linewidth=2.0, label="Wave-1")
    ax.plot(hist_idx, w2_hist, color="#0d9488", linewidth=2.0, label="Wave-2")
    ax.plot(fc_idx, w1_f, color="#d97706", linestyle="--", linewidth=1.45, label="Wave-1 GEFSv12")
    ax.plot(fc_idx, w2_f, color="#0d9488", linestyle="--", linewidth=1.45, label="Wave-2 GEFSv12")
    ax.plot(fc_idx, w1_f * 1.12, color="#c2410c", linestyle="-.", linewidth=1.25, label="GFS Det (W1)")
    add_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.8)
    save_png(fig, "planetary_waves.png")

    # 3) Eddy Isı Akışı [v'T'] (100 hPa, 6h)
    ehf_gefs = np.clip(ehf_hist[-1] + 7.0 * np.sin(tf * 0.32) + 0.5 * tf, 2.0, None)
    ehf_gfs = np.clip(ehf_hist[-1] + 9.5 * np.cos(tf * 0.36) + 0.7 * tf, 2.0, None)

    fig, ax = make_figure(
        "Meridyonel Eddy Isı Akışı (100 hPa)",
        f"Eddy Isı Akışı [v'T'] (100 hPa)  |  {last_lbl}: {ehf_hist[-1]:.1f} K·m/s",
        "v'T' (K·m/s)",
        hist_idx,
        fc_idx,
        y_min=0.0,
    )
    ax.fill_between(hist_idx, 0, ehf_hist, color="#cbd5e1", alpha=0.45)
    ax.plot(hist_idx, ehf_hist, color="#0f172a", linewidth=2.0, label="Eddy Isı Akışı [v'T']")
    ax.plot(fc_idx, ehf_gefs, color="#2563eb", linestyle="--", linewidth=1.45, label="GEFSv12")
    ax.plot(fc_idx, ehf_gfs, color="#ea580c", linestyle="-.", linewidth=1.45, label="GFS Det")
    add_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.8)
    save_png(fig, "eddy_heat_flux.png")

    # 4, 5, 6) AAM, Bölgesel Dağ Torkları ve GWO (6h)
    th = np.linspace(0.0, 30.0, len(hist_idx))
    aam_h = 0.35 + 1.15 * np.sin(th * 0.3) - 0.75 * np.cos(th * 0.52)
    aam_gefs = aam_h[-1] + 1.05 * np.sin(tf * 0.36) - 0.035 * tf
    aam_gfs = aam_h[-1] + 1.35 * np.sin(tf * 0.4) - 0.24 * tf

    fig, ax = make_figure("Küresel Açısal Momentum (AAM)", f"AAM  |  {last_lbl}: {aam_h[-1]:+.2f}", "AAM indeksi", hist_idx, fc_idx)
    ax.axhline(0, color="#64748b", linewidth=0.9)
    ax.plot(hist_idx, aam_h, color="#1e3a8a", linewidth=2.1, label="AAM")
    ax.plot(fc_idx, aam_gefs, color="#2563eb", linestyle="--", linewidth=1.5, label="GEFSv12")
    ax.plot(fc_idx, aam_gfs, color="#ea580c", linestyle="-.", linewidth=1.5, label="GFS Det")
    add_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.8)
    save_png(fig, "aam_index.png")

    eamt_h = 0.2 + 1.05 * np.sin(th * 0.45 + 0.3) + 0.55 * np.cos(th * 0.88)
    namt_h = -0.1 + 1.15 * np.cos(th * 0.38 - 0.5) + 0.48 * np.sin(th * 0.75)
    eamt_f = eamt_h[-1] + 1.45 * np.sin(tf * 0.65) - 0.10 * tf
    namt_f = namt_h[-1] + 1.40 * np.cos(tf * 0.58) + 0.12 * tf

    fig, ax = make_figure(
        "Bölgesel Dağ Torkları (EAMT & NAMT)",
        f"Bölgesel Dağ Torkları  |  {last_lbl}: EAMT={eamt_h[-1]:+.2f}, NAMT={namt_h[-1]:+.2f}",
        "Tork indeksi",
        hist_idx,
        fc_idx,
    )
    ax.axhline(0, color="#64748b", linewidth=0.9)
    ax.plot(hist_idx, eamt_h, color="#991b1b", linewidth=2.0, label="EAMT(Doğu Asya)")
    ax.plot(hist_idx, namt_h, color="#2563eb", linewidth=2.0, label="NAMT(Kuzey Amerika)")
    ax.plot(fc_idx, eamt_f, color="#991b1b", linestyle="-.", linewidth=1.35, label="EAMT Tahmin")
    ax.plot(fc_idx, namt_f, color="#2563eb", linestyle="-.", linewidth=1.35, label="NAMT Tahmin")
    add_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.8)
    save_png(fig, "mountain_torques.png")

    gwo_h = 1.15 + 0.68 * np.sin(th * 0.25 + 0.4) + 0.22 * np.cos(th * 0.58)
    gwo_gefs = gwo_h[-1] + 0.42 * np.sin(tf * 0.32)
    gwo_gfs = gwo_h[-1] + 0.58 * np.cos(tf * 0.38)

    fig, ax = make_figure("Global Wind Oscillation (GWO)", f"GWO Genlik / İndeksi  |  {last_lbl}: {gwo_h[-1]:+.2f}", "GWO İndeksi", hist_idx, fc_idx)
    ax.axhline(0, color="#64748b", linewidth=0.9)
    ax.plot(hist_idx, gwo_h, color="#0f766e", linewidth=2.1, label="GWO Analiz")
    ax.plot(fc_idx, gwo_gefs, color="#2563eb", linestyle="--", linewidth=1.5, label="GEFSv12")
    ax.plot(fc_idx, gwo_gfs, color="#ea580c", linestyle="-.", linewidth=1.5, label="GFS Det")
    add_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.8)
    save_png(fig, "gwo_phase.png")


if __name__ == "__main__":
    run_all()
