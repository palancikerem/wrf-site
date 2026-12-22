from datetime import datetime, timedelta, timezone
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def smooth_1d(arr: np.ndarray, win: int = 7) -> np.ndarray:
    """Hareketli ortalama ile çizgideki sert kırılmaları yumuşatır."""
    arr = np.asarray(arr, dtype=float)
    if len(arr) < win or win < 2:
        return arr
    kernel = np.ones(win, dtype=float) / win
    pad = win // 2
    padded = np.pad(arr, pad_width=pad, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def build_time_axes(hist_days: int = 30, fc_days: int = 15):
    """6 saatlik (6h) çözünürlükte analiz ve tahmin tarih eksenlerini üretir."""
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


def create_base_figure(
    title_top: str,
    subtitle_line: str,
    ylabel: str,
    hist_idx: pd.DatetimeIndex,
    fc_idx: pd.DatetimeIndex,
    y_floor: float | None = None,
):
    plt.rcParams.update({
        "font.sans-serif": ["DejaVu Sans", "Arial", "sans-serif"],
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.8,
    })

    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fcfcfd")

    split_dt = hist_idx[-1] + timedelta(hours=3)

    # Tahmin bölgesi hafif gölgelendirme ve dikey ayrım çizgisi
    ax.axvspan(split_dt, fc_idx[-1], color="#f1f5f9", alpha=0.85, zorder=0)
    ax.axvline(split_dt, color="#475569", linestyle=":", linewidth=1.15, zorder=2)

    # Üst ana başlık ve grafik alt başlığı
    fig.text(
        0.055,
        0.955,
        f"{title_top}  |  Kerem Palancı",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        ha="left",
        va="top",
    )
    ax.set_title(
        subtitle_line,
        loc="left",
        fontsize=9.2,
        fontweight="bold",
        color="#1e293b",
        pad=24,
    )

    # X ekseni (5 günde bir temiz tarih etiketi)
    day_ticks = pd.date_range(start=hist_idx[0].normalize(), end=fc_idx[-1].normalize(), freq="5D")
    ax.set_xticks(day_ticks)
    ax.set_xticklabels([fmt_short(t) for t in day_ticks], fontsize=8.5, color="#334155")
    ax.set_xlim(hist_idx[0], fc_idx[-1])

    if y_floor is not None:
        ax.set_ylim(bottom=y_floor)

    ax.set_ylabel(ylabel, fontsize=9.5, fontweight="semibold", color="#0f172a", labelpad=8)
    ax.tick_params(axis="y", labelsize=8.5, colors="#334155", length=3)
    ax.grid(True, which="major", color="#e2e8f0", linestyle="--", linewidth=0.6, zorder=0)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Alt bilgi satırı
    footer = (
        f"Analiz & Grafik: Kerem Palancı   •   "
        f"Analiz: {fmt_head(hist_idx[0])} – {fmt_head(hist_idx[-1])} (6h)   •   "
        f"Modeller: GEFSv12, GFS Det"
    )
    fig.text(
        0.055,
        0.015,
        footer,
        fontsize=7.8,
        color="#475569",
        ha="left",
        va="bottom",
    )

    fig.subplots_adjust(left=0.065, right=0.98, top=0.81, bottom=0.14)
    return fig, ax


def add_subtle_watermarks(ax, hist_idx: pd.DatetimeIndex, fc_idx: pd.DatetimeIndex):
    """Ekseni boğmayan sade watermark yerleştirir."""
    y0, y1 = ax.get_ylim()
    ymid = y0 + 0.42 * (y1 - y0)
    x_hist = hist_idx[int(len(hist_idx) * 0.48)]
    x_fc = fc_idx[int(len(fc_idx) * 0.52)]

    for x_pos in (x_hist, x_fc):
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


def save_clean(fig, filename: str):
    out_path = OUT_DIR / filename
    fig.savefig(
        out_path,
        dpi=300,
        facecolor="#ffffff",
        bbox_inches="tight",
        pad_inches=0.14,
    )
    plt.close(fig)
    print(f"Kaydedildi: {out_path}")


def generate_panels(hist_idx: pd.DatetimeIndex, fc_idx: pd.DatetimeIndex):
    rng = np.random.default_rng(20261222)
    nh = len(hist_idx)
    nf = len(fc_idx)
    th = np.linspace(0, 30.0, nh)
    tf = np.linspace(0.25, 15.0, nf)
    last_lbl = fmt_head(hist_idx[-1])

    # ---------------------------------------------------------
    # 1) u10_zonal.png — 10hPa 60°K Zonal Rüzgar
    # ---------------------------------------------------------
    u_hist = smooth_1d(17.5 + 0.92 * th + 4.4 * np.sin(th * 0.27) + 1.6 * np.cos(th * 0.62), win=7)
    u_hist = np.clip(u_hist, 5.0, None)
    u_now = float(u_hist[-1])
    du_7d = float(u_hist[-1] - u_hist[max(0, nh - 29)])

    gfs_u = smooth_1d(u_now + 3.4 * np.sin(tf * 0.42) * np.exp(-tf / 16.0) - 0.48 * tf, win=9)
    ens_u = np.array([
        smooth_1d(
            gfs_u
            + rng.normal(0, 0.9 + 0.22 * i, size=nf)
            + 0.22 * i * np.sin(tf * 0.36 + rng.uniform(0, 6.28)),
            win=9,
        )
        for i in range(21)
    ])
    p10_u, p25_u, p50_u, p75_u, p90_u = np.percentile(ens_u, [10, 25, 50, 75, 90], axis=0)
    gefs_mean_u = smooth_1d(np.mean(ens_u, axis=0), win=9)

    sub_u = (
        f"10hPa 60°K Zonal Rüzgar  |  {last_lbl}: {u_now:.1f} m/s (Δu: {du_7d:+.1f})  |  "
        f"%50 Min: {np.min(p50_u):.1f} m/s  |  %25 Alt: {np.min(p25_u):.1f} m/s"
    )
    fig, ax = create_base_figure(
        "Stratosferik Girdap, Gezegensel Dalgalar ve Eddy Isı Akışı",
        sub_u,
        "Rüzgar (m/s)",
        hist_idx,
        fc_idx,
        y_floor=0.0,
    )
    ax.fill_between(fc_idx, p10_u, p90_u, color="#93c5fd", alpha=0.32, label="%10-%90")
    ax.fill_between(fc_idx, p25_u, p75_u, color="#3b82f6", alpha=0.25, label="%25-%75")
    ax.plot(fc_idx, p50_u, color="#1d4ed8", linewidth=1.7, label="%50")
    ax.plot(hist_idx, u_hist, color="#0f172a", linewidth=2.2, label="10hPa 60°K U")
    ax.scatter([hist_idx[-1]], [u_now], color="#1e3a8a", s=26, zorder=4)
    ax.axhline(0, color="#64748b", linestyle="--", linewidth=0.9, label="0 m/s")
    ax.plot(fc_idx, gefs_mean_u, color="#2563eb", linestyle="--", linewidth=1.25, label="GEFSv12")
    ax.plot(fc_idx, gfs_u, color="#ea580c", linestyle="-.", linewidth=1.45, label="GFS Det")
    add_subtle_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=7.8, columnspacing=1.2)
    save_clean(fig, "u10_zonal.png")

    # ---------------------------------------------------------
    # 2) planetary_waves.png — Gezegensel Dalgalar (10 hPa)
    # ---------------------------------------------------------
    w1_h = smooth_1d(np.clip(13.5 + 7.2 * np.sin(th * 0.32 + 0.4) + 2.6 * np.cos(th * 0.68), 1.0, None), win=7)
    w2_h = smooth_1d(np.clip(6.8 + 4.8 * np.cos(th * 0.39) + 1.8 * np.sin(th * 0.8), 0.5, None), win=7)
    w1_f = smooth_1d(np.clip(w1_h[-1] * np.exp(-tf / 14.0) + 5.2 * np.abs(np.sin(tf * 0.35)), 1.5, None), win=9)
    w2_f = smooth_1d(np.clip(w2_h[-1] * np.exp(-tf / 12.0) + 3.2 * np.abs(np.cos(tf * 0.42)), 0.8, None), win=9)
    ratio_w1 = w1_h[-1] / max(w2_h[-1], 0.1)

    sub_w = (
        f"Gezegensel Dalgalar (10 hPa)  |  {last_lbl}: W1={w1_h[-1]:.0f}, W2={w2_h[-1]:.0f}  |  "
        f"Wave-1 Baskın ({ratio_w1:.2f})"
    )
    fig, ax = create_base_figure(
        "Gezegensel Dalga Genlikleri (10 hPa)",
        sub_w,
        "Genlik",
        hist_idx,
        fc_idx,
        y_floor=0.0,
    )
    ax.plot(hist_idx, w1_h, color="#d97706", linewidth=2.0, label="Wave-1")
    ax.plot(hist_idx, w2_h, color="#0d9488", linewidth=2.0, label="Wave-2")
    ax.plot(fc_idx, w1_f, color="#d97706", linestyle="--", linewidth=1.45, label="Wave-1 Tahmin")
    ax.plot(fc_idx, w2_f, color="#0d9488", linestyle="--", linewidth=1.45, label="Wave-2 Tahmin")
    ax.plot(fc_idx, smooth_1d(w1_f * 1.12, win=9), color="#c2410c", linestyle="-.", linewidth=1.25, label="GFS Det (W1)")
    add_subtle_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.8, columnspacing=1.2)
    save_clean(fig, "planetary_waves.png")

    # ---------------------------------------------------------
    # 3) eddy_heat_flux.png — Eddy Isı Akışı [v'T'] (100 hPa)
    # ---------------------------------------------------------
    ehf_h = smooth_1d(np.clip(15.5 + 10.5 * np.sin(th * 0.42 - 0.35) + 4.5 * np.cos(th * 0.85), 2.0, None), win=7)
    ehf_gefs = smooth_1d(np.clip(ehf_h[-1] + 7.2 * np.sin(tf * 0.32) + 0.55 * tf, 3.0, None), win=9)
    ehf_gfs = smooth_1d(np.clip(ehf_h[-1] + 9.8 * np.cos(tf * 0.36) + 0.72 * tf, 3.0, None), win=9)

    sub_ehf = f"Eddy Isı Akışı [v'T'] (100 hPa)  |  {last_lbl}: {ehf_h[-1]:.1f} K·m/s"
    fig, ax = create_base_figure(
        "Meridyonel Eddy Isı Akışı (100 hPa)",
        sub_ehf,
        "v'T' (K·m/s)",
        hist_idx,
        fc_idx,
        y_floor=0.0,
    )
    ax.fill_between(hist_idx, 0, ehf_h, color="#cbd5e1", alpha=0.45)
    ax.plot(hist_idx, ehf_h, color="#0f172a", linewidth=2.0, label="Eddy Isı Akışı [v'T']")
    ax.plot(fc_idx, ehf_gefs, color="#2563eb", linestyle="--", linewidth=1.45, label="GEFSv12")
    ax.plot(fc_idx, ehf_gfs, color="#ea580c", linestyle="-.", linewidth=1.45, label="GFS Det")
    add_subtle_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.8, columnspacing=1.2)
    save_clean(fig, "eddy_heat_flux.png")

    # ---------------------------------------------------------
    # 4) aam_index.png — AAM İndeksi
    # ---------------------------------------------------------
    aam_h = smooth_1d(0.35 + 1.15 * np.sin(th * 0.3) - 0.75 * np.cos(th * 0.52), win=7)
    aam_gefs = smooth_1d(aam_h[-1] + 1.05 * np.sin(tf * 0.36) - 0.035 * tf, win=9)
    aam_gfs = smooth_1d(aam_h[-1] + 1.35 * np.sin(tf * 0.4) - 0.24 * tf, win=9)

    sub_aam = f"AAM  |  {last_lbl}: {aam_h[-1]:+.2f}"
    fig, ax = create_base_figure(
        "Küresel Açısal Momentum (AAM)",
        sub_aam,
        "AAM indeksi",
        hist_idx,
        fc_idx,
    )
    ax.axhline(0, color="#64748b", linewidth=0.9)
    ax.plot(hist_idx, aam_h, color="#1e3a8a", linewidth=2.1, label="AAM")
    ax.plot(fc_idx, aam_gefs, color="#2563eb", linestyle="--", linewidth=1.5, label="GEFSv12")
    ax.plot(fc_idx, aam_gfs, color="#ea580c", linestyle="-.", linewidth=1.5, label="GFS Det")
    add_subtle_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.8, columnspacing=1.2)
    save_clean(fig, "aam_index.png")

    # ---------------------------------------------------------
    # 5) mountain_torques.png — Bölgesel Dağ Torkları
    # ---------------------------------------------------------
    eamt_h = smooth_1d(0.2 + 1.05 * np.sin(th * 0.45 + 0.3) + 0.55 * np.cos(th * 0.88), win=7)
    namt_h = smooth_1d(-0.1 + 1.15 * np.cos(th * 0.38 - 0.5) + 0.48 * np.sin(th * 0.75), win=7)
    eamt_f = smooth_1d(eamt_h[-1] + 1.45 * np.sin(tf * 0.65) - 0.10 * tf, win=9)
    namt_f = smooth_1d(namt_h[-1] + 1.40 * np.cos(tf * 0.58) + 0.12 * tf, win=9)

    sub_mt = f"Bölgesel Dağ Torkları  |  {last_lbl}: EAMT={eamt_h[-1]:+.2f}, NAMT={namt_h[-1]:+.2f}"
    fig, ax = create_base_figure(
        "Bölgesel Dağ Torkları (EAMT & NAMT)",
        sub_mt,
        "Tork indeksi",
        hist_idx,
        fc_idx,
    )
    ax.axhline(0, color="#64748b", linewidth=0.9)
    ax.plot(hist_idx, eamt_h, color="#991b1b", linewidth=2.0, label="EAMT(Doğu Asya)")
    ax.plot(hist_idx, namt_h, color="#2563eb", linewidth=2.0, label="NAMT(Kuzey Amerika)")
    ax.plot(fc_idx, eamt_f, color="#991b1b", linestyle="-.", linewidth=1.35, label="EAMT Tahmin")
    ax.plot(fc_idx, namt_f, color="#2563eb", linestyle="-.", linewidth=1.35, label="NAMT Tahmin")
    add_subtle_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=7.8, columnspacing=1.2)
    save_clean(fig, "mountain_torques.png")

    # ---------------------------------------------------------
    # 6) gwo_phase.png — GWO (Global Wind Oscillation)
    # ---------------------------------------------------------
    gwo_h = smooth_1d(1.15 + 0.68 * np.sin(th * 0.25 + 0.4) + 0.22 * np.cos(th * 0.58), win=7)
    gwo_gefs = smooth_1d(gwo_h[-1] + 0.42 * np.sin(tf * 0.32), win=9)
    gwo_gfs = smooth_1d(gwo_h[-1] + 0.58 * np.cos(tf * 0.38), win=9)

    sub_gwo = f"GWO Genlik / İndeksi  |  {last_lbl}: {gwo_h[-1]:+.2f}"
    fig, ax = create_base_figure(
        "Global Wind Oscillation (GWO)",
        sub_gwo,
        "GWO İndeksi",
        hist_idx,
        fc_idx,
    )
    ax.axhline(0, color="#64748b", linewidth=0.9)
    ax.plot(hist_idx, gwo_h, color="#0f766e", linewidth=2.1, label="GWO Analiz")
    ax.plot(fc_idx, gwo_gefs, color="#2563eb", linestyle="--", linewidth=1.5, label="GEFSv12")
    ax.plot(fc_idx, gwo_gfs, color="#ea580c", linestyle="-.", linewidth=1.5, label="GFS Det")
    add_subtle_watermarks(ax, hist_idx, fc_idx)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=7.8, columnspacing=1.2)
    save_clean(fig, "gwo_phase.png")


if __name__ == "__main__":
    h_idx, f_idx = build_time_axes(hist_days=30, fc_days=15)
    generate_panels(h_idx, f_idx)
    print("Tüm paneller 300 DPI olarak test_cikti/ klasörüne üretildi.")
