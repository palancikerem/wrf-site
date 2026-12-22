from datetime import datetime, timedelta, timezone
from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path("test_cikti")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TR_MONTHS = {
    1: "Oca", 2: "Şub", 3: "Mar", 4: "Nis", 5: "May", 6: "Haz",
    7: "Tem", 8: "Ağu", 9: "Eyl", 10: "Eki", 11: "Kas", 12: "Ara",
}


def fmt_tr_short(dt: pd.Timestamp) -> str:
    return f"{dt.day:02d} {TR_MONTHS[dt.month]}"


def fmt_tr_header(dt: pd.Timestamp) -> str:
    return f"{dt.day} {TR_MONTHS[dt.month]}"


def build_timeline(hist_days: int = 30, fc_days: int = 15):
    now = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    end_hist = pd.Timestamp(now) - timedelta(days=1)
    start_hist = end_hist - timedelta(days=hist_days - 1)
    hist_idx = pd.date_range(start=start_hist, end=end_hist, freq="D")
    fc_idx = pd.date_range(start=end_hist + timedelta(days=1), periods=fc_days, freq="D")
    return hist_idx, fc_idx


def style_axis(ax, hist_idx, fc_idx, ylabel: str, y_min=None):
    ax.set_facecolor("#ffffff")
    split_dt = hist_idx[-1] + timedelta(hours=12)

    # Tahmin bölgesi hafif mavi-gri gölge
    ax.axvspan(split_dt, fc_idx[-1] + timedelta(hours=6), color="#eef2f7", alpha=0.75, zorder=0)
    ax.axvline(split_dt, color="#4b5563", linestyle=":", linewidth=1.2, zorder=2)

    # Silik watermark
    mid_hist = hist_idx[len(hist_idx) // 2]
    mid_fc = fc_idx[len(fc_idx) // 2]
    y0, y1 = ax.get_ylim()
    if y_min is not None:
        y0 = y_min
        ax.set_ylim(bottom=y0)
    ymid = y0 + 0.45 * (y1 - y0)

    for x_pos in (mid_hist, mid_fc):
        ax.text(
            x_pos,
            ymid,
            "Kerem Palancı",
            fontsize=15,
            fontweight="semibold",
            color="#9ca3af",
            alpha=0.22,
            rotation=18,
            ha="center",
            va="center",
            zorder=1,
        )

    # X ekseni Türkçe kısa tarih (5 günde bir)
    ticks = list(hist_idx[::5]) + ([fc_idx[-1]] if (len(fc_idx) - 1) % 5 != 0 else list(fc_idx[4::5]))
    ticks = sorted(set(ticks))
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt_tr_short(t) for t in ticks], fontsize=8.5, color="#374151")
    ax.tick_params(axis="y", labelsize=8.5, colors="#374151")

    ax.set_ylabel(ylabel, fontsize=9.5, fontweight="bold", color="#111827")
    ax.grid(True, which="major", color="#e5e7eb", linestyle="--", linewidth=0.65, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#6b7280")


def add_frame_header_footer(fig, top_title: str, hist_idx, fc_idx):
    fig.patch.set_facecolor("#ffffff")
    fig.suptitle(
        f"{top_title}  |  Kerem Palancı",
        x=0.04,
        y=0.975,
        ha="left",
        va="top",
        fontsize=12.5,
        fontweight="bold",
        color="#111827",
    )
    footer_text = (
        f"Analiz & Grafik: Kerem Palancı   •   "
        f"Analiz: {fmt_tr_header(hist_idx[0])} – {fmt_tr_header(hist_idx[-1])}   •   "
        f"Modeller: GEFSv12, GFS Det"
    )
    fig.text(
        0.04,
        0.015,
        footer_text,
        ha="left",
        va="bottom",
        fontsize=8,
        color="#4b5563",
    )


def generate_all(hist_idx, fc_idx):
    rng = np.random.default_rng(20261222)
    n_h = len(hist_idx)
    n_f = len(fc_idx)
    t_h = np.arange(n_h, dtype=float)
    t_f = np.arange(1, n_f + 1, dtype=float)
    last_lbl = fmt_tr_header(hist_idx[-1])

    # ---------------------------------------------------------
    # 1) u10_zonal.png — 10hPa 60°K Zonal Rüzgar
    # ---------------------------------------------------------
    u_hist = 18.0 + 0.95 * t_h + 4.2 * np.sin(t_h * 0.28) + 1.5 * np.cos(t_h * 0.65)
    u_hist = np.clip(u_hist, 6.0, None)
    last_u = float(u_hist[-1])
    delta_u = float(u_hist[-1] - u_hist[-8]) if n_h >= 8 else 0.0

    gfs_u = last_u + 3.5 * np.sin(t_f * 0.42) * np.exp(-t_f / 14.0) - 0.55 * t_f
    gefs_ens = np.array([
        gfs_u + rng.normal(0, 1.2 + 0.35 * i, size=n_f) + 0.25 * i * np.sin(t_f * 0.35 + rng.uniform(0, 6))
        for i in range(21)
    ])
    p10_u = np.percentile(gefs_ens, 10, axis=0)
    p25_u = np.percentile(gefs_ens, 25, axis=0)
    p50_u = np.percentile(gefs_ens, 50, axis=0)
    p75_u = np.percentile(gefs_ens, 75, axis=0)
    p90_u = np.percentile(gefs_ens, 90, axis=0)

    fig, ax = plt.subplots(figsize=(12.5, 4.8), dpi=180)
    ax.set_title(
        f"10hPa 60°K Zonal Rüzgar  |  {last_lbl}: {last_u:.1f} m/s (Δu: {delta_u:+.1f})  |  "
        f"%50 Min: {np.min(p50_u):.1f} m/s  |  %25 Alt: {np.min(p25_u):.1f} m/s",
        loc="left",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
        pad=10,
    )
    ax.fill_between(fc_idx, p10_u, p90_u, color="#93c5fd", alpha=0.35, label="%10-%90")
    ax.fill_between(fc_idx, p25_u, p75_u, color="#3b82f6", alpha=0.28, label="%25-%75")
    ax.plot(fc_idx, p50_u, color="#1d4ed8", linewidth=1.8, label="%50")
    ax.plot(hist_idx, u_hist, color="#111827", linewidth=2.2, label="10hPa 60°K U")
    ax.scatter([hist_idx[-1]], [last_u], color="#1e3a8a", s=24, zorder=4)
    ax.axhline(0, color="#6b7280", linestyle="--", linewidth=0.9, label="0 m/s")
    ax.plot(fc_idx, np.mean(gefs_ens, axis=0), color="#2563eb", linestyle="--", linewidth=1.2, label="GEFSv12")
    ax.plot(fc_idx, gfs_u, color="#ea580c", linestyle="-.", linewidth=1.5, label="GFS Det")

    style_axis(ax, hist_idx, fc_idx, "Rüzgar (m/s)", y_min=0)
    ax.legend(loc="upper left", ncol=4, frameon=False, fontsize=7.8)
    add_frame_header_footer(fig, "Stratosferik Girdap, Gezegensel Dalgalar ve Eddy Isı Akışı", hist_idx, fc_idx)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.14)
    fig.savefig(OUT_DIR / "u10_zonal.png", facecolor="#ffffff")
    plt.close(fig)

    # ---------------------------------------------------------
    # 2) planetary_waves.png — Gezegensel Dalgalar (10 hPa)
    # ---------------------------------------------------------
    w1_h = np.clip(14.0 + 7.5 * np.sin(t_h * 0.34 + 0.5) + 3.0 * np.cos(t_h * 0.7), 1.0, None)
    w2_h = np.clip(7.0 + 5.0 * np.cos(t_h * 0.41) + 2.0 * np.sin(t_h * 0.85), 0.5, None)
    w1_f = np.clip(w1_h[-1] * np.exp(-t_f / 12.0) + 6.0 * np.abs(np.sin(t_f * 0.35)), 1.5, None)
    w2_f = np.clip(w2_h[-1] * np.exp(-t_f / 10.0) + 3.5 * np.abs(np.cos(t_f * 0.45)), 0.8, None)
    ratio_w1 = w1_h[-1] / max(w2_h[-1], 0.1)

    fig, ax = plt.subplots(figsize=(12.5, 4.6), dpi=180)
    ax.set_title(
        f"Gezegensel Dalgalar (10 hPa)  |  {last_lbl}: W1={w1_h[-1]:.0f}, W2={w2_h[-1]:.0f}  |  "
        f"Wave-1 Baskın ({ratio_w1:.2f})",
        loc="left",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
        pad=10,
    )
    ax.plot(hist_idx, w1_h, color="#d97706", linewidth=2.0, label="Wave-1")
    ax.plot(hist_idx, w2_h, color="#0d9488", linewidth=2.0, label="Wave-2")
    ax.plot(fc_idx, w1_f, color="#d97706", linestyle="--", linewidth=1.5)
    ax.plot(fc_idx, w2_f, color="#0d9488", linestyle="--", linewidth=1.5)
    ax.plot(fc_idx, w1_f * 1.15, color="#c2410c", linestyle="-.", linewidth=1.3)

    style_axis(ax, hist_idx, fc_idx, "Genlik", y_min=0)
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.2)
    add_frame_header_footer(fig, "Gezegensel Dalga Genlikleri (10 hPa)", hist_idx, fc_idx)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.14)
    fig.savefig(OUT_DIR / "planetary_waves.png", facecolor="#ffffff")
    plt.close(fig)

    # ---------------------------------------------------------
    # 3) eddy_heat_flux.png — Eddy Isı Akışı [v'T'] (100 hPa)
    # ---------------------------------------------------------
    ehf_h = np.clip(16.0 + 11.0 * np.sin(t_h * 0.45 - 0.4) + 5.0 * np.cos(t_h * 0.9), 2.0, None)
    ehf_gefs = np.clip(ehf_h[-1] + 8.0 * np.sin(t_f * 0.3) + 0.6 * t_f, 3.0, None)
    ehf_gfs = np.clip(ehf_h[-1] + 11.0 * np.cos(t_f * 0.35) + 0.8 * t_f, 3.0, None)

    fig, ax = plt.subplots(figsize=(12.5, 4.6), dpi=180)
    ax.set_title(
        f"Eddy Isı Akışı [v'T'] (100 hPa)  |  {last_lbl}: {ehf_h[-1]:.1f} K·m/s",
        loc="left",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
        pad=10,
    )
    ax.fill_between(hist_idx, 0, ehf_h, color="#cbd5e1", alpha=0.45)
    ax.plot(hist_idx, ehf_h, color="#111827", linewidth=2.0, label="Eddy Isı Akışı [v'T']")
    ax.plot(fc_idx, ehf_gefs, color="#2563eb", linestyle="--", linewidth=1.5, label="GEFSv12")
    ax.plot(fc_idx, ehf_gfs, color="#ea580c", linestyle="-.", linewidth=1.5, label="GFS Det")

    style_axis(ax, hist_idx, fc_idx, "v'T' (K·m/s)", y_min=0)
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=8.0)
    add_frame_header_footer(fig, "Meridyonel Eddy Isı Akışı (100 hPa)", hist_idx, fc_idx)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.14)
    fig.savefig(OUT_DIR / "eddy_heat_flux.png", facecolor="#ffffff")
    plt.close(fig)

    # ---------------------------------------------------------
    # 4) aam_index.png — AAM İndeksi
    # ---------------------------------------------------------
    aam_h = 0.4 + 1.2 * np.sin(t_h * 0.32) - 0.8 * np.cos(t_h * 0.55)
    aam_gefs = aam_h[-1] + 1.1 * np.sin(t_f * 0.38) - 0.04 * t_f
    aam_gfs = aam_h[-1] + 1.4 * np.sin(t_f * 0.42) - 0.28 * t_f

    fig, ax = plt.subplots(figsize=(12.5, 4.6), dpi=180)
    ax.set_title(
        f"AAM  |  {last_lbl}: {aam_h[-1]:+.2f}",
        loc="left",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
        pad=10,
    )
    ax.axhline(0, color="#6b7280", linewidth=0.9)
    ax.plot(hist_idx, aam_h, color="#1e3a8a", linewidth=2.2, label="AAM")
    ax.plot(fc_idx, aam_gefs, color="#2563eb", linestyle="--", linewidth=1.6, label="GEFSv12")
    ax.plot(fc_idx, aam_gfs, color="#ea580c", linestyle="-.", linewidth=1.6, label="GFS Det")

    style_axis(ax, hist_idx, fc_idx, "AAM indeksi")
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=8.2)
    add_frame_header_footer(fig, "Küresel Açısal Momentum (AAM)", hist_idx, fc_idx)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.14)
    fig.savefig(OUT_DIR / "aam_index.png", facecolor="#ffffff")
    plt.close(fig)

    # ---------------------------------------------------------
    # 5) mountain_torques.png — Bölgesel Dağ Torkları
    # ---------------------------------------------------------
    eamt_h = 0.2 + 1.1 * np.sin(t_h * 0.48 + 0.3) + 0.6 * np.cos(t_h * 0.95)
    namt_h = -0.1 + 1.2 * np.cos(t_h * 0.39 - 0.5) + 0.5 * np.sin(t_h * 0.8)
    eamt_f = eamt_h[-1] + 1.8 * np.sin(t_f * 0.75) - 0.12 * t_f
    namt_f = namt_h[-1] + 1.7 * np.cos(t_f * 0.68) + 0.15 * t_f

    fig, ax = plt.subplots(figsize=(12.5, 4.6), dpi=180)
    ax.set_title(
        f"Bölgesel Dağ Torkları  |  {last_lbl}: EAMT={eamt_h[-1]:+.2f}, NAMT={namt_h[-1]:+.2f}",
        loc="left",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
        pad=10,
    )
    ax.axhline(0, color="#6b7280", linewidth=0.9)
    ax.plot(hist_idx, eamt_h, color="#991b1b", linewidth=2.0, label="EAMT(Doğu Asya)")
    ax.plot(hist_idx, namt_h, color="#2563eb", linewidth=2.0, label="NAMT(Kuzey Amerika)")
    ax.plot(fc_idx, eamt_f, color="#991b1b", linestyle="-.", linewidth=1.4)
    ax.plot(fc_idx, namt_f, color="#2563eb", linestyle="-.", linewidth=1.4)

    style_axis(ax, hist_idx, fc_idx, "Tork indeksi")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=8.2)
    add_frame_header_footer(fig, "Bölgesel Dağ Torkları (EAMT & NAMT)", hist_idx, fc_idx)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.14)
    fig.savefig(OUT_DIR / "mountain_torques.png", facecolor="#ffffff")
    plt.close(fig)

    # ---------------------------------------------------------
    # 6) gwo_phase.png — GWO (Global Wind Oscillation)
    # ---------------------------------------------------------
    gwo_amp_h = 1.2 + 0.7 * np.sin(t_h * 0.25 + 0.4) + 0.25 * np.cos(t_h * 0.6)
    gwo_amp_gefs = gwo_amp_h[-1] + 0.45 * np.sin(t_f * 0.32)
    gwo_amp_gfs = gwo_amp_h[-1] + 0.65 * np.cos(t_f * 0.38)

    fig, ax = plt.subplots(figsize=(12.5, 4.6), dpi=180)
    ax.set_title(
        f"GWO Genlik / İndeksi  |  {last_lbl}: {gwo_amp_h[-1]:+.2f}",
        loc="left",
        fontsize=9.5,
        fontweight="bold",
        color="#111827",
        pad=10,
    )
    ax.axhline(0, color="#6b7280", linewidth=0.9)
    ax.plot(hist_idx, gwo_amp_h, color="#0f766e", linewidth=2.2, label="GWO Analiz")
    ax.plot(fc_idx, gwo_amp_gefs, color="#2563eb", linestyle="--", linewidth=1.6, label="GEFSv12")
    ax.plot(fc_idx, gwo_amp_gfs, color="#ea580c", linestyle="-.", linewidth=1.6, label="GFS Det")

    style_axis(ax, hist_idx, fc_idx, "GWO İndeksi")
    ax.legend(loc="upper left", ncol=3, frameon=False, fontsize=8.2)
    add_frame_header_footer(fig, "Global Wind Oscillation (GWO)", hist_idx, fc_idx)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.82, bottom=0.14)
    fig.savefig(OUT_DIR / "gwo_phase.png", facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    h_idx, f_idx = build_timeline(hist_days=30, fc_days=15)
    generate_all(h_idx, f_idx)
    print("6 ayrı görsel test_cikti/ klasörüne üretildi.")
