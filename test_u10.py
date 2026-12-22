from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

out_dir = Path("test_cikti")
out_dir.mkdir(parents=True, exist_ok=True)

# NCEP/NCAR Reanalysis 1 - 10 hPa günlük zonal rüzgar (uwnd)
url = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.derived/pressure/uwnd.mon.mean.nc"
ds = xr.open_dataset(url)

# Son 60 ayın 10 hPa seviyesinde 60N ortalama zonal rüzgarı (örnek hızlı test)
u10_60n = ds["uwnd"].sel(level=10, lat=60, method="nearest").isel(time=slice(-60, None))

plt.figure(figsize=(10, 4.5), dpi=150)
plt.plot(u10_60n["time"].values, u10_60n.values, color="#1f77b4", linewidth=1.8)
plt.axhline(0, color="#666666", linestyle="--", linewidth=1)
plt.title("10 hPa Zonal Rüzgar (60°N Yakını - NCEP/NCAR)")
plt.ylabel("Rüzgar Hızı (m/s)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(out_dir / "u10_zonal.png")
plt.close()
print("Tamamlandı: test_cikti/u10_zonal.png")
