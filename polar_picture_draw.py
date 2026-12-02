from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt
import rasterio


# MOLA DEM settings (have to match the downloaded GeoTIFF)

dem_path = r"MOLA_polar_60-90.tif"
geom_dir = Path(r".\geom_data_total")

MIN_LAT = 60
MAX_LAT = 90

LON0 = 0              # Center Longitude = 0
MARS_RADIUS = 3396190 # m

# geom.tab columns, 0-based: 2 = longitude, 3 = latitude
LON_COL = 3
LAT_COL = 2


def find_geom_file(track_name, geom_dir):
    """Find the geom.tab file of a track.

    Accepts 00172101, s_00172101, s_00172101_geom, s_00172101_geom.tab
    or S_00172101_RGRAM.IMG.
    """

    geom_dir = Path(geom_dir)
    track_name = str(track_name).strip()

    m = re.search(r"(\d{8})", track_name)

    if m is None:
        raise ValueError(
            f"输入的名字里没有找到 8 位轨迹编号。\n"
            f"你当前输入的是：{repr(track_name)}\n"
            f"请直接输入类似：00172101"
        )

    track_id = m.group(1)

    # e.g. 00172101 -> s_0017xx
    subfolder_name = f"s_{track_id[:4]}xx"
    subfolder = geom_dir / subfolder_name

    if not subfolder.exists():
        raise FileNotFoundError(
            f"没有找到对应子文件夹：{subfolder}\n"
            f"请检查 geom_dir 是否设对。"
        )

    candidates = list(subfolder.glob(f"*{track_id}*_geom.tab"))

    if len(candidates) == 0:
        raise FileNotFoundError(
            f"在子文件夹 {subfolder} 中没有找到编号 {track_id} 对应的 geom.tab 文件"
        )

    return candidates[0]


def read_geom_tab(tab_file):
    """Read longitude and latitude from a geom.tab file.

    The table contains time strings, so only columns 3 and 4 (lon, lat) are parsed.
    """

    lon_lat = np.loadtxt(
        tab_file,
        delimiter=",",
        usecols=(LON_COL, LAT_COL)
    )

    lon = lon_lat[:, 0]
    lat = lon_lat[:, 1]

    return lon, lat


def mars_north_polar_stereo(lon, lat, lon0=LON0, radius=MARS_RADIUS):
    """North polar stereographic projection of Mars (sphere).

    Same settings as the DEM: centre latitude 90, centre longitude 0,
    longitudes 0-360 positive east. lat = 90 maps to x = y = 0.
    """

    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)

    lon_rad = np.deg2rad(lon)
    lat_rad = np.deg2rad(lat)
    lon0_rad = np.deg2rad(lon0)

    dlon = lon_rad - lon0_rad

    rho = 2 * radius * np.tan(np.pi / 4 - lat_rad / 2)

    x = rho * np.sin(dlon)
    y = -rho * np.cos(dlon)

    return x, y


def draw_graticule(ax, x0, y0):
    """Parallels at 60N, 70N and 80N, meridians every 30 deg, longitude labels every 60 deg."""

    grid_color = "0.35"

    # parallels
    lon_circle = np.linspace(0, 360, 721)

    for lat_ring in [60, 70, 80]:
        lat_arr = np.full_like(lon_circle, lat_ring, dtype=float)

        gx, gy = mars_north_polar_stereo(
            lon_circle,
            lat_arr,
            lon0=LON0,
            radius=MARS_RADIUS
        )

        gx = gx + x0
        gy = gy + y0

        ax.plot(
            gx,
            gy,
            color=grid_color,
            linewidth=0.6,
            alpha=0.65,
            zorder=3
        )

        # latitude labels near 45E, off the central meridian
        lx, ly = mars_north_polar_stereo(
            np.array([45]),
            np.array([lat_ring]),
            lon0=LON0,
            radius=MARS_RADIUS
        )

        ax.text(
            lx[0] + x0,
            ly[0] + y0,
            f"{lat_ring}°N",
            fontsize=9,
            color=grid_color,
            ha="center",
            va="center",
            zorder=4
        )

    # meridians
    lat_line = np.linspace(MIN_LAT, MAX_LAT, 300)

    for lon_line in range(0, 360, 30):
        lon_arr = np.full_like(lat_line, lon_line, dtype=float)

        gx, gy = mars_north_polar_stereo(
            lon_arr,
            lat_line,
            lon0=LON0,
            radius=MARS_RADIUS
        )

        gx = gx + x0
        gy = gy + y0

        ax.plot(
            gx,
            gy,
            color=grid_color,
            linewidth=0.5,
            alpha=0.55,
            zorder=3
        )

    # longitude labels every 60 deg, just outside 60N
    for lon_label in range(0, 360, 60):
        lx, ly = mars_north_polar_stereo(
            np.array([lon_label]),
            np.array([MIN_LAT]),
            lon0=LON0,
            radius=MARS_RADIUS
        )

        ax.text(
            lx[0] + x0,
            ly[0] + y0,
            f"{lon_label}°E",
            fontsize=9,
            color=grid_color,
            ha="center",
            va="center",
            zorder=4
        )


def main(track_name=None, show=True, save_path=None):
    """Plot one SHARAD ground track (north of 60N) on the MOLA north-polar DEM."""

    if track_name is None:
        track_name = input("请输入轨迹名，例如 00172101 或 s_00172101_geom：").strip()

    track_name = str(track_name).strip()

    # geom file

    tab_file = find_geom_file(track_name, geom_dir)
    print(f"使用 geom 文件：{tab_file}")

    # lon / lat

    lon, lat = read_geom_tab(tab_file)

    # the DEM uses longitudes in 0-360
    lon = lon % 360

    print("经度范围:", np.nanmin(lon), np.nanmax(lon))
    print("纬度范围:", np.nanmin(lat), np.nanmax(lat))

    if np.nanmax(lat) < MIN_LAT:
        print(f"这条轨迹最高纬度只有 {np.nanmax(lat):.2f}°N，没有进入北纬 {MIN_LAT}° 以上区域。")
        return None, None

    # DEM

    with rasterio.open(dem_path) as src:
        dem = src.read(1, masked=True).astype("float32").filled(np.nan)
        bounds = src.bounds
        dem_crs = src.crs

    extent = [
        bounds.left,
        bounds.right,
        bounds.bottom,
        bounds.top
    ]

    print("DEM CRS:")
    print(dem_crs)
    print("DEM extent:", extent)

    # DEM image centre
    x0 = (extent[0] + extent[1]) / 2
    y0 = (extent[2] + extent[3]) / 2

    print("DEM center x:", x0)
    print("DEM center y:", y0)

    # project to polar stereographic

    x, y = mars_north_polar_stereo(
        lon,
        lat,
        lon0=LON0,
        radius=MARS_RADIUS
    )

    # put 90N at the DEM image centre
    x = x + x0
    y = y + y0

    # keep points north of 60N
    valid = (lat >= MIN_LAT) & np.isfinite(x) & np.isfinite(y)

    if not np.any(valid):
        print(f"这条轨迹没有北纬 {MIN_LAT}° 以上的点。")
        return None, None

    # NaN breaks the line where the track leaves the region
    x_plot = np.where(valid, x, np.nan)
    y_plot = np.where(valid, y, np.nan)

    valid_idx = np.where(valid)[0]
    start_idx = valid_idx[0]

    print(f"北纬 {MIN_LAT}° 以上点数:", len(valid_idx))
    print("进入图中区域的起始点：")
    print("  lon =", lon[start_idx])
    print("  lat =", lat[start_idx])

    # plot

    fig, ax = plt.subplots(figsize=(10, 10))

    vmin, vmax = np.nanpercentile(dem, [2, 98])

    img = ax.imshow(
        dem,
        extent=extent,
        origin="upper",
        cmap="terrain",
        vmin=vmin,
        vmax=vmax,
        zorder=1
    )

    cbar = plt.colorbar(img, ax=ax, fraction=0.035, pad=0.04)
    cbar.set_label("Elevation / m")

    # graticule
    draw_graticule(ax, x0, y0)

    # north pole
    ax.scatter(
        x0,
        y0,
        s=70,
        c="cyan",
        edgecolors="black",
        linewidths=0.8,
        zorder=6,
        label="North Pole"
    )

    # ground track
    track_id = re.search(r"(\d{8})", track_name).group(1)

    ax.plot(
        x_plot,
        y_plot,
        color="black",
        linewidth=1.3,
        alpha=0.95,
        zorder=7,
        label=f"S_{track_id}"
    )

    # first point of the track north of 60N
    ax.scatter(
        x[start_idx],
        y[start_idx],
        s=80,
        marker="*",
        c="red",
        edgecolors="black",
        linewidths=0.8,
        zorder=8,
        label="Track start above 60°N"
    )

    track_id = re.search(r"(\d{8})", track_name).group(1)

    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])

    ax.set_xlabel("X / m")
    ax.set_ylabel("Y / m")

    ax.set_title(
        f"SHARAD Track S_{track_id} on MOLA North Polar DEM\n"
        f"Polar Stereographic, 60°N–90°N, 0°–360°E"
    )

    ax.legend(loc="upper right")

    plt.tight_layout()

    

    if show:
        plt.show()

    return fig, ax


if __name__ == "__main__":
    main()