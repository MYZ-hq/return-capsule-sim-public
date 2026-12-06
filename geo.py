# geo.py —— 地球模型與座標工具（共用，不用改）。所有角度輸入輸出都用「度」。
# 地球模型由 config.EARTH_MODEL 決定：
#   "wgs84_j2"：WGS 84 橢球，經緯高為大地座標（緯度為橢球法線與赤道面的夾角，高度沿法線量）；重力含 J2 項。
#   "sphere"  ：半徑 RE 的正球體，經緯高為地心座標；點質量重力（v3 以前的模型）。
# 大圓距離、航向、小範圍東北座標（destination、bearing、distance、local_en）在兩種模型下都以半徑 RE 的球面近似，
# 只用於數百公里內的相對距離（落點散佈、回收船航程），相對誤差在 0.5% 以內。
import math
import numpy as np
from config import RE, MU, EARTH_MODEL, WGS84_A, WGS84_F, J2_EARTH

ELLIPSOID = EARTH_MODEL == "wgs84_j2"
E2 = WGS84_F * (2 - WGS84_F)            # 第一偏心率平方
B_AX = WGS84_A * (1 - WGS84_F)          # 極半徑 [m]
EP2 = E2 / (1 - E2)                     # 第二偏心率平方
OMEGA_E = 7.2921159e-5                  # 地球自轉角速度 [rad/s]


def destination(lat, lon, bearing, dist):
    """從 (lat, lon) 沿航向 bearing 走 dist 公尺（大圓），回傳終點 (lat, lon)。可吃陣列。"""
    p1, l1, b, d = np.radians(lat), np.radians(lon), np.radians(bearing), np.asarray(dist) / RE
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(b))
    l2 = l1 + np.arctan2(np.sin(b) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), (np.degrees(l2) + 540) % 360 - 180


def bearing(lat1, lon1, lat2, lon2):
    """從點 1 出發、沿大圓前往點 2 的起始航向 [度]。"""
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    y = np.sin(dl) * np.cos(p2)
    x = np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)
    return np.degrees(np.arctan2(y, x)) % 360


def to_xyz(lat, lon, alt):
    """經緯高 → 地固直角座標 [m]：橢球模型為大地座標（WGS 84），正球體模型為地心座標。"""
    p, l, h = np.radians(lat), np.radians(lon), np.asarray(alt, float)
    if ELLIPSOID:
        N = WGS84_A / np.sqrt(1 - E2 * np.sin(p)**2)
        return np.stack([(N + h) * np.cos(p) * np.cos(l), (N + h) * np.cos(p) * np.sin(l), (N * (1 - E2) + h) * np.sin(p)], axis=-1)
    r = RE + h
    return np.stack([r * np.cos(p) * np.cos(l), r * np.cos(p) * np.sin(l), r * np.sin(p)], axis=-1)


def ecef_to_llh(r):
    """地固直角座標 [m]（可為 n×3）→ (緯度, 經度 [度], 高度 [m])。橢球模型：Bowring 初值再迭代兩次（誤差遠小於 1 mm）。"""
    r = np.asarray(r, float)
    x, y, z = r[..., 0], r[..., 1], r[..., 2]
    lon = np.degrees(np.arctan2(y, x))
    if ELLIPSOID:
        p = np.hypot(x, y)
        th = np.arctan2(z * WGS84_A, p * B_AX)
        lat = np.arctan2(z + EP2 * B_AX * np.sin(th)**3, p - E2 * WGS84_A * np.cos(th)**3)
        for _ in range(2):
            N = WGS84_A / np.sqrt(1 - E2 * np.sin(lat)**2)
            h = p * np.cos(lat) + z * np.sin(lat) - WGS84_A * np.sqrt(1 - E2 * np.sin(lat)**2)
            lat = np.arctan2(z, p * (1 - E2 * N / (N + h)))
        h = p * np.cos(lat) + z * np.sin(lat) - WGS84_A * np.sqrt(1 - E2 * np.sin(lat)**2)
        return np.degrees(lat), lon, h
    rn = np.linalg.norm(r, axis=-1)
    return np.degrees(np.arcsin(z / rn)), lon, rn - RE


def geod_scalar(x, y, z):
    """地固直角座標（純量，供積分器右端函數）→ (高度 [m], sinφ, cosφ, sinλ, cosλ)。橢球為 Bowring 公式（LEO 高度內誤差在公分以下）。"""
    p = math.hypot(x, y)
    if ELLIPSOID:
        th = math.atan2(z * WGS84_A, p * B_AX)
        st, ct = math.sin(th), math.cos(th)
        lat = math.atan2(z + EP2 * B_AX * st * st * st, p - E2 * WGS84_A * ct * ct * ct)
        sl, cl = math.sin(lat), math.cos(lat)
        h = p * cl + z * sl - WGS84_A * math.sqrt(1 - E2 * sl * sl)
    else:
        r = math.sqrt(p * p + z * z)
        sl, cl, h = z / r, p / r, r - RE
    so, co = (y / p, x / p) if p > 0 else (0.0, 1.0)
    return h, sl, cl, so, co


def gravity_scalar(x, y, z):
    """重力加速度 [m/s²]（純量，慣性加速度，不含地球自轉的視加速度）：點質量；橢球模型另加 J2 項。"""
    r2 = x * x + y * y + z * z
    r = math.sqrt(r2)
    k = -MU / (r2 * r)
    if not ELLIPSOID:
        return k * x, k * y, k * z
    c = 1.5 * J2_EARTH * WGS84_A * WGS84_A / r2
    zz = 5.0 * z * z / r2
    return k * x * (1 + c * (1 - zz)), k * y * (1 + c * (1 - zz)), k * z * (1 + c * (3 - zz))


def unit_vec(lat, lon):
    """緯經度 [度] 的球面單位向量（大圓距離計算用，與地球模型無關）。"""
    p, l = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)], axis=-1)


def local_en(lat0, lon0, lat, lon):
    """把經緯度換成以 (lat0, lon0) 為原點的東、北方向距離 [km]（小範圍近似）。"""
    e = np.radians(lon - lon0) * RE * np.cos(np.radians(lat0)) / 1e3
    n = np.radians(lat - lat0) * RE / 1e3
    return e, n


def distance(lat1, lon1, lat2, lon2):
    """兩點間的大圓距離 [m]（半徑 RE 的球面）。可吃陣列。"""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2)**2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2)**2
    return 2 * RE * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def enu_basis(lat, lon):
    """緯經度 [度] 處的東、北、天頂單位向量（地固座標）。橢球模型下緯度為大地緯度，天頂即橢球法線。"""
    p, l = np.radians(lat), np.radians(lon)
    e = np.stack([-np.sin(l), np.cos(l), 0.0 * l], axis=-1)
    n = np.stack([-np.sin(p) * np.cos(l), -np.sin(p) * np.sin(l), np.cos(p)], axis=-1)
    u = np.stack([np.cos(p) * np.cos(l), np.cos(p) * np.sin(l), np.sin(p)], axis=-1)
    return e, n, u


def rot_z(theta):
    """繞 z 軸旋轉 theta [rad] 的矩陣（座標系轉換用）。"""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
