"""Equirectangular to perspective projection."""
import numpy as np


def zenith_view(erp, size=488, fov_deg=90):
    """Rectilinear view looking straight up, with the left/right seam running from centre to bottom."""
    H, W = erp.shape[:2]
    t = np.tan(np.radians(fov_deg) / 2)
    u, v = np.meshgrid((np.arange(size) + .5) / size * 2 - 1, (np.arange(size) + .5) / size * 2 - 1)
    x, y = u * t, v * t
    lat = np.arctan2(1, np.hypot(x, y)); lon = np.arctan2(x, y) % (2 * np.pi)
    c = lon / (2 * np.pi) * W - .5; r = (np.pi / 2 - lat) / np.pi * H - .5
    over = r < 0
    r = np.where(over, -1 - r, r); c = np.where(over, c + W / 2, c)
    r0 = np.floor(r).astype(int); c0 = np.floor(c).astype(int); fr = (r - r0)[..., None]; fc = (c - c0)[..., None]
    a = erp.astype(np.float32); c1 = (c0 + 1) % W; c0 = c0 % W; r1 = r0 + 1
    return (1 - fr) * ((1 - fc) * a[r0, c0] + fc * a[r0, c1]) + fr * ((1 - fc) * a[r1, c0] + fc * a[r1, c1])


def sample_erp(erp, lon, lat):
    """Bilinear lookup in an equirectangular image, wrapping at the seam and over the poles."""
    H, W = erp.shape[:2]
    c = (lon % (2 * np.pi)) / (2 * np.pi) * W - .5
    r = (np.pi / 2 - lat) / np.pi * H - .5
    r = np.where(r < 0, -1 - r, r); r2 = np.where(r > H - 1, 2 * H - 1 - r, r)
    c = np.where((r2 != r), c + W / 2, c); r = r2
    r0 = np.clip(np.floor(r).astype(int), 0, H - 1); r1 = np.clip(r0 + 1, 0, H - 1)
    c0 = np.floor(c).astype(int); fr = (r - r0)[..., None]; fc = (c - c0)[..., None]
    c1 = (c0 + 1) % W; c0 = c0 % W
    a = erp.astype(np.float32)
    return (1 - fr) * ((1 - fc) * a[r0, c0] + fc * a[r0, c1]) + fr * ((1 - fc) * a[r1, c0] + fc * a[r1, c1])


def to_lonlat(x, y, z):
    return np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))


def perspective(erp, size, fov_deg, yaw_deg):
    """Horizon-facing rectilinear view."""
    f = size / (2 * np.tan(np.radians(fov_deg) / 2)); yaw = np.radians(yaw_deg)
    u, v = np.meshgrid(np.arange(size) + .5 - size / 2, np.arange(size) + .5 - size / 2)
    x, y, z = u, -v, np.full_like(u, f)
    return sample_erp(erp, *to_lonlat(x * np.cos(yaw) + z * np.sin(yaw), y, -x * np.sin(yaw) + z * np.cos(yaw)))


def erp_rays(H, W):
    lon = (np.arange(W) + .5) / W * 2 * np.pi; lat = np.pi / 2 - (np.arange(H) + .5) / H * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.cos(lat) * np.sin(lon), np.sin(lat), np.cos(lat) * np.cos(lon), lat


def pitch_poles_to_equator(erp, H, W):
    """Resample so the poles sit on the equator of an H x W equirectangular image."""
    x, y, z, _ = erp_rays(H, W)
    return sample_erp(erp, *to_lonlat(x, -z, y))


def pitch_back(rotated, H, W):
    """Inverse of pitch_poles_to_equator."""
    x, y, z, _ = erp_rays(H, W)
    return sample_erp(rotated, *to_lonlat(x, z, -y))
