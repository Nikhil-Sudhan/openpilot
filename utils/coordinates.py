import math


def haversine(lat1, lon1, lat2, lon2):
    """
    Distance in metres between two GPS points using the Haversine formula.
    """
    R = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (math.sin(dphi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def bearing_between(lat1, lon1, lat2, lon2):
    """
    Initial bearing in degrees from point 1 to point 2.
    """
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    x = math.sin(dlam) * math.cos(phi2)
    y = (math.cos(phi1) * math.sin(phi2)
         - math.sin(phi1) * math.cos(phi2) * math.cos(dlam))
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def local_to_gps(origin_lat, origin_lon, dx, dy):
    """
    Convert local NED-like offset (dx east, dy north) in metres
    to GPS coordinates.
    """
    R = 6371000.0
    new_lat = origin_lat + math.degrees(dy / R)
    new_lon = origin_lon + math.degrees(dx / (R * math.cos(math.radians(origin_lat))))
    return new_lat, new_lon


def gps_to_local(origin_lat, origin_lon, lat, lon):
    """
    Convert GPS to local offset in metres from origin.
    Returns (dx_east, dy_north).
    """
    R = 6371000.0
    dy = math.radians(lat - origin_lat) * R
    dx = math.radians(lon - origin_lon) * R * math.cos(math.radians(origin_lat))
    return dx, dy
