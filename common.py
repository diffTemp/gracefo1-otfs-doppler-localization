from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
C = 299792458.0
FC = 2e9
FS = 122880000.0
HEIGHT = 50.0
SEED = 20261118
SNR_DB = 30.0
REF_LLH = (114.0, 31.0, HEIGHT)
LON_BOUNDS = (111.0, 117.0)
LAT_BOUNDS = (28.0, 34.0)

def dump(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def point(lon, lat, height=HEIGHT):
    lon, lat = np.deg2rad(lon), np.deg2rad(lat)
    e2 = (1/298.257223563)*(2-1/298.257223563)
    n = 6378137.0/np.sqrt(1-e2*np.sin(lat)**2)
    return np.array([(n+height)*np.cos(lat)*np.cos(lon),
                     (n+height)*np.cos(lat)*np.sin(lon),
                     (n*(1-e2)+height)*np.sin(lat)])

def geometry(p, v, receiver):
    delta = p-receiver
    distance = np.linalg.norm(delta, axis=-1)
    rate = np.sum(delta*v, axis=-1)/distance
    return distance, rate
