# Independent reference: horizontal illuminance of the natural night sky (Milky Way map + airglow) at the
# ground, from the map file itself (format v2, value scale from the header) and a standard V-band extinction.
import struct, math, sys
path = sys.argv[1]; lst_h = float(sys.argv[2]); lat = math.radians(float(sys.argv[3])); k = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25
f = open(path, 'rb'); hdr = f.read(28)
magic, ver, w, h, mips, fmt = struct.unpack('<6I', hdr[:24]); scale = struct.unpack('<f', hdr[24:28])[0]
assert ver == 2, ver
off = 28; ww, hh = w, h
for m in range(2): off += ww * hh * 8; ww //= 2; hh //= 2
f.seek(off); data = f.read(ww * hh * 8); vals = struct.unpack(f'<{ww*hh*4}e', data)
LUX = 128000.0 / 24.0
lst = math.radians(lst_h * 15.0)
def airmass(alt):  # Kasten & Young 1989
    z = 90.0 - math.degrees(alt)
    return 1.0 / (math.cos(math.radians(z)) + 0.50572 * (96.07995 - z) ** -1.6364)
E_mw = 0.0; E_mw_noext = 0.0
for y in range(hh):
    dec = math.pi * (0.5 - (y + 0.5) / hh)
    dOm = (2 * math.pi / ww) * (math.pi / hh) * math.cos(dec)
    for x in range(ww):
        ra = (x + 0.5) / ww * 2 * math.pi
        H = lst - ra
        s = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(H)
        if s <= 0: continue
        i = (y * ww + x) * 4
        L = (0.2126 * vals[i] + 0.7152 * vals[i + 1] + 0.0722 * vals[i + 2]) * scale  # renderer units
        T = 10 ** (-0.4 * k * airmass(math.asin(s)))
        E_mw += L * T * s * dOm; E_mw_noext += L * s * dOm
# airglow: 22.4 mag/arcsec^2 at the zenith, van Rhijn factor (layer at 90 km), colour (0.85,1,0.8)
L0 = 10.8e4 * 10 ** (-0.4 * 22.4) / LUX * (0.2126 * 0.85 + 0.7152 + 0.0722 * 0.8)
R = 6360e3; sr = R / (R + 90e3); E_ag = 0.0; n = 2000
for j in range(n):
    mu = (j + 0.5) / n; alt = math.asin(mu)
    vr = 1.0 / math.sqrt(max(1 - sr * sr * (1 - mu * mu), 0.02))
    E_ag += L0 * vr * 10 ** (-0.4 * k * airmass(alt)) * mu * (2 * math.pi / n)
print(f"map v{ver} {w}x{h} scale {scale:g} (integrated at {ww}x{hh})")
print(f"Milky Way: {E_mw*LUX:.4g} lux at the ground ({E_mw_noext*LUX:.4g} lux outside the air)")
print(f"airglow:   {E_ag*LUX:.4g} lux")
print(f"total:     {(E_mw+E_ag)*LUX:.4g} lux  = {(E_mw+E_ag):.4g} units")
