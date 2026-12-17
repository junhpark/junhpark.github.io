"""Vector data for the close-up (game-style) minimap: the walkable floor of the survey mesh, sliced into 1 m
   height bands so the viewer can show the level the player is on and dim the levels above and below.
   Floors are found by casting rays down through up-facing faces, up to 3 layers per cell (0.2 m grid).
   Each band -> outer/hole rings (even-odd), simplified to 0.12 m, int16 decimetres.
   -> out/localmap.json  {res, bh, bands: [[band, [ring lengths, holes negative, after their outer ring]]...], data: base64 zigzag-varint deltas of (x, -y) dm}"""
import sys, json, base64, numpy as np, open3d as o3d, cv2
sys.path.insert(0, '/home/claude/world')
RES, BH, EPS = 0.2, 1.0, 0.6          # grid (m), band height (m), simplification (px of RES)
m = o3d.io.read_triangle_mesh('world_scan_web.ply'); m.compute_triangle_normals()
V = np.asarray(m.vertices); F = np.asarray(m.triangles); FN = np.asarray(m.triangle_normals)
up = F[FN[:, 2] > 0.5]
mf = o3d.t.geometry.TriangleMesh(); mf.vertex.positions = o3d.core.Tensor(V.astype(np.float32)); mf.triangle.indices = o3d.core.Tensor(up.astype(np.int32))
sc = o3d.t.geometry.RaycastingScene(); sc.add_triangles(mf)
M = json.load(open('out/world_config.json'))['map']
x0, y1 = M['x0'], M['y1']; W = int(round((M['x1'] - x0) / RES)); H = int(round((y1 - M['y0']) / RES))
ix, iy = np.meshgrid(np.arange(W), np.arange(H)); ix = ix.ravel(); iy = iy.ravel()
X = x0 + (ix + 0.5) * RES; Y = y1 - (iy + 0.5) * RES
pts = []
start = np.full(X.size, 80.0); alive = np.arange(X.size)
for layer in range(3):
    zs = np.full(alive.size, np.nan)
    for a in range(0, alive.size, 3_000_000):
        s = alive[a:a + 3_000_000]
        r = sc.cast_rays(o3d.core.Tensor(np.c_[X[s], Y[s], start[s], np.zeros((s.size, 2)), -np.ones(s.size)].astype(np.float32)))
        t = r['t_hit'].numpy(); zs[a:a + s.size] = np.where(np.isfinite(t), start[s] - t, np.nan)
    ok = np.isfinite(zs); alive = alive[ok]; zs = zs[ok]
    pts.append(np.c_[ix[alive], iy[alive], zs]); print('layer', layer, alive.size)
    start[alive] = zs - 1.8                     # next floor must be at least 1.8 m lower
    if not alive.size: break
P = np.vstack(pts); band = np.floor(P[:, 2] / BH).astype(int)
out_b, data = [], []
for b in np.unique(band):
    q = P[band == b]; u0, v0 = int(q[:, 0].min()) - 3, int(q[:, 1].min()) - 3; u1, v1 = int(q[:, 0].max()) + 4, int(q[:, 1].max()) + 4
    mk = np.zeros((v1 - v0, u1 - u0), np.uint8); mk[q[:, 1].astype(int) - v0, q[:, 0].astype(int) - u0] = 255
    mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))       # pinholes in the scan
    mk = cv2.dilate(mk, np.ones((3, 3), np.uint8))                              # overlap the neighbouring bands (no seams)
    cs, hi = cv2.findContours(mk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    lens = []
    def ring(c, hole):
        a = cv2.approxPolyDP(c, EPS, True)[:, 0].astype(float)
        if len(a) < 3 or abs(cv2.contourArea(a.astype(np.float32))) < 2: return False
        xw = x0 + (a[:, 0] + u0 + 0.5) * RES; yw = y1 - (a[:, 1] + v0 + 0.5) * RES     # pixel -> world (x, -y) dm
        d = np.round(np.c_[xw, -yw] * 10).astype(np.int16); data.append(d.ravel()); lens.append(-len(d) if hole else len(d)); return True
    for i in range(len(cs)):                      # outer ring, then its holes (negative length)
        if hi[0][i][3] != -1 or not ring(cs[i], False): continue
        j = hi[0][i][2]
        while j != -1: ring(cs[j], True); j = hi[0][j][0]
    if lens: out_b.append([int(b), lens])
# zigzag varint of the per-ring deltas (first point of a ring is a delta from the last point of the previous one)
D = np.concatenate(data).astype(np.int64); dl = np.diff(np.r_[[0, 0], D].reshape(-1, 2), axis=0).ravel()
zz = np.where(dl >= 0, dl * 2, -dl * 2 - 1); buf = bytearray()
for v in zz.tolist():
    while v >= 128: buf.append((v & 127) | 128); v >>= 7
    buf.append(v)
json.dump(dict(res=0.1, bh=BH, bands=out_b, data=base64.b64encode(bytes(buf)).decode()), open('out/localmap.json', 'w'), separators=(',', ':'))
print('bands', len(out_b), 'rings', sum(len(l) for _, l in out_b), 'holes', sum(sum(1 for n in l if n < 0) for _, l in out_b), 'points', D.size // 2, 'json KB', round(len(open('out/localmap.json').read()) / 1024))
