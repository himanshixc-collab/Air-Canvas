"""Recognises a 2D drawing and renders its 3D version."""
import cv2
import numpy as np

# which 3D choices are offered for each recognised 2D outline
CHOICES = {
    "round": ["sphere", "dome", "cutaway"],
    "triangle": ["pyramid", "cone"],
    "box": ["cube", "cylinder"],
}


def recognise(strokes):
    """Return 'round', 'triangle', 'box' or None (stays 2D)."""
    pts = np.array([p for s in strokes for p in s], dtype=np.float32)
    if len(pts) < 8:
        return None
    hull = cv2.convexHull(pts)
    area = cv2.contourArea(hull)
    _, (w, h), _ = cv2.minAreaRect(hull)
    if area < 900 or min(w, h) < 0.25 * max(w, h):
        return None  # a line or a tiny scribble
    # a single stroke must roughly close on itself
    if len(strokes) == 1:
        gap = np.linalg.norm(np.subtract(strokes[0][0], strokes[0][-1]))
        if gap > 0.35 * max(w, h):
            return None
    tri_area, _ = cv2.minEnclosingTriangle(hull)
    if area / max(tri_area, 1) > 0.74:
        return "triangle"
    if area / (w * h) > 0.86:
        return "box"
    m = cv2.moments(hull)
    centre = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    outline = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
    radii = []
    for s in strokes:
        radii += [np.linalg.norm(np.subtract(p, centre)) for p in s]
    radii = np.array(radii)
    if len(strokes) <= 2 and radii.std() / radii.mean() < 0.13 and len(outline) >= 7:
        return "round"
    return "box"  # e.g. a cube sketched with inner lines


def _ring(radius, y, n=20):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(radius * np.cos(t), y, radius * np.sin(t)) for t in a]


def _sphere_point(lat, lon, r=1.0):
    return (r * np.cos(lat) * np.cos(lon), -r * np.sin(lat), r * np.cos(lat) * np.sin(lon))


def _sphere(lat_from, lon_from, lon_to, colour):
    lats = np.linspace(lat_from, np.pi / 2, 9 if lat_from == 0 else 15)
    lons = np.linspace(lon_from, lon_to, 25)
    return [([_sphere_point(a, c), _sphere_point(a, d), _sphere_point(b, d), _sphere_point(b, c)], colour)
            for a, b in zip(lats, lats[1:]) for c, d in zip(lons, lons[1:])]


# earth layers, from inside to outside: (outer radius, BGR colour)
LAYERS = [(0.25, (150, 240, 255)), (0.55, (0, 190, 255)),
          (0.92, (0, 100, 230)), (1.0, (40, 70, 110))]


def _layers(point, a_from, a_to, steps):
    """Coloured rings on a flat cut face. point(r, angle) gives a 3D point."""
    faces, inner = [], 0.0
    angles = np.linspace(a_from, a_to, steps)
    for outer, colour in LAYERS:
        for a, b in zip(angles, angles[1:]):
            faces.append(([point(inner, a), point(outer, a), point(outer, b), point(inner, b)], colour))
        inner = outer
    return faces


def build(kind, colour):
    """List of (corner points, colour) for a shape of radius 1."""
    if kind == "cube":
        c = 0.75
        v = [(x, y, z) for x in (-c, c) for y in (-c, c) for z in (-c, c)]
        quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
        return [([v[i] for i in q], colour) for q in quads]
    if kind == "pyramid":
        base = [(-0.8, 0.7, -0.8), (0.8, 0.7, -0.8), (0.8, 0.7, 0.8), (-0.8, 0.7, 0.8)]
        apex = (0, -1, 0)
        return [(base, colour)] + [([base[i], base[(i + 1) % 4], apex], colour) for i in range(4)]
    if kind in ("cone", "cylinder"):
        bottom = _ring(0.8, 0.8)
        top = _ring(0.8 if kind == "cylinder" else 0.0, -0.9)
        n = len(bottom)
        faces = [([bottom[i], bottom[(i + 1) % n], top[(i + 1) % n], top[i]], colour) for i in range(n)]
        faces.append((bottom, colour))
        if kind == "cylinder":
            faces.append((top, colour))
        return faces
    if kind == "sphere":
        return _sphere(-np.pi / 2, 0, 2 * np.pi, colour)
    if kind == "dome":
        base = _layers(lambda r, a: (r * np.cos(a), 0.0, r * np.sin(a)), 0, 2 * np.pi, 25)
        return _sphere(0, 0, 2 * np.pi, colour) + base
    if kind == "cutaway":  # a sphere with one quarter removed
        shell = _sphere(-np.pi / 2, np.pi, 5 * np.pi / 2, colour)
        for lon in (np.pi / 2, np.pi):
            shell += _layers(lambda r, a, lon=lon: _sphere_point(a, lon, r), -np.pi / 2, np.pi / 2, 15)
        return shell
    raise ValueError(kind)


def rotation(rx, ry):
    cx, sx, cy, sy = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry)
    return np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])


def extent(kind, rx, ry, dims):
    """Lowest and highest screen offsets (for radius 1)."""
    v = np.array([p for corners, _ in build(kind, (0, 0, 0)) for p in corners]) * dims
    v = (v @ rotation(rx, ry).T)[:, :2]
    return v.min(0), v.max(0)


def render(img, kind, centre, radius, rx, ry, colour, dims=(1, 1, 1)):
    rot = rotation(rx, ry)
    light = np.array([-0.4, -0.5, -0.75])
    light /= np.linalg.norm(light)
    drawn = []
    for corners, col in build(kind, colour):
        v = (np.array(corners) * dims) @ rot.T
        # pick the largest cross product so pointed faces still shade correctly
        normals = [np.cross(v[i] - v[0], v[i + 1] - v[0]) for i in range(1, len(v) - 1)]
        n = max(normals, key=np.linalg.norm)
        length = np.linalg.norm(n)
        shade = 0.45 + 0.55 * abs(float(n @ light) / length) if length > 1e-9 else 0.7
        screen = (v[:, :2] * radius + centre).astype(np.int32)
        drawn.append((v[:, 2].mean(), screen, tuple(int(k * shade) for k in col)))
    for _, screen, col in sorted(drawn, key=lambda f: -f[0]):  # far faces first
        cv2.fillConvexPoly(img, screen, col, cv2.LINE_AA)
        if kind in ("cube", "pyramid"):
            cv2.polylines(img, [screen], True, (255, 255, 255), 1, cv2.LINE_AA)


# ===================== ORIGINAL + CURVE (added later) =====================
CURVABLE = ("original", "cube", "cylinder", "pyramid", "cone")
_mesh_cache = {}


def is_loft(kind, curve):
    return kind == "original" or (curve > 0.02 and kind in CURVABLE)


def outline(strokes):
    """The closed outline (N x 2 points) of what was drawn, or None."""
    pts = np.array([p for s in strokes for p in s], dtype=np.float32)
    if len(pts) < 8:
        return None
    lo, hi = pts.min(0) - 25, pts.max(0) + 25
    size = hi - lo
    mask = np.zeros((int(size[1]) + 1, int(size[0]) + 1), np.uint8)
    for s in strokes:
        cv2.polylines(mask, [(np.array(s) - lo).astype(np.int32)], False, 255, 9)
    if len(strokes) == 1:
        s = strokes[0]
        if np.linalg.norm(np.subtract(s[0], s[-1])) > 0.5 * max(size - 50):
            return None
        cv2.line(mask, tuple(int(v) for v in np.array(s[0]) - lo),
                 tuple(int(v) for v in np.array(s[-1]) - lo), 255, 9)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not found:
        return None
    big = max(found, key=cv2.contourArea)
    if cv2.contourArea(big) < 900:
        return None
    eps = 0.012
    while True:
        poly = cv2.approxPolyDP(big, eps * cv2.arcLength(big, True), True)[:, 0, :]
        if len(poly) <= 48 or eps > 0.1:
            break
        eps += 0.006
    return poly.astype(np.float32) + lo if len(poly) >= 3 else None


def _profile(kind, pts):
    if kind == "original":
        return np.asarray(pts, float)
    if kind in ("cube", "pyramid"):
        c = 0.75 if kind == "cube" else 0.8
        return np.array([(-c, -c), (c, -c), (c, c), (-c, c)], float)
    a = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    return 0.8 * np.c_[np.cos(a), np.sin(a)]


def _loft_layers(kind, curve):
    """(depth, scale) pairs from the front layer to the back layer."""
    if kind in ("pyramid", "cone"):  # base first, tip last
        q = 1 + 1.5 * curve
        return [(0.7 - 1.7 * t, (1 - t ** q) ** (1 / q))
                for t in np.sin(np.linspace(0, np.pi / 2, 14))]
    depth = {"original": 0.45, "cube": 0.75}.get(kind, 0.85)
    b = float(np.clip(curve, 0, 1))
    if b < 0.02:
        return [(-depth, 1.0), (depth, 1.0)]
    angles = np.linspace(0, np.pi / 2, 9)
    front = [(-depth + depth * b * (1 - np.cos(a)), 1 - 0.5 * b * (1 - np.sin(a))) for a in angles]
    back = [(-z, s) for z, s in reversed(front)]
    return front + back if b < 0.999 else front + back[1:]


def loft_mesh(kind, curve, pts):
    key = (kind, round(float(curve), 3), id(pts))
    if key in _mesh_cache:
        return _mesh_cache[key]
    if len(_mesh_cache) > 60:
        _mesh_cache.clear()
    profile = _profile(kind, pts)
    mid = profile.mean(0)
    layers = _loft_layers(kind, curve)
    up = kind in ("cylinder", "pyramid", "cone")  # these stand along the y axis
    V = np.zeros((len(layers), len(profile), 3))
    for i, (w, s) in enumerate(layers):
        q = mid + (profile - mid) * s
        depth = np.full(len(q), w)
        V[i] = np.c_[q[:, 0], depth, q[:, 1]] if up else np.c_[q[:, 0], q[:, 1], depth]
    a, b = V[:-1], V[1:]
    a2, b2 = np.roll(a, -1, 1), np.roll(b, -1, 1)
    n = np.cross(a2 - a, b - a)
    ref = V.mean(1)
    outward = ((n * ((a + a2 + b + b2) / 4 - (ref[:-1] + ref[1:])[:, None, :] / 2)).sum(-1)).sum()
    n = n * (1 if outward >= 0 else -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    axis = np.array([0.0, 1.0, 0.0]) if up else np.array([0.0, 0.0, 1.0])
    direction = np.sign(layers[0][0] - layers[-1][0]) * axis
    mesh = dict(V=V, N=n, caps=((direction, layers[0][1] > 1e-3), (-direction, layers[-1][1] > 1e-3)))
    _mesh_cache[key] = mesh
    return mesh


def _render_loft(img, kind, centre, radius, rx, ry, colour, dims, curve, pts):
    mesh = loft_mesh(kind, curve, pts)
    V, N = mesh["V"], mesh["N"]
    dims = np.asarray(dims, float)
    rot = rotation(rx, ry)
    R = (V * dims) @ rot.T
    Rn = (N / dims) @ rot.T
    Rn /= np.linalg.norm(Rn, axis=-1, keepdims=True) + 1e-9
    S = (R[..., :2] * radius + centre).astype(np.int32)
    light = np.array([-0.4, -0.5, -0.75])
    light /= np.linalg.norm(light)

    def paint(shade):
        return tuple(int(k * shade) for k in colour)

    depth = (R[:-1] + np.roll(R[:-1], -1, 1) + R[1:] + np.roll(R[1:], -1, 1))[..., 2]
    front = Rn[..., 2] < 0
    faces = np.argwhere(front)
    for i, j in faces[np.argsort(-depth[front])]:  # far faces first
        k = (j + 1) % V.shape[1]
        quad = np.array([S[i, j], S[i, k], S[i + 1, k], S[i + 1, j]])
        col = paint(0.4 + 0.6 * max(0.0, float(Rn[i, j] @ light)))
        cv2.fillConvexPoly(img, quad, col, cv2.LINE_AA)
        cv2.polylines(img, [quad], True, col, 1, cv2.LINE_AA)  # hides seams
    for end, (direction, exists) in zip((0, -1), mesh["caps"]):
        n = (direction / dims) @ rot.T
        n /= np.linalg.norm(n)
        if exists and n[2] < 0:  # the cap facing us goes on top
            col = paint(0.4 + 0.6 * max(0.0, float(n @ light)))
            cv2.fillPoly(img, [S[end]], col, cv2.LINE_AA)
            if curve < 0.05:  # sharp edges stay visible
                cv2.polylines(img, [S[end]], True, (255, 255, 255), 1, cv2.LINE_AA)


_old_render = render
_old_extent = extent


def render(img, kind, centre, radius, rx, ry, colour, dims=(1, 1, 1), curve=0.0, outline_pts=None):
    if is_loft(kind, curve):
        _render_loft(img, kind, centre, radius, rx, ry, colour, dims, curve, outline_pts)
    else:
        _old_render(img, kind, centre, radius, rx, ry, colour, dims)


def extent(kind, rx, ry, dims, curve=0.0, outline_pts=None):
    if not is_loft(kind, curve):
        return _old_extent(kind, rx, ry, dims)
    v = loft_mesh(kind, curve, outline_pts)["V"].reshape(-1, 3) * np.asarray(dims, float)
    v = (v @ rotation(rx, ry).T)[:, :2]
    return v.min(0), v.max(0)
