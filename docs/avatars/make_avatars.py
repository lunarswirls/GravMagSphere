"""Three project avatars for GravMagSphere (1024x1024 PNG)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.special import sph_harm_y

N = 1024
BG = "#0e1a2b"
R = 0.62           # sphere radius in axis units (axes span -1..1)
LIGHT = np.array([-0.55, 0.6, 0.58]); LIGHT /= np.linalg.norm(LIGHT)
FIELD = LinearSegmentedColormap.from_list(
    "field", ["#1f4e9c", "#5f8fd0", "#e8e4dc", "#e07b5a", "#b3262d"])
GOLD = "#f2c14e"
NO_BG = False      # render with a transparent background (for compositing)


def canvas():
    fig = plt.figure(figsize=(N / 200, N / 200), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_aspect("equal"); ax.axis("off")
    fig.patch.set_facecolor(BG)
    if NO_BG:
        fig.patch.set_alpha(0)
        return fig, ax
    # soft vignette glow behind the sphere
    g = np.linspace(-1, 1, 400); X, Y = np.meshgrid(g, g)
    glow = np.exp(-((X**2 + Y**2) / 0.55))
    ax.imshow(glow, extent=(-1, 1, -1, 1), origin="lower", cmap=LinearSegmentedColormap.from_list(
        "g", [BG, "#1c3354"]), zorder=0, interpolation="bicubic")
    return fig, ax


def sphere_grid(tilt_deg=20.0, rot_deg=0.0, n=900):
    """Orthographic sphere: returns mask, lat, lon (rad), shading."""
    g = np.linspace(-R, R, n); x, y = np.meshgrid(g, g)
    rr = (x**2 + y**2) / R**2
    mask = rr <= 1.0
    z = np.sqrt(np.clip(1 - rr, 0, None))
    xs, ys, zs = x / R, y / R, z
    t = np.radians(tilt_deg)                      # tilt north pole toward viewer
    y2 = ys * np.cos(t) + zs * np.sin(t)
    z2 = -ys * np.sin(t) + zs * np.cos(t)
    lat = np.arcsin(np.clip(y2, -1, 1))
    lon = np.arctan2(xs, z2) + np.radians(rot_deg)
    shade = np.clip(xs * LIGHT[0] + ys * LIGHT[1] + zs * LIGHT[2], 0, 1)
    shade = 0.28 + 0.72 * shade**0.8
    limb = 1 - 0.35 * rr**3                       # darken toward the limb
    return mask, lat, lon, shade * limb


def draw_sphere(ax, rgb, mask, zorder=2):
    rgba = np.zeros(rgb.shape[:2] + (4,)); rgba[..., :3] = rgb; rgba[..., 3] = mask
    ax.imshow(rgba, extent=(-R, R, -R, R), origin="lower", zorder=zorder, interpolation="bilinear")
    ax.add_patch(plt.Circle((0, 0), R, fill=False, ec="#9fb6d6", lw=1.2, alpha=0.5, zorder=zorder + 0.1))


def graticule(ax, tilt_deg=20.0, rot_deg=0.0, zorder=3, alpha=0.18, cut=None):
    t = np.radians(tilt_deg)
    def proj(lat, lon):
        lon = lon - np.radians(rot_deg)
        X = np.cos(lat) * np.sin(lon); Y = np.sin(lat); Z = np.cos(lat) * np.cos(lon)
        ys = Y * np.cos(t) - Z * np.sin(t); zs = Y * np.sin(t) + Z * np.cos(t)
        if cut is not None:
            inside = np.ones_like(X, bool)
            for e in cut:
                inside &= (X * e[0] + ys * e[1] + zs * e[2]) > 0
            zs = np.where(inside, -1.0, zs)
        return R * X, R * ys, zs
    s = np.linspace(-np.pi, np.pi, 400)
    for la in np.radians([-60, -30, 0, 30, 60]):
        x, y, z = proj(np.full_like(s, la), s); x[z < 0] = np.nan
        ax.plot(x, y, color="white", lw=0.8, alpha=alpha, zorder=zorder)
    s = np.linspace(-np.pi / 2, np.pi / 2, 300)
    for lo in np.radians(np.arange(0, 360, 30)):
        x, y, z = proj(s, np.full_like(s, lo)); x[z < 0] = np.nan
        ax.plot(x, y, color="white", lw=0.8, alpha=alpha, zorder=zorder)


def lunar_albedo(lat, lon, seed=3):
    rng = np.random.default_rng(seed)
    a = np.zeros_like(lat)
    for _ in range(14):                       # broad maria-like patches
        la0, lo0 = rng.uniform(-1.1, 1.1), rng.uniform(-np.pi, np.pi)
        d = np.arccos(np.clip(np.sin(lat) * np.sin(la0) + np.cos(lat) * np.cos(la0) * np.cos(lon - lo0), -1, 1))
        a -= rng.uniform(0.04, 0.10) * np.exp(-(d / rng.uniform(0.15, 0.4))**2)
    return a


# ---------------------------------------------------------------- 1. forward model
def _octant_frame(corner, twist_deg=0.0):
    """Orthonormal e1,e2,e3 with the octant diagonal along `corner`, spread so all face the viewer."""
    c = np.asarray(corner, float); c /= np.linalg.norm(c)
    w = np.array([0, 0, 1.0]) - c[2] * c; w /= np.linalg.norm(w)
    v = np.cross(c, w)
    out = []
    for k in range(3):
        th = np.radians(twist_deg + 120 * k)
        out.append(c / np.sqrt(3) + np.sqrt(2 / 3) * (np.cos(th) * w + np.sin(th) * v))
    return out


LAYERS = [  # (outer radius / R, inner colour, outer colour)
    (1.00, "#a8a297", "#c9c3b8"),   # crust
    (0.89, "#4f443c", "#6f6157"),   # mantle
    (0.42, "#c06a32", "#e8a65a"),   # core
]
CRUST_BASE = LAYERS[1][0]


def _layer_rgb(rn):
    from matplotlib.colors import to_rgb
    out = np.zeros(rn.shape + (3,))
    for j, (ro, ci, co) in enumerate(LAYERS):
        ri = LAYERS[j + 1][0] if j + 1 < len(LAYERS) else 0.0
        sel = (rn <= ro) & (rn > ri)
        f = ((rn - ri) / (ro - ri))[sel][:, None]
        out[sel] = np.array(to_rgb(ci)) * (1 - f) + np.array(to_rgb(co)) * f
        edge = sel & (np.abs(rn - ro) < 0.007) & (ro < 1)
        out[edge] *= 0.35
    return out


def avatar_forward(path):
    global R
    R_saved, R = R, 0.71                                    # larger sphere for this avatar
    try:
        _avatar_forward(path)
    finally:
        R = R_saved


def _avatar_forward(path):
    fig, ax = canvas()
    n = 900
    TILT = -12
    mask, lat, lon, sh = sphere_grid(tilt_deg=TILT, n=n)
    sh = np.ones_like(sh)                                   # flat, unlit surface
    base = 0.62 + lunar_albedo(lat, lon)
    g = np.linspace(-R, R, n); x, y = np.meshgrid(g, g)
    rr = np.hypot(x, y); ang = np.arctan2(y, x)
    zf = np.sqrt(np.clip(R**2 - rr**2, 0, None))

    # magnetized body at the limb: + and - poles either side of position angle pa
    pa, d0 = np.radians(40), 0.23
    def lobe(phi):
        dphi = np.angle(np.exp(1j * (ang - phi)))
        return np.exp(-(dphi / 0.15)**2 - ((rr - 0.95 * R) / (0.18 * R))**2)
    anom = 1.2 * lobe(pa + d0) - 1.2 * lobe(pa - d0)
    col = FIELD(np.clip(0.5 + 0.5 * anom, 0, 1))[..., :3]
    w = np.clip(np.abs(anom), 0, 1)[..., None] * 0.95
    rgb = base[..., None] * (1 - w) + col * w

    # cutaway bounded by grid lines: equator and two meridians (southern octant, lon1..lon2)
    tilt = np.radians(TILT)
    pole = np.array([0, np.cos(tilt), np.sin(tilt)])
    zax = np.array([0, -np.sin(tilt), np.cos(tilt)])
    xax = np.array([1.0, 0, 0])
    lon1, lon2 = np.radians(-60), np.radians(30)
    east = lambda L: np.cos(L) * xax - np.sin(L) * zax          # d/dlon direction
    E = [-pole, east(lon1), -east(lon2)]                         # p.e > 0 inside removed region
    inO = mask.copy()
    for e in E:
        inO &= (x * e[0] + y * e[1] + zf * e[2]) > 0
    s_exit = np.full(x.shape, -np.inf); face = np.full(x.shape, -1)
    for i, e in enumerate(E):
        if e[2] <= 0:
            continue
        si = -(x * e[0] + y * e[1]) / e[2]
        better = (si < zf) & (si > s_exit)
        s_exit = np.where(better, si, s_exit); face = np.where(better, i, face)
    hit = inO & (s_exit > -zf)
    rn = np.sqrt(rr**2 + np.where(hit, s_exit, 0)**2) / R
    # three mantle intrusions rising into the crust, under where the gravity arrows land
    from scipy.ndimage import binary_dilation
    from matplotlib.colors import to_rgb
    def surf1(lat, lon):
        return (np.cos(lat) * (np.sin(lon) * xax + np.cos(lon) * zax) + np.sin(lat) * pole)
    P3 = np.stack([x, y, np.where(hit, s_exit, 0)], -1)
    nP = np.maximum(np.linalg.norm(P3, axis=-1), 1e-9)
    intr = np.zeros(x.shape, bool)
    arrow_angles = []
    for lat_k in np.radians([-28, -50, -72]):               # along the lon1 cut face
        d = surf1(lat_k, lon1)
        alpha = np.arccos(np.clip((P3 @ d) / nP, -1, 1))
        height = (rn - CRUST_BASE) / (1 - CRUST_BASE)       # 0 at crust base, 1 at surface
        intr |= hit & (face == 1) & (rn > CRUST_BASE - 0.01) & (height < 0.72 * (1 - (alpha / 0.08)**2))
        arrow_angles.append(np.arctan2(d[1], d[0]))
    cut_rgb = _layer_rgb(np.where(hit, rn, 0))
    cut_rgb[intr] = to_rgb(LAYERS[1][2])
    rim = binary_dilation(intr, iterations=2) & ~intr & hit & (rn > CRUST_BASE)
    cut_rgb[rim] *= 0.4
    lit = [e @ LIGHT for e in E]
    dark = int(np.argmin(lit))                              # the face turned away from the light
    fshade = np.where(face == dark, 0.62 - 0.47 * np.clip(1 - rn, 0, 1)**0.7, 1.0)   # roof darkens toward the core
    rgb = np.where(hit[..., None], cut_rgb * np.clip(fshade, 0, 1.15)[..., None], rgb)
    visible = mask & (~inO | hit)
    draw_sphere(ax, np.clip(rgb, 0, 1), visible)
    graticule(ax, tilt_deg=TILT, alpha=0.12, cut=E)

    # cut edges: along the equator and the two meridians on the surface, plus the inner creases
    def surf(lat, lon):
        return R * (np.cos(lat)[:, None] * (np.sin(lon)[:, None] * xax + np.cos(lon)[:, None] * zax)
                    + np.sin(lat)[:, None] * pole)
    L = np.linspace(lon1, lon2, 200)
    arcs = [surf(np.zeros_like(L), L)]
    la = np.linspace(-np.pi / 2, 0, 200)
    arcs += [surf(la, np.full_like(la, lon1)), surf(la, np.full_like(la, lon2))]
    for P in arcs:
        P = P.copy(); P[P[:, 2] < 0] = np.nan
        ax.plot(P[:, 0], P[:, 1], color="#e6dccd", lw=1.4, alpha=0.9, zorder=3.75)
    for end in (surf(np.array([0.0]), np.array([lon1]))[0], surf(np.array([0.0]), np.array([lon2]))[0], -R * pole):
        ax.plot([0, end[0]], [0, end[1]], color="#1b1410", lw=1.3, alpha=0.7, zorder=3.75)

    # field lines: arcs in polar coords, footpoints on the surface, rising with the curvature
    t = np.linspace(0, np.pi, 500)
    for dlt, h in [(0.15, 0.055), (0.2, 0.11), (0.25, 0.165), (0.3, 0.225)]:
        phi = pa + dlt * np.cos(t)
        r = R + h * np.sin(t)**0.9
        X, Y = r * np.cos(phi), r * np.sin(phi)
        ax.plot(X, Y, color=GOLD, lw=3.0, zorder=5, solid_capstyle="round")
        k = len(t) // 2
        ax.annotate("", xy=(X[k + 6], Y[k + 6]), xytext=(X[k - 6], Y[k - 6]),
                    arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.0, mutation_scale=18), zorder=6)

    # gravity: radial arrows pointing into the cut
    for a in arrow_angles:
        u = np.array([np.cos(a), np.sin(a)])
        ax.annotate("", xy=u * (R + 0.025), xytext=u * (R + 0.2),
                    arrowprops=dict(arrowstyle="-|>", color="#8fd3c7", lw=3.2, mutation_scale=30), zorder=6)
    fig.savefig(path, dpi=200, facecolor="none" if NO_BG else BG, transparent=NO_BG); plt.close(fig)


# ---------------------------------------------------------------- 2. spherical harmonics
def avatar_spectral(path):
    fig, ax = canvas()
    mask, lat, lon, sh = sphere_grid(tilt_deg=25, rot_deg=20)
    colat = np.pi / 2 - lat
    f = (np.real(sph_harm_y(6, 3, colat, lon)) + 0.55 * np.real(sph_harm_y(4, 2, colat, lon)))
    f = f / np.nanmax(np.abs(f[mask]))
    rgb = FIELD(0.5 + 0.5 * f)[..., :3] * sh[..., None]
    draw_sphere(ax, np.clip(rgb, 0, 1), mask)
    graticule(ax, tilt_deg=25, rot_deg=20, alpha=0.22)
    # degree-spectrum bars along the bottom: "l" spectrum of the field
    ls = np.arange(1, 13); p = np.exp(-0.18 * ls) * (1 + 0.25 * np.sin(ls))
    p = p / p.max() * 0.16
    x0, w = -0.4, 0.8 / len(ls)
    for i, (l, h) in enumerate(zip(ls, p)):
        ax.add_patch(plt.Rectangle((x0 + i * w + w * 0.15, -0.86), w * 0.7, h,
                     color=GOLD if l in (4, 6) else "#6d8fbf", alpha=0.95, zorder=5, lw=0))
    ax.plot([x0, x0 + 0.8], [-0.865, -0.865], color="#9fb6d6", lw=1.2, alpha=0.6, zorder=5)
    fig.savefig(path, dpi=200, facecolor=BG); plt.close(fig)


# ---------------------------------------------------------------- 3. orbital fit / inversion
def avatar_orbit(path):
    fig, ax = canvas()
    mask, lat, lon, sh = sphere_grid(tilt_deg=10, rot_deg=-10)
    base = 0.6 + lunar_albedo(lat, lon, seed=7)
    rng = np.random.default_rng(11)
    anom = np.zeros_like(lat)
    for _ in range(7):                                    # equivalent-source blobs
        la0, lo0 = rng.uniform(-0.7, 0.8), rng.uniform(-1.0, 1.0)
        d = np.arccos(np.clip(np.sin(lat) * np.sin(la0) + np.cos(lat) * np.cos(la0) * np.cos(lon - lo0), -1, 1))
        anom += rng.choice([-1, 1]) * rng.uniform(0.6, 1.0) * np.exp(-(d / rng.uniform(0.1, 0.2))**2)
    col = FIELD(np.clip(0.5 + 0.5 * anom, 0, 1))[..., :3]
    w = np.clip(np.abs(anom), 0, 1)[..., None] * 0.8
    rgb = (base[..., None] * (1 - w) + col * w) * sh[..., None]
    draw_sphere(ax, np.clip(rgb, 0, 1), mask)
    graticule(ax, tilt_deg=10, rot_deg=-10, alpha=0.12)
    # tilted orbit ellipse; back half under the sphere, front half over it
    s = np.linspace(0, 2 * np.pi, 800)
    a, b, rot = R * 1.32, R * 0.42, np.radians(-22)
    ex, ey = a * np.cos(s), b * np.sin(s)
    X = ex * np.cos(rot) - ey * np.sin(rot); Y = ex * np.sin(rot) + ey * np.cos(rot)
    front = np.sin(s) < 0
    Xb = np.where(~front, X, np.nan); Yb = np.where(~front, Y, np.nan)
    Xf = np.where(front, X, np.nan); Yf = np.where(front, Y, np.nan)
    ax.plot(Xb, Yb, color="#9fb6d6", lw=2, alpha=0.45, zorder=1.5, ls=(0, (4, 3)))
    ax.plot(Xf, Yf, color="#cfe0f5", lw=2.6, alpha=0.9, zorder=5)
    # measured field vectors along the front track
    idx = np.where(front)[0][::38][1:-1]
    for k in idx:
        p = np.array([X[k], Y[k]]); n = p / np.linalg.norm(p)
        t = np.array([-n[1], n[0]])
        amp = 0.09 * np.sin(3 * s[k]) + 0.03
        v = n * amp + t * 0.04 * np.cos(2 * s[k])
        ax.annotate("", xy=p + v, xytext=p, arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.4,
                    mutation_scale=20), zorder=6)
    # spacecraft
    k = idx[len(idx) // 2] + 19
    sx, sy = X[k], Y[k]
    ax.add_patch(plt.Rectangle((sx - 0.028, sy - 0.028), 0.056, 0.056, color="white", zorder=7))
    for dx in (-1, 1):
        ax.add_patch(plt.Rectangle((sx + dx * 0.035 - (0.06 if dx < 0 else 0), sy - 0.016), 0.06, 0.032,
                     color="#5f8fd0", ec="white", lw=1, zorder=7))
    fig.savefig(path, dpi=200, facecolor=BG); plt.close(fig)


def social_preview(path, tmp="/tmp/_gms_sphere.png"):
    """1280x640 GitHub social preview: forward-model sphere left, title and tagline right."""
    global NO_BG
    from PIL import Image, ImageDraw, ImageFont
    NO_BG = True
    try:
        avatar_forward(tmp)
    finally:
        NO_BG = False
    W, H = 1280, 640
    g = np.mgrid[0:H, 0:W].astype(float)
    cx, cy = 335, 320
    glow = np.exp(-(((g[1] - cx)**2 + (g[0] - cy)**2) / (2 * 300.0**2)))
    from matplotlib.colors import to_rgb
    c0, c1 = np.array(to_rgb(BG)), np.array(to_rgb("#1c3354"))
    bg = (c0 * (1 - glow[..., None]) + c1 * glow[..., None]) * 255
    img = Image.fromarray(bg.astype(np.uint8)).convert("RGBA")
    sph = Image.open(tmp).convert("RGBA").resize((720, 720), Image.LANCZOS)
    img.alpha_composite(sph, (cx - 360, cy - 360))
    d = ImageDraw.Draw(img)
    fdir = "/usr/share/fonts/truetype/google-fonts/ofl/firasans/"
    x0, x1 = 665, 1230
    def fit(face, text, size):
        while ImageFont.truetype(fdir + face, size).getlength(text) > x1 - x0:
            size -= 1
        return ImageFont.truetype(fdir + face, size)
    l1, l2 = "Gravity and magnetic forward modelling", "and inversion on a sphere"
    l3 = "Fortran + Python tools"
    title = fit("FiraSans-SemiBold.ttf", "GravMagSphere", 96)
    tag = fit("FiraSans-Light.ttf", l1, 36)
    small = fit("FiraSans-Regular.ttf", l3, 26)
    d.text((x0, 300), "GravMagSphere", font=title, fill="#f4f1ea", anchor="ls")
    d.rectangle((x0 + 4, 326, x0 + 124, 331), fill=GOLD)
    d.text((x0, 392), l1, font=tag, fill="#c9d6e8", anchor="ls")
    d.text((x0, 438), l2, font=tag, fill="#c9d6e8", anchor="ls")
    d.text((x0, 500), l3, font=small, fill="#8fa6c4", anchor="ls")
    img.convert("RGB").save(path)


if __name__ == "__main__":
    out = "/home/claude/avatars"
    avatar_forward(f"{out}/gravmagsphere_avatar_forward_model.png")
    avatar_spectral(f"{out}/gravmagsphere_avatar_spherical_harmonics.png")
    avatar_orbit(f"{out}/gravmagsphere_avatar_orbital_fit.png")
    social_preview(f"{out}/gravmagsphere_social_preview.png")
