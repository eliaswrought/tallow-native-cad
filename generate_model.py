#!/usr/bin/env python3
"""
Tallow Native Dutch Oven — Realistic CAD Generator v2
Generates: pot_body.stl, drain_plug.stl, lid.stl, assembly.stl, viewer.html
Uses numpy-stl for all geometry.
"""

import numpy as np
from stl import mesh
import os, base64, io, struct

# ── Constants ──────────────────────────────────────────────────────────────
OUT_DIR    = os.path.dirname(os.path.abspath(__file__))
SEGS       = 120   # circumference segments
PI         = np.pi


# ══════════════════════════════════════════════════════════════════════════════
#  PRIMITIVE HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _stl_from_triangles(tris):
    """Create stl.Mesh from list of (3×3) triangle arrays."""
    tris = np.asarray(tris, dtype=np.float32)
    m = mesh.Mesh(np.zeros(len(tris), dtype=mesh.Mesh.dtype))
    for i, t in enumerate(tris):
        m.vectors[i] = t
    return m

def _combine(*meshes):
    """Combine multiple stl.Mesh objects into one."""
    all_vecs = np.concatenate([m.vectors for m in meshes if len(m.vectors) > 0])
    m = mesh.Mesh(np.zeros(len(all_vecs), dtype=mesh.Mesh.dtype))
    m.vectors = all_vecs
    return m

def _revolve_profile(profile_rz, segs=SEGS, close=True):
    """
    Revolve a 2-D profile [(r,z), ...] around Z-axis.
    Returns list of triangles.
    profile_rz: list of (r, z) pairs, in order (bottom→top or outside loop)
    close: if True, adds flat caps at top/bottom if r==0 at endpoints
    """
    pts = np.array(profile_rz, dtype=np.float64)
    n   = len(pts)
    angles = np.linspace(0, 2*PI, segs, endpoint=False)
    cos_a  = np.cos(angles)
    sin_a  = np.sin(angles)

    # Build ring of 3-D points: shape (segs, n, 3)
    rings = np.zeros((segs, n, 3))
    for i, (r, z) in enumerate(pts):
        rings[:, i, 0] = r * cos_a
        rings[:, i, 1] = r * sin_a
        rings[:, i, 2] = z

    tris = []
    for a in range(segs):
        b = (a + 1) % segs
        for i in range(n - 1):
            p0 = rings[a, i]
            p1 = rings[b, i]
            p2 = rings[a, i+1]
            p3 = rings[b, i+1]
            # Two triangles for the quad
            r0, r1 = pts[i, 0], pts[i+1, 0]
            if r0 > 1e-9 and r1 > 1e-9:
                tris.append([p0, p1, p2])
                tris.append([p1, p3, p2])
            elif r0 < 1e-9:   # degenerate top: p0==p2 (on axis)
                tris.append([p0, p1, p3])
            else:             # degenerate bottom: p1==p3 (on axis)
                tris.append([p0, p1, p2])

    return tris

def _disk_cap(r, z, segs=SEGS, flip=False):
    """Flat circular disk at height z, radius r."""
    center = np.array([0, 0, z])
    angles = np.linspace(0, 2*PI, segs, endpoint=False)
    tris   = []
    for i in range(segs):
        a0 = angles[i]
        a1 = angles[(i+1) % segs]
        p0 = np.array([r*np.cos(a0), r*np.sin(a0), z])
        p1 = np.array([r*np.cos(a1), r*np.sin(a1), z])
        if flip:
            tris.append([center.copy(), p1, p0])
        else:
            tris.append([center.copy(), p0, p1])
    return tris

def _annular_cap(r_inner, r_outer, z, segs=SEGS, flip=False):
    """Flat annular ring at height z."""
    angles = np.linspace(0, 2*PI, segs, endpoint=False)
    tris   = []
    for i in range(segs):
        a0 = angles[i]
        a1 = angles[(i+1) % segs]
        oi0 = np.array([r_outer*np.cos(a0), r_outer*np.sin(a0), z])
        oi1 = np.array([r_outer*np.cos(a1), r_outer*np.sin(a1), z])
        ii0 = np.array([r_inner*np.cos(a0), r_inner*np.sin(a0), z])
        ii1 = np.array([r_inner*np.cos(a1), r_inner*np.sin(a1), z])
        if flip:
            tris.append([oi0, ii0, oi1])
            tris.append([ii0, ii1, oi1])
        else:
            tris.append([oi0, oi1, ii0])
            tris.append([ii0, oi1, ii1])
    return tris

def _cylinder_band(r, z_bot, z_top, segs=SEGS, flip=False):
    """Vertical cylindrical band."""
    profile = [(r, z_bot), (r, z_top)]
    tris = _revolve_profile(profile, segs)
    if flip:
        tris = [t[::-1] for t in tris]
    return tris

def _hex_prism(across_flats, height, z_base=0.0):
    """
    Hex prism (bolt head shape). 6 sides + top + bottom.
    across_flats: distance between parallel faces
    """
    r = across_flats / (2 * np.cos(PI/6))   # circumradius
    angles = np.linspace(PI/6, 2*PI + PI/6, 7, endpoint=True)
    verts  = [(r*np.cos(a), r*np.sin(a)) for a in angles[:6]]
    center_bot = np.array([0, 0, z_base])
    center_top = np.array([0, 0, z_base + height])
    tris = []
    for i in range(6):
        x0, y0 = verts[i]
        x1, y1 = verts[(i+1) % 6]
        b0 = np.array([x0, y0, z_base])
        b1 = np.array([x1, y1, z_base])
        t0 = np.array([x0, y0, z_base + height])
        t1 = np.array([x1, y1, z_base + height])
        # Side quad
        tris.append([b0, b1, t0])
        tris.append([b1, t1, t0])
        # Bottom fan
        tris.append([center_bot, b1, b0])
        # Top fan
        tris.append([center_top, t0, t1])
    return tris

def _torus_segment(major_r, minor_r, z_center, theta_start, theta_end,
                   segs_major, segs_minor=16):
    """
    Partial torus: major_r = radius of tube center circle, minor_r = tube radius.
    theta range is around Z-axis (for rim loops etc.).
    """
    thetas  = np.linspace(theta_start, theta_end, segs_major + 1)
    phis    = np.linspace(0, 2*PI, segs_minor, endpoint=False)
    tris    = []
    def pt(th, ph):
        ct = np.cos(th); st = np.sin(th); cp = np.cos(ph); sp = np.sin(ph)
        x = (major_r + minor_r*cp)*ct
        y = (major_r + minor_r*cp)*st
        z = z_center + minor_r*sp
        return np.array([x, y, z])
    for i in range(segs_major):
        for j in range(segs_minor):
            p00 = pt(thetas[i],   phis[j])
            p10 = pt(thetas[i+1], phis[j])
            p01 = pt(thetas[i],   phis[(j+1)%segs_minor])
            p11 = pt(thetas[i+1], phis[(j+1)%segs_minor])
            tris.append([p00, p10, p01])
            tris.append([p10, p11, p01])
    return tris

def _rounded_rect_sweep(cx, cy, cz,
                        loop_w, loop_h,
                        cross_w, cross_h, corner_r,
                        segs_path=40, segs_cross=16,
                        tilt_z=0.0):
    """
    Sweep a rounded-rectangular cross-section along a rounded-rectangular path.
    loop_w/h = outer dimensions of the finger hole.
    The handle is placed at cx,cy, axis along X, centred at cz.
    Returns triangle list.
    """
    # Build path (rounded rectangle in XZ plane, swept around Y)
    # The handle emerges in +X from the pot wall.
    # Path: oval loop, wider than tall
    half_w = loop_w / 2.0
    half_h = loop_h / 2.0
    cr     = min(half_w, half_h) * 0.4      # corner radius of the loop path
    straight_x = half_w - cr
    straight_z = half_h - cr

    path_pts = []
    # Build path in local (s, t) where s is along-loop, t is across
    # Right straight
    for s in np.linspace(-straight_z, straight_z, segs_path//4):
        path_pts.append((half_w, s))
    # Top-right corner
    for a in np.linspace(0, PI/2, segs_path//8):
        path_pts.append((half_w - cr + cr*np.cos(a),
                         straight_z + cr*np.sin(a)))
    # Top straight
    for s in np.linspace(straight_x, -straight_x, segs_path//4):
        path_pts.append((s, half_h))
    # Top-left corner
    for a in np.linspace(PI/2, PI, segs_path//8):
        path_pts.append((-half_w + cr + cr*np.cos(a),
                         straight_z + cr*np.sin(a)))
    # Left straight
    for s in np.linspace(straight_z, -straight_z, segs_path//4):
        path_pts.append((-half_w, s))
    # Bottom-left corner
    for a in np.linspace(PI, 3*PI/2, segs_path//8):
        path_pts.append((-half_w + cr + cr*np.cos(a),
                         -straight_z + cr*np.sin(a)))
    # Bottom straight
    for s in np.linspace(-straight_x, straight_x, segs_path//4):
        path_pts.append((s, -half_h))
    # Bottom-right corner
    for a in np.linspace(3*PI/2, 2*PI, segs_path//8):
        path_pts.append((half_w - cr + cr*np.cos(a),
                         -straight_z + cr*np.sin(a)))

    path_pts = np.array(path_pts)
    n = len(path_pts)

    # Build cross-section: rounded rectangle in local frame
    def cross_section(cw, ch, cr2, ns):
        pts = []
        hw = cw/2; hh = ch/2; r2 = min(hw, hh)*0.4
        # corners: right-top, left-top, left-bot, right-bot
        for cx2, cy2, a0 in [(hw-r2, hh-r2, 0), (-hw+r2, hh-r2, PI/2),
                               (-hw+r2, -hh+r2, PI), (hw-r2, -hh+r2, 3*PI/2)]:
            for a in np.linspace(a0, a0+PI/2, ns//4+1)[:-1]:
                pts.append((cx2 + r2*np.cos(a), cy2 + r2*np.sin(a)))
        return np.array(pts)

    cs = cross_section(cross_w, cross_h, corner_r, segs_cross)
    nc = len(cs)

    # For each path point, compute tangent and build frame
    tris = []
    pts3 = []  # shape (n, nc, 3) — world-space ring verts

    for i, (px, pz) in enumerate(path_pts):
        # Tangent in path plane (XZ)
        prev = path_pts[(i - 1) % n]
        nxt  = path_pts[(i + 1) % n]
        tang = np.array([nxt[0]-prev[0], 0.0, nxt[1]-prev[1]])
        tang /= (np.linalg.norm(tang) + 1e-12)
        # Normal perpendicular to tang and to Y
        up   = np.array([0, 1, 0])
        side = np.cross(up, tang)
        side /= (np.linalg.norm(side) + 1e-12)
        up2  = np.cross(tang, side)
        ring = []
        for (u, v) in cs:
            world = np.array([cx + px, cy, cz + pz]) + u*side + v*up2
            ring.append(world)
        pts3.append(ring)

    pts3 = np.array(pts3)

    for i in range(n):
        j = (i + 1) % n
        for k in range(nc):
            l = (k + 1) % nc
            p00 = pts3[i, k]
            p10 = pts3[j, k]
            p01 = pts3[i, l]
            p11 = pts3[j, l]
            tris.append([p00, p10, p01])
            tris.append([p10, p11, p01])

    return tris


# ══════════════════════════════════════════════════════════════════════════════
#  POT BODY
# ══════════════════════════════════════════════════════════════════════════════

def build_pot_body():
    """
    Realistic enameled cast iron Dutch oven pot.
    Outer diameter: ~270mm at widest, 260mm at rim
    Height: 130mm
    Wall thickness: 7mm, bottom thickness: 8mm
    """
    # ── Pot exterior profile (r, z) bottom→top ────────────────────────────
    # The profile has a generous fillet at the base, bellies outward, then
    # tapers back in toward the rim, with a rolled lip.
    #
    # Z=0 is the bottom of the pot exterior.
    # r=0 centre goes up to flat bottom.

    WALL   = 7.0
    BTCK   = 8.0          # bottom thickness
    H_POT  = 130.0        # total exterior height
    R_RIM  = 130.0        # outer radius at rim (260mm OD)
    R_WIDE = 135.0        # outer radius at widest (270mm OD)
    R_BOT  = 100.0        # outer radius at base of belly (200mm flat OD)
    FILLET = 18.0         # base fillet radius
    H_WIDE = 60.0         # height at widest point
    LIP_H  = 6.0          # lip protrusion height at top
    LIP_R  = 3.5          # lip extra radius

    # Interior
    R_INT_BOT = R_BOT - WALL   # inner flat radius at bottom
    R_INT_TOP = R_RIM - WALL
    H_INT_BOT = BTCK            # interior starts here
    H_INT_TOP = H_POT - LIP_H  # interior goes to here (under lip)

    # Build exterior profile with Catmull-Rom-ish interpolation
    def catmull_rom(pts, n_out=60):
        """Simple Catmull-Rom spline through pts -> n_out points."""
        from scipy.interpolate import CubicSpline
        pts = np.array(pts)
        t = np.zeros(len(pts))
        for i in range(1, len(pts)):
            t[i] = t[i-1] + np.linalg.norm(pts[i] - pts[i-1])
        t /= t[-1]
        cs_r = CubicSpline(t, pts[:, 0])
        cs_z = CubicSpline(t, pts[:, 1])
        ti = np.linspace(0, 1, n_out)
        return list(zip(cs_r(ti), cs_z(ti)))

    # Exterior key points (r, z)
    ext_key = [
        (0.0,     0.0),       # centre of base
        (R_BOT,   0.0),       # flat bottom edge
        (R_BOT + FILLET*0.5,  FILLET*0.45),  # fillet start
        (R_WIDE,  H_WIDE),    # widest point
        (R_WIDE - 2, H_WIDE + 25),  # shoulder
        (R_RIM + LIP_R, H_POT - LIP_H),  # start of lip flare
        (R_RIM + LIP_R, H_POT - LIP_H*0.3),  # lip outer
        (R_RIM,   H_POT),     # rim top outer
    ]

    # Interior key points (r, z) — inner surface, going top→bottom
    int_key = [
        (R_INT_TOP, H_INT_TOP),   # inner rim top
        (R_INT_TOP - 1, H_INT_TOP - 10),
        (R_INT_TOP, H_INT_BOT + 20),
        (R_INT_BOT + FILLET*0.3, H_INT_BOT + FILLET*0.5),
        (R_INT_BOT, H_INT_BOT),   # inner flat bottom edge
        (0.0, H_INT_BOT),          # centre bottom interior
    ]

    # Spline exterior (skip the r=0 centre points, handle them separately)
    ext_profile_rz = catmull_rom(ext_key[1:], n_out=60)  # skip (0,0)
    # Prepend bottom flat (r=0 → R_BOT at z=0) — part of the flat bottom
    int_profile_rz = catmull_rom(int_key[:-1], n_out=50)  # skip (0,H_INT)

    tris = []

    # ── Exterior surface (revolved) ───────────────────────────────────────
    ext_rz = [(0.0, 0.0)] + list(ext_profile_rz)
    tris += _revolve_profile(ext_rz, SEGS)

    # ── Interior surface (revolved, normals pointing inward = reversed)
    int_rz = [(0.0, H_INT_BOT)] + list(reversed(int_profile_rz))
    int_rev = [(r, z) for (r, z) in int_rz]
    raw = _revolve_profile(int_rev, SEGS)
    tris += [t[::-1] for t in raw]   # flip normals inward→outward

    # ── Rim annular cap (horizontal ring at top connecting ext lip to int)
    r_rim_out = R_RIM + LIP_R
    r_rim_in  = R_INT_TOP
    tris += _annular_cap(r_rim_in, r_rim_out, H_POT, SEGS, flip=True)

    # ── Handles ──────────────────────────────────────────────────────────
    # Two cast handles 180° apart, near the rim
    HANDLE_R   = R_RIM + LIP_R + 2.0   # radial position of handle centre
    HANDLE_Z   = H_POT - 15.0          # vertical centre of handle
    LOOP_W     = 44.0   # finger hole width
    LOOP_H     = 22.0   # finger hole height
    CROSS_W    = 13.0   # cross-section width
    CROSS_H    = 11.0   # cross-section height
    CORNER_R   = 4.0    # rounded corners of cross section

    for angle in [0.0, PI]:
        cx = HANDLE_R * np.cos(angle)
        cy = HANDLE_R * np.sin(angle)
        htris = _rounded_rect_sweep(
            cx, cy, HANDLE_Z,
            LOOP_W, LOOP_H, CROSS_W, CROSS_H, CORNER_R,
            segs_path=48, segs_cross=16
        )
        tris += htris

    # ── Drain boss on exterior lower sidewall ─────────────────────────────
    # Boss on the pot wall at angle=PI (one side), angled 35° downward
    BOSS_ANGLE   = 0.0      # which side (0 = +X, PI = -X, etc.)
    BOSS_Z_CTR   = 18.0     # z-centre of boss on pot exterior
    BOSS_LENGTH  = 14.0     # how far it protrudes
    BOSS_OD      = 15.0     # outer radius of boss cylinder
    BOSS_ID      = 9.25     # inner (threaded hole) radius ~M18.5

    # The boss protrudes from the pot at 35° downward
    BOSS_TILT    = -35.0 * PI / 180.0

    # Direction vector for boss axis
    bdir = np.array([np.cos(BOSS_ANGLE)*np.cos(BOSS_TILT),
                     np.sin(BOSS_ANGLE)*np.cos(BOSS_TILT),
                     np.sin(BOSS_TILT)])

    # Pot surface radius at z=BOSS_Z_CTR
    # Estimate from exterior profile
    pot_r_at_boss = R_BOT + (R_WIDE - R_BOT) * (BOSS_Z_CTR / H_WIDE)

    # Boss base centre (where it meets the pot)
    boss_base = np.array([
        pot_r_at_boss * np.cos(BOSS_ANGLE),
        pot_r_at_boss * np.sin(BOSS_ANGLE),
        BOSS_Z_CTR
    ])
    boss_tip  = boss_base + bdir * BOSS_LENGTH

    # Build boss cylinder triangles
    boss_tris = _build_boss_cylinder(boss_base, boss_tip, bdir,
                                      BOSS_OD, BOSS_ID, SEGS//3)
    tris += boss_tris

    # ── Drain spout (small half-pipe below boss) ──────────────────────────
    spout_tris = _build_drain_spout(boss_base, BOSS_ANGLE, BOSS_Z_CTR)
    tris += spout_tris

    return _stl_from_triangles(tris)


def _build_boss_cylinder(base, tip, axis, od, id_, segs=40):
    """Cylindrical boss: solid cylinder with central hole."""
    # Build a coordinate frame perpendicular to axis
    ax = axis / np.linalg.norm(axis)
    # Find a perpendicular
    if abs(ax[0]) < 0.9:
        perp = np.cross(ax, [1, 0, 0])
    else:
        perp = np.cross(ax, [0, 1, 0])
    perp /= np.linalg.norm(perp)
    side = np.cross(ax, perp)

    angles = np.linspace(0, 2*PI, segs, endpoint=False)
    def ring(centre, r):
        return [centre + r*(np.cos(a)*perp + np.sin(a)*side) for a in angles]

    outer_base = ring(base, od)
    outer_tip  = ring(tip,  od)
    inner_base = ring(base, id_)
    inner_tip  = ring(tip,  id_)

    tris = []
    for i in range(segs):
        j = (i+1) % segs
        ob0, ob1 = outer_base[i], outer_base[j]
        ot0, ot1 = outer_tip[i],  outer_tip[j]
        ib0, ib1 = inner_base[i], inner_base[j]
        it0, it1 = inner_tip[i],  inner_tip[j]

        # Outer cylinder wall
        tris += [[ob0, ob1, ot0], [ob1, ot1, ot0]]
        # Inner cylinder wall (normals face inward)
        tris += [[ib0, it0, ib1], [it0, it1, ib1]]
        # Annular base ring
        tris += [[ob0, ib0, ob1], [ib0, ib1, ob1]]
        # Annular tip ring
        tris += [[ot0, ot1, it0], [ot1, it1, it0]]

    return tris


def _build_drain_spout(boss_base, boss_angle, boss_z, segs=12):
    """Small curved half-pipe spout below the drain boss."""
    tris = []
    # Spout: half-cylinder pointing downward from boss base
    spout_len = 22.0
    r_wide    = 9.0
    r_narrow  = 5.5

    # Spout runs from boss_base downward
    start = boss_base.copy()
    end   = start + np.array([0, 0, -spout_len])

    # Build two half-cylinder caps and side surface
    # Half cylinder: angles 0→PI on the "outward" side
    outward = np.array([np.cos(boss_angle), np.sin(boss_angle), 0])
    right   = np.cross(outward, [0, 0, 1])
    right  /= np.linalg.norm(right)

    half_angles = np.linspace(0, PI, segs+1)

    def half_ring(centre, r):
        pts = []
        for a in half_angles:
            p = centre + r*(np.cos(a)*outward + np.sin(a)*right)
            pts.append(p)
        return pts

    base_ring = half_ring(start, r_wide)
    tip_ring  = half_ring(end,   r_narrow)

    for i in range(segs):
        b0 = base_ring[i];   b1 = base_ring[i+1]
        t0 = tip_ring[i];    t1 = tip_ring[i+1]
        tris += [[b0, b1, t0], [b1, t1, t0]]

    # Back face of spout (flat, facing inward)
    for i in range(segs):
        tris.append([start, end, base_ring[i]])

    return tris


# ══════════════════════════════════════════════════════════════════════════════
#  LID
# ══════════════════════════════════════════════════════════════════════════════

def build_lid():
    """
    Domed lid with nested rim, vent hole, and mushroom knob.
    OD: 262mm, dome rise: ~18mm
    """
    R_LID    = 131.0    # outer radius
    R_NEST   = 126.0    # inner lip starts here (fits inside pot)
    LIP_DROP = 12.0     # how far lip hangs down
    WALL     = 6.0      # wall thickness of lid
    DOME_H   = 18.0     # dome height at centre
    VENT_R   = 5.0      # vent hole radius
    KNOB_BASE_R = 18.0
    KNOB_TOP_R  = 12.0
    KNOB_H      = 22.0

    # ── Dome exterior profile (r, z) ─────────────────────────────────────
    # Gentle arc
    def dome_z_ext(r):
        # Spherical cap formula, then adjust
        if r >= R_LID:
            return 0.0
        # Simple cosine dome
        t = r / R_LID
        return DOME_H * (1 - t**2) * 1.05

    # Exterior dome profile: from rim inward to vent hole, plus outer lip
    n_dome = 50
    ext_rz = []
    # Start at rim outer edge z=0
    ext_rz.append((R_LID, 0.0))
    # Lip area (small step)
    ext_rz.append((R_LID, 3.0))
    # Dome outer shoulder
    for r in np.linspace(R_LID, VENT_R, n_dome):
        z = dome_z_ext(r) + 3.0
        ext_rz.append((r, z))

    # Interior dome profile (offset inward by WALL thickness along normal)
    # Simplified: offset z by -WALL, r by +WALL near rim
    def dome_z_int(r):
        return dome_z_ext(r) + 3.0 - WALL

    int_rz = []
    for r in np.linspace(VENT_R, R_NEST, n_dome):
        z = max(dome_z_int(r), -LIP_DROP + 0.5)
        int_rz.append((r, z))

    # Inner lip profile (hanging down)
    int_rz.append((R_NEST, dome_z_int(R_NEST)))
    int_rz.append((R_NEST, -LIP_DROP + WALL))
    int_rz.append((R_NEST - WALL, -LIP_DROP + WALL))
    int_rz.append((R_NEST - WALL, -LIP_DROP))

    tris = []

    # ── Exterior dome (revolve ext profile) ──────────────────────────────
    ext_full = [(0.0, dome_z_ext(0)+3.0)] + ext_rz
    tris += _revolve_profile(ext_full, SEGS)

    # ── Vent hole: annular cap at top of dome ─────────────────────────────
    z_vent = dome_z_ext(VENT_R) + 3.0
    tris  += _annular_cap(VENT_R, VENT_R + 0.1, z_vent, SEGS//2)

    # ── Interior dome (revolved, normals inward) ──────────────────────────
    full_int = [(0.0, dome_z_int(0))] + int_rz + [(0.0, -LIP_DROP)]
    raw = _revolve_profile(full_int, SEGS)
    tris += [t[::-1] for t in raw]

    # ── Outer lip outer wall ──────────────────────────────────────────────
    # From r=R_LID, z=0 down to lip bottom edge
    tris += _cylinder_band(R_LID, -LIP_DROP + WALL, 0.0, SEGS)

    # ── Bottom of outer lip annulus ───────────────────────────────────────
    tris += _annular_cap(R_NEST, R_LID, -LIP_DROP + WALL, SEGS)

    # ── Knob: mushroom shape (revolved) ──────────────────────────────────
    z_knob_base = dome_z_ext(0) + 3.0
    KH = KNOB_H
    KB = KNOB_BASE_R
    KT = KNOB_TOP_R

    knob_profile = [
        (VENT_R,   z_knob_base),              # base inner (vent hole)
        (KB,       z_knob_base + 4.0),        # flared base
        (KB,       z_knob_base + KH * 0.4),   # cylindrical stem
        (KT,       z_knob_base + KH * 0.75),  # narrow waist
        (KB * 0.9, z_knob_base + KH * 0.90),  # mushroom cap wide
        (KB * 0.9, z_knob_base + KH),         # cap top outer
        (KT * 0.5, z_knob_base + KH + 4.0),  # top dome
        (0.0,      z_knob_base + KH + 5.5),   # tip
    ]
    tris += _revolve_profile(knob_profile, SEGS//2)

    # ── Knob inner hollow (knob is solid so no inner needed for simple model)
    # Just close the vent hole from inside with a thin cap
    tris += _disk_cap(VENT_R, dome_z_int(VENT_R) + 0.5, SEGS//2, flip=True)

    return _stl_from_triangles(tris)


# ══════════════════════════════════════════════════════════════════════════════
#  DRAIN PLUG (M18 automotive oil drain plug)
# ══════════════════════════════════════════════════════════════════════════════

def build_drain_plug():
    """
    Realistic automotive oil drain plug M18x1.5:
    - 6-sided hex bolt head, 15mm across flats, 9mm tall
    - Cylindrical threaded shank, 17.5mm dia, 13mm long
    - 3 thread-suggestion grooves on shank
    - Chamfered tip
    - Crush washer (22mm OD, 18.5mm ID, 1.5mm thick)
    All dimensions in mm, centred at origin, pointing in +X direction.
    """
    HEX_AF   = 15.0   # across flats
    HEX_H    = 9.0    # hex head height
    SHANK_R  = 8.75   # shank radius (17.5mm dia)
    SHANK_L  = 13.0   # shank length
    CHAMP    = 1.5    # chamfer length at tip
    WASHER_OD = 11.0  # crush washer outer radius
    WASHER_ID = 9.25  # crush washer inner radius
    WASHER_T  = 1.5   # washer thickness

    # Orientation: hex head at x<0, shank extending in +X from hex head face
    # Place hex head from x = -HEX_H to x = 0
    # Shank from x = 0 to x = SHANK_L
    # Washer sits at x = 0 (between hex face and boss)

    tris = []

    # ── Hex head ─────────────────────────────────────────────────────────
    r_hex = HEX_AF / (2 * np.cos(PI/6))
    angles_hex = np.linspace(PI/6, 2*PI + PI/6, 7, endpoint=True)
    verts_hex  = [(r_hex*np.cos(a), r_hex*np.sin(a)) for a in angles_hex[:6]]

    # Hex prism: axis along X, from x = -HEX_H to x = 0
    center_back = np.array([-HEX_H, 0, 0])
    center_face = np.array([0, 0, 0])

    for i in range(6):
        y0, z0 = verts_hex[i]
        y1, z1 = verts_hex[(i+1)%6]
        b0 = np.array([-HEX_H, y0, z0])
        b1 = np.array([-HEX_H, y1, z1])
        f0 = np.array([0, y0, z0])
        f1 = np.array([0, y1, z1])
        # Side face
        tris += [[b0, f0, b1], [f0, f1, b1]]
        # Back cap
        tris.append([center_back, b1, b0])
        # Front cap (face) — annular later, but for full hex add triangles
        # Actually a full hex face: no shank overlap concern for visual
        tris.append([center_face, f0, f1])

    # The front face of the hex has the shank attached.
    # Remove the center_face full cap triangles, replace with annular ring
    # (shank hole in the middle). We'll leave it simple — STL for visualisation.

    # ── Shank with thread grooves ─────────────────────────────────────────
    # Profile (r, x) from x=0 to x=SHANK_L
    groove_depth = 0.6
    groove_w     = 1.0
    n_grooves    = 3
    groove_starts = [SHANK_L*0.25, SHANK_L*0.50, SHANK_L*0.72]

    shank_profile_rx = []
    shank_profile_rx.append((SHANK_R, 0.0))  # shank base at hex face

    cur_x = 0.0
    for gx in groove_starts:
        shank_profile_rx.append((SHANK_R, gx))           # before groove
        shank_profile_rx.append((SHANK_R - groove_depth, gx))          # groove floor
        shank_profile_rx.append((SHANK_R - groove_depth, gx + groove_w))
        shank_profile_rx.append((SHANK_R, gx + groove_w))    # after groove

    # Chamfer at tip
    shank_profile_rx.append((SHANK_R, SHANK_L - CHAMP))
    shank_profile_rx.append((SHANK_R - CHAMP, SHANK_L))
    shank_profile_rx.append((0.0, SHANK_L))  # tip centre

    # Revolve around X-axis (swap r→Y/Z, x→X)
    # Our _revolve_profile uses Z-axis. Rotate result 90° to X-axis:
    # r in profile = sqrt(Y²+Z²), z in profile = X position
    shank_rz = [(r, x) for (r, x) in shank_profile_rx]
    shank_tris_raw = _revolve_profile(shank_rz, SEGS)

    # Rotate 90° around Y: (x,y,z) → (z,y,-x) ... actually swap Z→X
    # Original revolved around Z-axis, so shank point is (r*cos,r*sin, x_pos).
    # We want it along X, so: new = (x_pos, r*cos, r*sin)
    def swap_zx(t):
        result = []
        for v in t:
            result.append(np.array([v[2], v[0], v[1]]))
        return result

    for t in shank_tris_raw:
        tris.append(swap_zx(t))

    # ── Crush washer ─────────────────────────────────────────────────────
    # Flat annular ring at x=0, slightly squished
    washer_tris = _annular_cap(WASHER_ID, WASHER_OD, 0.0, SEGS//2, flip=False)
    washer_back = _annular_cap(WASHER_ID, WASHER_OD, -WASHER_T, SEGS//2, flip=True)
    # Outer cylindrical edge
    washer_outer = _cylinder_band(WASHER_OD, -WASHER_T, 0.0, SEGS//2)
    # Inner ring around shank
    washer_inner_raw = _cylinder_band(WASHER_ID, -WASHER_T, 0.0, SEGS//2, flip=True)

    # Rotate washer to be on YZ plane (it stays at x=0 — no rotation needed)
    tris += washer_tris
    tris += washer_back
    tris += washer_outer
    tris += washer_inner_raw

    # Need to rotate washer tris from XY to YZ plane? Actually washer is
    # already in XY at z=0 plane, but we want it perpendicular to plug axis (X).
    # So we need to rotate those washer annular tris 90° around Y axis:
    # (x,y,z) → (z,y,-x)  — annular cap is at z=0, so z→0, x stays... actually
    # the _annular_cap is in XY plane (z=const), so (x,y,z=0) → plug-axis frame:
    # The shank goes along X; washer should be in YZ plane.
    # _annular_cap makes r in XY, so verts are (r*cos,r*sin,z).
    # Need to transform: X→-Z, Y→Y, Z→X  (rotate -90° around Y)
    # i.e. new_x=old_z, new_y=old_y, new_z=-old_x

    def rot_y90(t):
        result = []
        for v in t:
            result.append(np.array([v[2], v[1], -v[0]]))
        return result

    # Redo washer properly with rotation
    washer_all = washer_tris + washer_back + washer_outer + washer_inner_raw
    # Remove the already-added washer tris and re-add rotated
    # (Easier: just rebuild)
    tris = [t for t in tris if len(t) == 3]  # keep valid

    # Rebuild drain plug (cleaner approach)
    all_tris = []

    # Hex head tris (already built above, but let's redo cleanly)
    for i in range(6):
        y0, z0 = verts_hex[i]
        y1, z1 = verts_hex[(i+1)%6]
        b0 = np.array([-HEX_H, y0, z0])
        b1 = np.array([-HEX_H, y1, z1])
        f0 = np.array([0, y0, z0])
        f1 = np.array([0, y1, z1])
        all_tris += [[b0, f0, b1], [f0, f1, b1]]
        all_tris.append([center_back, b1, b0])
        all_tris.append([center_face, f0, f1])

    # Shank (revolved around Z, then rotated to X)
    for t in shank_tris_raw:
        all_tris.append(swap_zx(t))

    # Washer (annular, in YZ plane at x=0)
    def make_washer():
        w_tris = []
        angles = np.linspace(0, 2*PI, SEGS//2, endpoint=False)
        for i in range(len(angles)):
            a0 = angles[i]; a1 = angles[(i+1)%len(angles)]
            # Front face (x=0, facing +X)
            oo0 = np.array([0, WASHER_OD*np.cos(a0), WASHER_OD*np.sin(a0)])
            oo1 = np.array([0, WASHER_OD*np.cos(a1), WASHER_OD*np.sin(a1)])
            ii0 = np.array([0, WASHER_ID*np.cos(a0), WASHER_ID*np.sin(a0)])
            ii1 = np.array([0, WASHER_ID*np.cos(a1), WASHER_ID*np.sin(a1)])
            bo0 = np.array([-WASHER_T, WASHER_OD*np.cos(a0), WASHER_OD*np.sin(a0)])
            bo1 = np.array([-WASHER_T, WASHER_OD*np.cos(a1), WASHER_OD*np.sin(a1)])
            bi0 = np.array([-WASHER_T, WASHER_ID*np.cos(a0), WASHER_ID*np.sin(a0)])
            bi1 = np.array([-WASHER_T, WASHER_ID*np.cos(a1), WASHER_ID*np.sin(a1)])
            # Front annulus
            w_tris += [[oo0, oo1, ii0], [oo1, ii1, ii0]]
            # Back annulus
            w_tris += [[bo0, bi0, bo1], [bo1, bi0, bi1]]
            # Outer edge
            w_tris += [[oo0, bo0, oo1], [bo0, bo1, oo1]]
            # Inner edge
            w_tris += [[ii0, ii1, bi0], [ii1, bi1, bi0]]
        return w_tris

    all_tris += make_washer()

    return _stl_from_triangles(all_tris)


# ══════════════════════════════════════════════════════════════════════════════
#  ASSEMBLY
# ══════════════════════════════════════════════════════════════════════════════

def build_assembly(pot, lid, plug):
    """Combine pot + lid (offset above) + drain plug (on boss)."""
    # Lid sits on top of pot (offset +135mm in Z)
    POT_H     = 130.0
    LID_Z     = POT_H + 2.0  # small gap

    # Drain plug sits on the boss, extending outward
    # Boss is at +X side, z=18, angled -35°
    # Plug's shank extends in +X; rotate plug -35° around Y, then translate
    BOSS_Z    = 18.0
    # Approximate outer radius at boss height
    BOSS_R_POT = 100.0 + (135.0 - 100.0) * (BOSS_Z / 60.0)
    PLUG_X    = BOSS_R_POT + 14.0   # shank tip is at +14mm from pot surface
    BOSS_TILT = -35.0 * PI / 180.0

    def offset_mesh(m, dx=0, dy=0, dz=0):
        nm = mesh.Mesh(np.zeros(len(m.vectors), dtype=mesh.Mesh.dtype))
        nm.vectors = m.vectors + np.array([dx, dy, dz])
        return nm

    def rotate_mesh_y(m, angle):
        """Rotate mesh around Y axis."""
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        nm = mesh.Mesh(np.zeros(len(m.vectors), dtype=mesh.Mesh.dtype))
        nm.vectors = np.einsum('ij,klj->kli', R, m.vectors)
        return nm

    lid_offset = offset_mesh(lid, dz=LID_Z)

    # Rotate plug: 180° to face hex head outward, then tilt by BOSS_TILT
    # The drain plug model has shank at +X, hex head at -X.
    # We want hex head at +X (outward from pot), shank at -X (into boss).
    # So rotate by PI around Y first, then apply BOSS_TILT.
    plug_flipped  = rotate_mesh_y(plug, PI)
    plug_rotated  = rotate_mesh_y(plug_flipped, BOSS_TILT)
    # Place so hex head face (x=0 in plug space → x=PLUG_X in world)
    plug_placed  = offset_mesh(plug_rotated, dx=PLUG_X, dz=BOSS_Z)

    return _combine(pot, lid_offset, plug_placed)


# ══════════════════════════════════════════════════════════════════════════════
#  VIEWER HTML
# ══════════════════════════════════════════════════════════════════════════════

def build_viewer_html(assembly_stl_path):
    with open(assembly_stl_path, 'rb') as f:
        stl_b64 = base64.b64encode(f.read()).decode('ascii')

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0">
<title>Tallow Native Dutch Oven — 3D Preview</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{ width: 100%; height: 100%; background: #111318; overflow: hidden; font-family: -apple-system, system-ui, sans-serif; }}
  #canvas-container {{ width: 100%; height: 100%; }}
  canvas {{ display: block; width: 100% !important; height: 100% !important; }}
  #overlay {{
    position: fixed; top: 0; left: 0; right: 0;
    padding: 14px 20px;
    background: linear-gradient(to bottom, rgba(0,0,0,0.7) 0%, transparent 100%);
    display: flex; justify-content: space-between; align-items: center;
    pointer-events: none; z-index: 10;
  }}
  #title {{ color: #f0c87a; font-size: 15px; font-weight: 600; letter-spacing: 0.05em; }}
  #subtitle {{ color: rgba(255,255,255,0.5); font-size: 11px; margin-top: 2px; }}
  #controls {{
    position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%);
    color: rgba(255,255,255,0.38); font-size: 11px; text-align: center;
    pointer-events: none; z-index: 10; white-space: nowrap;
  }}
  #loading {{
    position: fixed; top: 50%; left: 50%; transform: translate(-50%,-50%);
    color: #f0c87a; font-size: 14px; z-index: 20; text-align: center;
  }}
  .spinner {{
    width: 36px; height: 36px; border: 3px solid rgba(240,200,122,0.2);
    border-top-color: #f0c87a; border-radius: 50%;
    animation: spin 0.9s linear infinite; margin: 0 auto 12px;
  }}
  @keyframes spin {{ to {{ transform: rotate(360deg); }} }}
</style>
</head>
<body>
<div id="loading"><div class="spinner"></div>Loading model…</div>
<div id="overlay">
  <div>
    <div id="title">Tallow Native Dutch Oven</div>
    <div id="subtitle">Cast Iron · M18 Drain Plug · Enameled Lid</div>
  </div>
</div>
<div id="canvas-container"><canvas id="c"></canvas></div>
<div id="controls">Drag to rotate &nbsp;·&nbsp; Scroll to zoom &nbsp;·&nbsp; Right-drag to pan</div>

<script type="importmap">
{{
  "imports": {{
    "three": "https://cdn.jsdelivr.net/npm/three@0.163.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.163.0/examples/jsm/"
  }}
}}
</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

// ── Scene setup ──────────────────────────────────────────────────────────
const canvas   = document.getElementById('c');
const renderer = new THREE.WebGLRenderer({{ canvas, antialias: true }});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.2;
renderer.setClearColor(0x111318);

const scene  = new THREE.Scene();
scene.background = new THREE.Color(0x111318);
scene.fog = new THREE.Fog(0x111318, 600, 1200);

const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 2000);
camera.position.set(320, 200, 380);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.autoRotate    = true;
controls.autoRotateSpeed = 0.9;
controls.minDistance   = 80;
controls.maxDistance   = 900;
controls.target.set(0, 50, 0);

// ── Lighting ─────────────────────────────────────────────────────────────
const ambient = new THREE.AmbientLight(0xffeedd, 0.6);
scene.add(ambient);

const key = new THREE.DirectionalLight(0xfff5e8, 2.8);
key.position.set(300, 400, 250);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.camera.near = 10; key.shadow.camera.far = 1200;
key.shadow.camera.left = -400; key.shadow.camera.right = 400;
key.shadow.camera.top = 400; key.shadow.camera.bottom = -400;
scene.add(key);

const fill = new THREE.DirectionalLight(0x88aaff, 0.8);
fill.position.set(-300, 100, -200);
scene.add(fill);

const rim = new THREE.DirectionalLight(0xff9944, 0.5);
rim.position.set(0, -100, -400);
scene.add(rim);

// ── Ground plane ─────────────────────────────────────────────────────────
const ground = new THREE.Mesh(
  new THREE.PlaneGeometry(2000, 2000),
  new THREE.MeshStandardMaterial({{
    color: 0x1a1d24, roughness: 0.9, metalness: 0.1
  }})
);
ground.rotation.x = -Math.PI / 2;
ground.position.y = -2;
ground.receiveShadow = true;
scene.add(ground);

// ── STL Loader (inline, no import needed for binary) ─────────────────────
function parseBinarySTL(buffer) {{
  const reader = new DataView(buffer);
  const numTri = reader.getUint32(80, true);
  const pos    = new Float32Array(numTri * 9);
  const norm   = new Float32Array(numTri * 9);
  let off = 84;
  for (let i = 0; i < numTri; i++) {{
    const nx = reader.getFloat32(off,    true); off += 4;
    const ny = reader.getFloat32(off,    true); off += 4;
    const nz = reader.getFloat32(off,    true); off += 4;
    for (let v = 0; v < 3; v++) {{
      const x = reader.getFloat32(off, true); off += 4;
      const y = reader.getFloat32(off, true); off += 4;
      const z = reader.getFloat32(off, true); off += 4;
      const base = (i*3+v)*3;
      pos[base]=x; pos[base+1]=y; pos[base+2]=z;
      norm[base]=nx; norm[base+1]=ny; norm[base+2]=nz;
    }}
    off += 2; // attr
  }}
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos,  3));
  geo.setAttribute('normal',   new THREE.BufferAttribute(norm, 3));
  return geo;
}}

// ── Load embedded STL ─────────────────────────────────────────────────────
const b64 = `{stl_b64}`;
const binary = atob(b64);
const buffer = new ArrayBuffer(binary.length);
const view   = new Uint8Array(buffer);
for (let i = 0; i < binary.length; i++) view[i] = binary.charCodeAt(i);

const geo = parseBinarySTL(buffer);

// Compute bounding box and centre the model
geo.computeBoundingBox();
const bb  = geo.boundingBox;
const cx  = (bb.min.x + bb.max.x) / 2;
const cy  = (bb.min.y + bb.max.y) / 2;
const cz  = (bb.min.z + bb.max.z) / 2;
geo.translate(-cx, -bb.min.y, -cz);

// Scale from mm to scene units (1:1 but shift)
const mat = new THREE.MeshStandardMaterial({{
  color:     0xc0522a,   // burnt sienna — cast iron enamel
  roughness: 0.45,
  metalness: 0.25,
  envMapIntensity: 0.8,
}});

const mesh3 = new THREE.Mesh(geo, mat);
mesh3.castShadow    = true;
mesh3.receiveShadow = true;
scene.add(mesh3);

// ── Resize handler ────────────────────────────────────────────────────────
function resize() {{
  const w = canvas.parentElement.clientWidth;
  const h = canvas.parentElement.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}}
window.addEventListener('resize', resize);
resize();

document.getElementById('loading').style.display = 'none';

// ── Render loop ───────────────────────────────────────────────────────────
function animate() {{
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}}
animate();
</script>
</body>
</html>
"""
    return html


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    try:
        from scipy.interpolate import CubicSpline
    except ImportError:
        print("Installing scipy for spline curves...")
        import subprocess, sys
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'scipy', '-q'])

    print("Building pot body...", flush=True)
    pot  = build_pot_body()
    pot_path = os.path.join(OUT_DIR, 'pot_body.stl')
    pot.save(pot_path)
    print(f"  → {pot_path} ({len(pot.vectors)} triangles)")

    print("Building lid...", flush=True)
    lid  = build_lid()
    lid_path = os.path.join(OUT_DIR, 'lid.stl')
    lid.save(lid_path)
    print(f"  → {lid_path} ({len(lid.vectors)} triangles)")

    print("Building drain plug...", flush=True)
    plug = build_drain_plug()
    plug_path = os.path.join(OUT_DIR, 'drain_plug.stl')
    plug.save(plug_path)
    print(f"  → {plug_path} ({len(plug.vectors)} triangles)")

    print("Building assembly...", flush=True)
    asm  = build_assembly(pot, lid, plug)
    asm_path = os.path.join(OUT_DIR, 'assembly.stl')
    asm.save(asm_path)
    print(f"  → {asm_path} ({len(asm.vectors)} triangles)")

    print("Building viewer.html...", flush=True)
    html = build_viewer_html(asm_path)
    viewer_path = os.path.join(OUT_DIR, 'viewer.html')
    with open(viewer_path, 'w') as f:
        f.write(html)
    print(f"  → {viewer_path} ({len(html)//1024}KB)")

    print("\n✓ All files generated successfully.")


if __name__ == '__main__':
    main()
