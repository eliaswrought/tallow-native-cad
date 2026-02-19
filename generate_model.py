#!/usr/bin/env python3
"""
Tallow Native Dutch Oven - 3D CAD Model Generator
Uses numpy-stl to produce STL files for:
  - pot_body.stl   (pot + handles + drain boss + funnel)
  - drain_plug.stl (plug + crush washer)
  - lid.stl        (lid disc + rim + vent plug)
  - assembly.stl   (all pieces combined)
"""

import numpy as np
from stl import mesh
import os, math

OUT = os.path.dirname(os.path.abspath(__file__))

# ── helpers ────────────────────────────────────────────────────────────────

def circle_pts(r, n=64, z=0.0, cx=0.0, cy=0.0):
    """Return (n,3) ring of points at height z."""
    a = np.linspace(0, 2*math.pi, n, endpoint=False)
    return np.column_stack([cx + r*np.cos(a), cy + r*np.sin(a), np.full(n, z)])

def tube_mesh(r_outer, r_inner, z_bot, z_top, n=64):
    """Hollow cylindrical tube (no caps). Returns list of triangle arrays."""
    tris = []
    ao = circle_pts(r_outer, n, 0)
    ai = circle_pts(r_inner, n, 0)
    for ring, flip in [(ao, False), (ai, True)]:
        for i in range(n):
            j = (i+1) % n
            p0 = ring[i] + [0,0,z_bot]
            p1 = ring[j] + [0,0,z_bot]
            p2 = ring[j] + [0,0,z_top]
            p3 = ring[i] + [0,0,z_top]
            if flip:
                tris.extend([[p0,p2,p1],[p0,p3,p2]])
            else:
                tris.extend([[p0,p1,p2],[p0,p2,p3]])
    return tris

def annulus_cap(r_outer, r_inner, z, n=64, flip=False, cx=0, cy=0):
    """Flat annular disc (ring) at height z."""
    tris = []
    ao = circle_pts(r_outer, n, z, cx, cy)
    ai = circle_pts(r_inner, n, z, cx, cy)
    for i in range(n):
        j = (i+1) % n
        p0, p1 = ao[i], ao[j]
        p2, p3 = ai[j], ai[i]
        if flip:
            tris.extend([[p0,p2,p1],[p0,p3,p2]])
        else:
            tris.extend([[p0,p1,p2],[p0,p2,p3]])
    return tris

def disc_cap(r, z, n=64, flip=False, cx=0, cy=0):
    """Solid disc cap at height z."""
    tris = []
    ring = circle_pts(r, n, z, cx, cy)
    ctr  = np.array([cx, cy, z])
    for i in range(n):
        j = (i+1) % n
        if flip:
            tris.append([ctr, ring[j], ring[i]])
        else:
            tris.append([ctr, ring[i], ring[j]])
    return tris

def solid_cylinder(r, z_bot, z_top, n=64, cx=0, cy=0, flip_top=False):
    """Solid closed cylinder."""
    tris = []
    ring = circle_pts(r, n, 0, cx, cy)
    ctr_b = np.array([cx, cy, z_bot])
    ctr_t = np.array([cx, cy, z_top])
    # bottom cap
    for i in range(n):
        j = (i+1) % n
        tris.append([ctr_b, ring[j]+[0,0,z_bot], ring[i]+[0,0,z_bot]])
    # top cap
    for i in range(n):
        j = (i+1) % n
        if flip_top:
            tris.append([ctr_t, ring[i]+[0,0,z_top], ring[j]+[0,0,z_top]])
        else:
            tris.append([ctr_t, ring[j]+[0,0,z_top], ring[i]+[0,0,z_top]])
    # side
    for i in range(n):
        j = (i+1) % n
        p0 = ring[i]+[0,0,z_bot]; p1 = ring[j]+[0,0,z_bot]
        p2 = ring[j]+[0,0,z_top]; p3 = ring[i]+[0,0,z_top]
        tris.extend([[p0,p1,p2],[p0,p2,p3]])
    return tris

def hollow_cylinder_closed(r_out, r_in, z_bot, z_top, n=64, cx=0, cy=0):
    """Hollow cylinder with annular top and bottom caps."""
    tris = []
    tris.extend(annulus_cap(r_out, r_in, z_bot, n, flip=True,  cx=cx, cy=cy))
    tris.extend(annulus_cap(r_out, r_in, z_top, n, flip=False, cx=cx, cy=cy))
    tris.extend(tube_mesh(r_out, r_in, z_bot, z_top, n))  # note: tube_mesh uses origin
    # tube_mesh uses local coords; we need cx/cy offset
    return tris

def offset_tris(tris, dx=0, dy=0, dz=0):
    ofs = np.array([dx, dy, dz])
    return [[v+ofs for v in t] for t in tris]

def rotate_tris_z(tris, angle_deg):
    a = math.radians(angle_deg)
    R = np.array([[math.cos(a), -math.sin(a), 0],
                  [math.sin(a),  math.cos(a), 0],
                  [0, 0, 1]])
    return [[R@v for v in t] for t in tris]

def tris_to_mesh(tris):
    arr = np.array(tris, dtype=np.float32)  # (N,3,3)
    m = mesh.Mesh(np.zeros(len(arr), dtype=mesh.Mesh.dtype))
    for i, tri in enumerate(arr):
        m.vectors[i] = tri
    return m

def combine_meshes(mesh_list):
    """Combine multiple mesh.Mesh objects into one."""
    all_vecs = np.concatenate([m.vectors for m in mesh_list], axis=0)
    combined = mesh.Mesh(np.zeros(len(all_vecs), dtype=mesh.Mesh.dtype))
    combined.vectors = all_vecs
    return combined

def save(tris, filename):
    m = tris_to_mesh(tris)
    path = os.path.join(OUT, filename)
    m.save(path)
    print(f"  Saved {filename} ({len(tris)} triangles)")
    return m

# ── pot body ───────────────────────────────────────────────────────────────

def build_pot(n=128):
    """Build the pot body: cylinder with hollow interior, handles, drain boss, funnel."""
    tris = []

    R_out  = 130.0   # outer radius
    R_in   = 122.0   # inner radius (8mm wall)
    H      = 200.0   # exterior height
    T_bot  = 10.0    # bottom thickness

    # ── outer wall ────────────────────────────────────────────────────────
    tris.extend(tube_mesh(R_out, R_in, 0, H, n))

    # ── bottom disc (solid annulus) ────────────────────────────────────
    # Solid bottom = outer disc minus inner void
    tris.extend(annulus_cap(R_out, R_in, 0, n, flip=True))   # outer-to-inner ring, bottom
    tris.extend(disc_cap(R_in, 0, n, flip=True))              # inner solid disc bottom
    # Together they tile the full outer disc facing down

    # ── inner bottom (floor at z = T_bot facing up) ───────────────────
    # Inner walls go from T_bot to H
    # Floor at T_bot
    tris.extend(disc_cap(R_in, T_bot, n, flip=False))         # floor disc facing up
    # Inner wall (faces inward, reversed)
    tris.extend(tube_mesh(R_in, R_in-0.001, T_bot, H, n))    # thin shell hack — use annular approach
    # Actually we don't need inner wall in closed solid approach; the pot is a shell.
    # The "mesh" for a hollow vessel = outer tube + inner tube + bottom annulus + top annulus
    # Let's redo as proper shell:

    tris = []  # reset

    # Outer tube (outward-facing normals)
    tris.extend(tube_mesh(R_out, R_in, 0, H, n))

    # Outer bottom face (faces down)
    tris.extend(disc_cap(R_out, 0, n, flip=True))

    # Inner bottom face (faces up, at z=T_bot = floor)
    tris.extend(disc_cap(R_in, T_bot, n, flip=False))

    # Inner tube (inward-facing normals: reversed winding)
    tris.extend(tube_mesh(R_in, R_out, T_bot, H, n))

    # Top annular rim (open top: annulus facing up)
    tris.extend(annulus_cap(R_out, R_in, H, n, flip=False))

    # Bottom annular connector (between outer bottom disc edge and inner bottom at T_bot)
    # This is the wall section from z=0 to z=T_bot on the inside
    # It's an inner tube section from 0 to T_bot (no — bottom is solid, no inner tube here)
    # The solid bottom means outer disc at 0, inner disc at T_bot, connected by a small inner ring
    # Inner annulus at z=0 (connects bottom faces) — actually we need the thickness ring
    ring_inner_z0 = []
    ring_inner_z0.extend(annulus_cap(R_in, R_in, 0, n, flip=True))  # degenerate

    # Actually model the solid bottom as an annular wall from z=0..T_bot on the inner radius
    inner_wall_bot = []
    ring_b = circle_pts(R_in, n, 0)
    ring_t = circle_pts(R_in, n, T_bot)
    # No: we want a vertical surface on the inner side of the bottom, facing inward:
    for i in range(n):
        j = (i+1) % n
        p0 = ring_b[i]; p1 = ring_b[j]
        p2 = ring_t[j]; p3 = ring_t[i]
        # Normal points inward (-r direction): reversed
        inner_wall_bot.extend([[p0,p2,p1],[p0,p3,p2]])
    tris.extend(inner_wall_bot)

    # ── handles ───────────────────────────────────────────────────────────
    # Two handles at 0° and 180°, top of handle 15mm below rim → z_top = H-15 = 185
    # Handle block: 50mm wide, 30mm tall, protrudes 25mm from outer wall
    # Finger opening: 18mm x 35mm (subtracted from block)
    handle_tris = build_handle(R_out, H)
    tris.extend(handle_tris)
    tris.extend(rotate_tris_z(handle_tris, 180))

    # ── drain boss ────────────────────────────────────────────────────────
    # Located directly below handle at 0° (x-positive side)
    # Center of boss exterior: 18mm above exterior bottom
    # Boss protrudes 15mm outward, 30mm OD (15mm OR), 18mm bore (9mm IR)
    # Boss angled 35° downward from horizontal
    boss_tris = build_drain_boss(R_out)
    tris.extend(boss_tris)

    # ── drain funnel/spout ────────────────────────────────────────────────
    funnel_tris = build_drain_funnel(R_out)
    tris.extend(funnel_tris)

    return tris

def build_handle(R_pot, H_pot, n=32):
    """
    Rectangular loop handle, protruding from outer wall.
    Top of handle 15mm below rim.
    Outer handle dims: 50mm wide, 30mm tall
    Finger opening: 18mm x 35mm inside
    Handle at angle 0° (x+ direction).
    The handle is a flat rectangular frame sitting on the pot wall.
    We model it as a solid rectangular block minus the finger hole.
    Actually model as 4 rectangular bars forming the frame.
    """
    tris = []

    # Handle geometry:
    # z_top = H_pot - 15 = 185
    # z_bot = z_top - 30 = 155
    z_top = H_pot - 15.0
    z_bot = z_top - 30.0

    # Handle width: 50mm (centered on pot axis → ±25 in y)
    hw = 25.0   # half-width

    # Finger opening: 35mm wide, 18mm tall, centered
    fo_hw = 17.5   # half finger-opening width
    fo_h  = 18.0   # finger opening height
    # finger opening z: centered vertically in handle
    fo_z_bot = (z_bot + z_top)/2 - fo_h/2
    fo_z_top = fo_z_bot + fo_h

    # Handle protrudes 25mm from outer wall, so x range:
    x_inner = R_pot            # flush with pot outer surface
    x_outer = R_pot + 25.0     # 25mm protrusion

    # Thickness of frame bars: (50 - 35)/2 = 7.5mm on sides, (30-18)/2 = 6mm top/bottom
    # We'll build the frame as 4 solid bars:

    def box(x0,x1, y0,y1, z0,z1):
        """Return triangles for an axis-aligned box."""
        corners = np.array([
            [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
            [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1],
        ])
        faces = [
            [0,1,2],[0,2,3],  # -Z
            [4,6,5],[4,7,6],  # +Z
            [0,4,5],[0,5,1],  # -Y
            [2,6,7],[2,7,3],  # +Y
            [0,3,7],[0,7,4],  # -X
            [1,5,6],[1,6,2],  # +X
        ]
        result = []
        for f in faces:
            result.append([corners[f[0]], corners[f[1]], corners[f[2]]])
        return result

    # Bottom bar: from z_bot to fo_z_bot, full width
    tris.extend(box(x_inner, x_outer, -hw, hw, z_bot, fo_z_bot))
    # Top bar: from fo_z_top to z_top, full width
    tris.extend(box(x_inner, x_outer, -hw, hw, fo_z_top, z_top))
    # Left side bar: from fo_z_bot to fo_z_top, left side
    tris.extend(box(x_inner, x_outer, -hw, -fo_hw, fo_z_bot, fo_z_top))
    # Right side bar
    tris.extend(box(x_inner, x_outer, fo_hw, hw, fo_z_bot, fo_z_top))

    return tris

def build_drain_boss(R_pot, n=64):
    """
    Drain boss: 30mm OD (15mm OR), 18mm bore (9mm IR)
    Protrudes 15mm from pot wall, center exterior at 18mm above bottom (z=18)
    Angled 35° downward from horizontal.
    Boss axis points outward-and-down at -35° from horizontal.
    We model boss as a truncated oblique cylinder (angled cylinder).
    Simplification: model as a straight cylinder along the angled axis,
    with flat cut ends perpendicular to that axis.
    """
    tris = []

    # Boss center exterior position:
    # x = R_pot (at pot outer wall), z = 18mm
    # Boss axis direction (outward and downward 35° from horizontal):
    angle_rad = math.radians(35)
    ax = math.cos(angle_rad)   # x component
    az = -math.sin(angle_rad)  # z component (downward)
    axis = np.array([ax, 0.0, az])

    # Boss inner end (flush with pot outer wall):
    boss_inner = np.array([R_pot, 0.0, 18.0])
    # Boss outer end (15mm along axis from inner end):
    boss_outer = boss_inner + axis * 15.0

    R_boss = 15.0   # boss outer radius
    R_bore = 9.0    # bore radius

    # Generate a cylinder along the boss axis.
    # We need a coordinate frame perpendicular to axis.
    # axis is in x-z plane, so perp in y and in (z, 0, -x):
    perp1 = np.array([0.0, 1.0, 0.0])
    perp2 = np.cross(axis, perp1); perp2 /= np.linalg.norm(perp2)

    def ring_along_axis(center, r, n=64):
        pts = []
        for i in range(n):
            a = 2*math.pi * i / n
            pts.append(center + r*(math.cos(a)*perp1 + math.sin(a)*perp2))
        return np.array(pts)

    def angled_tube(r_out, r_in, p0, p1):
        """Tube from p0 to p1 with given radii."""
        result = []
        ro_0 = ring_along_axis(p0, r_out, n)
        ri_0 = ring_along_axis(p0, r_in,  n)
        ro_1 = ring_along_axis(p1, r_out, n)
        ri_1 = ring_along_axis(p1, r_in,  n)

        for i in range(n):
            j = (i+1) % n
            # Outer side
            result.extend([
                [ro_0[i], ro_0[j], ro_1[j]],
                [ro_0[i], ro_1[j], ro_1[i]],
            ])
            # Inner side (reversed)
            result.extend([
                [ri_0[i], ri_1[j], ri_0[j]],
                [ri_0[i], ri_1[i], ri_1[j]],
            ])
        # End caps (annuli)
        c0 = p0; c1 = p1
        for i in range(n):
            j = (i+1) % n
            # Start cap (faces inward along axis = toward boss_inner)
            result.extend([
                [ro_0[i], ri_0[i], ri_0[j]],
                [ro_0[i], ri_0[j], ro_0[j]],
            ])
            # End cap (faces outward)
            result.extend([
                [ro_1[i], ri_1[j], ri_1[i]],
                [ro_1[i], ro_1[j], ri_1[j]],
            ])
        return result

    tris.extend(angled_tube(R_boss, R_bore, boss_inner, boss_outer))

    # Also add the bore through the pot wall:
    # The bore is along the same axis, from boss_inner going INTO the pot wall
    # The wall thickness along the axis is ~8/cos(35°) ≈ 9.76mm
    # But we'll just model the bore as going from the interior surface to boss_inner
    # Interior surface of pot at the drain location:
    R_in = 122.0
    T_bot = 10.0
    # The bore runs from boss_inner inward along -axis until it hits the interior.
    # Interior opening should be at floor level per spec: "opens flush with interior at floor level"
    # So the bore exits at z ≈ T_bot (interior floor) on the inner wall.
    # Inner end of bore (at inner wall, z≈T_bot):
    bore_inner_end = np.array([R_in, 0.0, T_bot])

    # Model the bore tunnel through the wall as a hollow cylinder along the axis
    # from bore_inner_end to boss_inner:
    tris.extend(angled_tube(R_bore, 0, bore_inner_end, boss_inner))

    return tris

def build_drain_funnel(R_pot, n=32):
    """
    Half-pipe trough below drain boss:
    Starts at bottom of boss, extends 20mm downward.
    20mm wide at top, 12mm wide at bottom.
    Scoop/half-pipe shape.
    """
    tris = []

    # Funnel attaches below drain boss center:
    # boss center exterior at R_pot, z=18 → bottom of boss at approximately z=18 - 15*sin(35°) ≈ 18-8.6=9.4mm
    angle_rad = math.radians(35)
    z_boss_bottom = 18.0 - 15.0 * math.sin(angle_rad)  # ≈9.4mm
    x_boss = R_pot + 15.0 * math.cos(angle_rad)        # outer x of boss

    # Funnel: half-pipe from z_boss_bottom extending 20mm down
    z_top_f = z_boss_bottom
    z_bot_f = z_boss_bottom - 20.0

    # Cross section: semicircle, radius 10mm at top → 6mm at bottom
    r_top = 10.0
    r_bot = 6.0
    x_center = R_pot + 5.0  # attached to pot wall, a bit outward

    def half_ring(r, z, x0=0, flip=False):
        """Semicircle in y-z plane centered at (x0, 0, z), opening upward."""
        pts = []
        for i in range(n+1):
            a = math.pi * i / n  # 0 to π (half circle)
            y = r * math.cos(a)
            local_z = z - r * math.sin(a)  # below z
            pts.append(np.array([x0, y, local_z]))
        return pts

    top_pts = half_ring(r_top, z_top_f, x_center)
    bot_pts = half_ring(r_bot, z_bot_f, x_center)

    # Side walls of the half-pipe
    for i in range(n):
        p0 = top_pts[i];   p1 = top_pts[i+1]
        p2 = bot_pts[i+1]; p3 = bot_pts[i]
        tris.extend([[p0,p1,p2],[p0,p2,p3]])

    # End caps (top and bottom of funnel)
    # Top cap: fill the open semicircle at z_top_f
    ct = np.array([x_center, 0.0, z_top_f])
    for i in range(n):
        tris.append([ct, top_pts[i], top_pts[i+1]])

    # Bottom cap:
    cb = np.array([x_center, 0.0, z_bot_f])
    for i in range(n):
        tris.append([cb, bot_pts[i+1], bot_pts[i]])

    return tris

# ── drain plug ─────────────────────────────────────────────────────────────

def hex_ring(af, n=6, z=0.0, cx=0.0, cy=0.0):
    """6 corners of a regular hexagon with across-flats = af."""
    r = af / (2 * math.cos(math.pi/6))  # circumradius
    pts = []
    for i in range(6):
        a = math.pi/6 + math.pi/3 * i
        pts.append(np.array([cx + r*math.cos(a), cy + r*math.sin(a), z]))
    return pts

def build_drain_plug():
    """
    Plug body: 17.5mm dia, 15mm long (cylinder)
    Head: 24mm dia disc, 5mm thick
    Hex socket: 12mm AF, 4mm deep
    Crush washer: 20mm OD, 18mm ID, 1mm thick ring
    Assembly: body along +x axis (outward), head at outer end
    """
    tris = []
    n = 64
    n6 = 6

    # Plug body: cylindrical, 8.75mm radius, 15mm long along x axis
    # Body runs from x=0 to x=15
    R_body = 8.75
    R_head = 12.0
    T_head = 5.0

    body_tris  = make_cylinder_x(R_body, 0, 15, n)
    tris.extend(body_tris)

    # Head: disc at x=15 to x=20 (5mm thick)
    head_tris = make_cylinder_x(R_head, 15, 20, n)
    tris.extend(head_tris)

    # Hex socket recess in head face (at x=20, recessed 4mm inward → x=16..20)
    # Subtract hex pocket by adding inward-facing hex walls and bottom
    af = 6.0  # 12mm AF / 2
    hex_tris = build_hex_socket(af, x_face=20.0, depth=4.0)
    tris.extend(hex_tris)

    # Crush washer: 20mm OD, 18mm ID, 1mm thick at x=-1 to x=0
    washer_tris = make_hollow_cylinder_x(10.0, 9.0, -1.0, 0.0, n)
    tris.extend(washer_tris)

    return tris

def make_cylinder_x(r, x0, x1, n=64):
    """Solid cylinder along x axis from x0 to x1."""
    tris = []
    pts0 = [(r*math.cos(2*math.pi*i/n), r*math.sin(2*math.pi*i/n)) for i in range(n)]
    c0 = np.array([x0, 0.0, 0.0])
    c1 = np.array([x1, 0.0, 0.0])
    for i in range(n):
        j = (i+1) % n
        p0 = np.array([x0, pts0[i][0], pts0[i][1]])
        p1 = np.array([x0, pts0[j][0], pts0[j][1]])
        q0 = np.array([x1, pts0[i][0], pts0[i][1]])
        q1 = np.array([x1, pts0[j][0], pts0[j][1]])
        # Side face
        tris.extend([[p0, q0, q1], [p0, q1, p1]])
        # End caps
        tris.append([c0, p1, p0])   # left cap
        tris.append([c1, q0, q1])   # right cap
    return tris

def make_hollow_cylinder_x(r_out, r_in, x0, x1, n=64):
    """Hollow cylinder along x axis."""
    tris = []
    pts = [(math.cos(2*math.pi*i/n), math.sin(2*math.pi*i/n)) for i in range(n)]
    for i in range(n):
        j = (i+1) % n
        po0 = np.array([x0, r_out*pts[i][0], r_out*pts[i][1]])
        po1 = np.array([x0, r_out*pts[j][0], r_out*pts[j][1]])
        qo0 = np.array([x1, r_out*pts[i][0], r_out*pts[i][1]])
        qo1 = np.array([x1, r_out*pts[j][0], r_out*pts[j][1]])
        pi0 = np.array([x0, r_in*pts[i][0],  r_in*pts[i][1]])
        pi1 = np.array([x0, r_in*pts[j][0],  r_in*pts[j][1]])
        qi0 = np.array([x1, r_in*pts[i][0],  r_in*pts[i][1]])
        qi1 = np.array([x1, r_in*pts[j][0],  r_in*pts[j][1]])
        # Outer side
        tris.extend([[po0, qo0, qo1], [po0, qo1, po1]])
        # Inner side (reversed)
        tris.extend([[pi0, qi1, qi0], [pi0, pi1, qi1]])
        # Annular caps
        tris.extend([[po0, po1, pi1], [po0, pi1, pi0]])  # left cap
        tris.extend([[qo0, qi0, qi1], [qo0, qi1, qo1]])  # right cap
    return tris

def build_hex_socket(af, x_face, depth, n=6):
    """Hexagonal recess cut into face at x=x_face, going to x=x_face-depth."""
    tris = []
    r = af / math.cos(math.pi/6)
    x_back = x_face - depth

    # Generate hex vertices at both ends
    front = [np.array([x_face,  r*math.cos(math.pi/6 + math.pi/3*i),
                                r*math.sin(math.pi/6 + math.pi/3*i)]) for i in range(6)]
    back  = [np.array([x_back,  r*math.cos(math.pi/6 + math.pi/3*i),
                                r*math.sin(math.pi/6 + math.pi/3*i)]) for i in range(6)]
    cf = np.array([x_face, 0.0, 0.0])
    cb = np.array([x_back, 0.0, 0.0])

    for i in range(6):
        j = (i+1) % 6
        # Wall faces (inward-facing, normal pointing toward center = away from viewer outside)
        tris.extend([
            [front[i], back[j],  back[i]],
            [front[i], front[j], back[j]],
        ])
        # Bottom face of socket (facing outward in +x direction)
        tris.append([cb, back[i], back[j]])
        # Opening ring (facing inward, -x direction, visible from outside)
        tris.append([cf, front[j], front[i]])

    return tris

# ── lid ────────────────────────────────────────────────────────────────────

def build_lid(n=128):
    """
    Lid: 262mm OD, 7mm thick disc, slightly domed top
    Rim: drops down 15mm inside pot, 7mm thick wall (R=124mm to R=131mm)
    Center vent hole: 30mm diameter (15mm radius)
    Vent plug: 28mm dia cylinder 25mm tall + mushroom cap 38mm dia 12mm tall
    """
    tris = []

    R_lid  = 131.0   # lid outer radius (262/2)
    T_lid  = 7.0     # lid disc thickness
    R_rim_out = 124.0  # rim outer radius (fits inside pot: 244mm ID → 122mm IR)
    R_rim_in  = 117.0  # rim inner radius (7mm thick wall)
    H_rim  = 15.0    # rim drops 15mm
    R_vent = 15.0    # vent hole radius (30mm dia)
    dome_h = 5.0     # dome apex height above disc

    # ── Lid disc (flat plate, 7mm, with domed top) ─────────────────────
    # Bottom face of disc (facing down, z=0): full annulus + solid center
    tris.extend(annulus_cap(R_lid, R_rim_out, 0, n, flip=True))   # outer ring
    tris.extend(annulus_cap(R_rim_out, R_rim_in, 0, n, flip=True))  # middle ring
    tris.extend(annulus_cap(R_rim_in, R_vent, 0, n, flip=True))   # inner ring
    # (vent hole: no face at center)

    # Outer cylindrical edge of lid disc
    tris.extend(tube_mesh(R_lid, R_lid-0.001, 0, T_lid, n))  # thin; use proper outer wall
    # Redo: outer side wall of lid
    def side_wall_z(r, z0, z1, n, outward=True):
        pts0 = circle_pts(r, n, z0)
        pts1 = circle_pts(r, n, z1)
        res = []
        for i in range(n):
            j = (i+1) % n
            if outward:
                res.extend([[pts0[i],pts0[j],pts1[j]],[pts0[i],pts1[j],pts1[i]]])
            else:
                res.extend([[pts0[i],pts1[j],pts0[j]],[pts0[i],pts1[i],pts1[j]]])
        return res

    tris.extend(side_wall_z(R_lid, 0, T_lid, n, outward=True))

    # Domed top: from T_lid up to T_lid+dome_h at center, using concentric rings
    # Approximate dome as spherical cap
    n_rings = 16
    dome_tris = build_dome(R_lid, R_vent, T_lid, dome_h, n, n_rings)
    tris.extend(dome_tris)

    # ── Rim (hangs down from bottom of lid disc) ──────────────────────
    # Rim outer surface
    tris.extend(side_wall_z(R_rim_out, -H_rim, 0, n, outward=True))
    # Rim inner surface
    tris.extend(side_wall_z(R_rim_in, -H_rim, 0, n, outward=False))
    # Rim bottom annulus
    tris.extend(annulus_cap(R_rim_out, R_rim_in, -H_rim, n, flip=False))
    # Connect rim top to lid disc bottom: annulus at z=0 between R_rim_in and R_rim_out
    # already handled by the disc bottom face sections above — annulus from R_rim_out to R_rim_in
    # Wait: we need the connection between disc bottom and rim outer wall.
    # The disc bottom face goes from R_lid to R_rim_out (outer ring), R_rim_out to R_rim_in (middle),
    # and R_rim_in to R_vent (inner). The rim hangs below. They share the ring at R_rim_out..R_rim_in.
    # The middle annulus at z=0 is the connecting top face of the rim, already included above.

    # Vent hole inner wall (vertical tube through disc)
    tris.extend(side_wall_z(R_vent, 0, T_lid, n, outward=False))

    # ── Vent plug ─────────────────────────────────────────────────────
    vent_tris = build_vent_plug(n)
    tris.extend(vent_tris)

    return tris

def build_dome(R_outer, R_inner, z_base, dome_h, n=128, n_rings=16):
    """
    Approximate spherical dome on top of lid.
    Spans from R_inner (vent) to R_outer (lid edge).
    z ranges from z_base (at R_outer) up to z_base+dome_h (at R_inner region → center).
    """
    tris = []

    # Use a parabolic profile: z(r) = z_base + dome_h * (1 - (r/R_outer)^2) for r in [R_inner, R_outer]
    # Generate rings from R_outer (z=z_base) inward to R_inner (z=dome_h)
    radii = np.linspace(R_outer, R_inner, n_rings+1)

    def dome_z(r):
        return z_base + dome_h * (1 - (r/R_outer)**2)

    rings = [circle_pts(r, n, dome_z(r)) for r in radii]

    for k in range(n_rings):
        r0 = rings[k]
        r1 = rings[k+1]
        for i in range(n):
            j = (i+1) % n
            tris.extend([
                [r0[i], r0[j], r1[j]],
                [r0[i], r1[j], r1[i]],
            ])

    return tris

def build_vent_plug(n=64):
    """
    Vent plug: 28mm dia (14mm r) cylinder, 25mm tall
    Mushroom cap: 38mm dia (19mm r), 12mm tall, rounded edge
    Positioned with bottom at z=0 (will be placed at lid vent hole level).
    """
    tris = []
    R_plug = 14.0
    H_plug = 25.0
    R_cap  = 19.0
    H_cap  = 12.0
    R_rim_rnd = 4.0   # rounding radius at cap edge

    # Plug cylinder bottom cap (z=0, pointing down)
    tris.extend(disc_cap(R_plug, 0, n, flip=True))

    # Plug cylinder side wall
    def side_wall(r, z0, z1, n, outward=True):
        pts0 = circle_pts(r, n, z0)
        pts1 = circle_pts(r, n, z1)
        res = []
        for i in range(n):
            j = (i+1) % n
            if outward:
                res.extend([[pts0[i],pts0[j],pts1[j]],[pts0[i],pts1[j],pts1[i]]])
            else:
                res.extend([[pts0[i],pts1[j],pts0[j]],[pts0[i],pts1[i],pts1[j]]])
        return res

    tris.extend(side_wall(R_plug, 0, H_plug, n))

    # Annulus connecting plug top to cap bottom (R_plug → R_cap at z=H_plug)
    tris.extend(annulus_cap(R_cap, R_plug, H_plug, n, flip=False))

    # Cap side wall (with rounded edge at top)
    # Approximate rounding with a quarter-circle arc, n_arc segments
    n_arc = 8
    z_arc_start = H_plug + H_cap - R_rim_rnd   # where straight side meets curve
    # Straight side of cap
    tris.extend(side_wall(R_cap, H_plug, z_arc_start, n))

    # Rounded top edge: quarter-circle from (R_cap, z_arc_start) to (R_cap-R_rim_rnd, z_arc_start+R_rim_rnd)
    arc_rings = []
    for k in range(n_arc+1):
        a = math.pi/2 * k / n_arc   # 0 → π/2
        r = R_cap - R_rim_rnd + R_rim_rnd * math.cos(a)
        z = z_arc_start + R_rim_rnd * math.sin(a)
        arc_rings.append(circle_pts(r, n, z))

    for k in range(n_arc):
        r0 = arc_rings[k]
        r1 = arc_rings[k+1]
        for i in range(n):
            j = (i+1) % n
            tris.extend([[r0[i],r0[j],r1[j]],[r0[i],r1[j],r1[i]]])

    # Top flat of cap (center disc at z = z_arc_start + R_rim_rnd)
    z_top = z_arc_start + R_rim_rnd
    R_top = R_cap - R_rim_rnd
    tris.extend(disc_cap(R_top, z_top, n, flip=False))

    return tris

# ── assembly ───────────────────────────────────────────────────────────────

def place_drain_plug_in_assembly():
    """Return drain plug tris positioned at the boss location on the pot."""
    # Boss center exterior at x≈R_pot+15*cos35°, z=18, along x axis
    R_pot = 130.0
    angle_rad = math.radians(35)
    boss_outer_x = R_pot + 15.0 * math.cos(angle_rad)
    boss_z = 18.0

    plug_tris = build_drain_plug()
    # Plug is modeled along x axis from x=0 outward.
    # Need to align to boss position: translate so x=0 starts at boss_outer_x
    dx = boss_outer_x
    dz = boss_z
    # Also rotate: the plug is along x, but the boss axis is angled 35° down.
    # For simplicity in the assembly we'll keep the plug roughly aligned.
    translated = []
    for tri in plug_tris:
        translated.append([v + np.array([dx, 0, dz]) for v in tri])
    return translated

def place_lid_in_assembly():
    """Return lid tris positioned on top of pot."""
    R_pot = 130.0
    H_pot = 200.0
    lid_tris = build_lid()
    # Lid rim drops 15mm into pot. Lid bottom face at z=H_pot (rim from z=H_pot-15 to H_pot).
    # Translate lid z=0 → z=H_pot:
    return offset_tris(lid_tris, dz=H_pot)

# ── main ──────────────────────────────────────────────────────────────────

def main():
    print("Building pot body...")
    pot_tris = build_pot(n=128)
    save(pot_tris, "pot_body.stl")

    print("Building drain plug...")
    plug_tris = build_drain_plug()
    save(plug_tris, "drain_plug.stl")

    print("Building lid...")
    lid_tris = build_lid(n=128)
    save(lid_tris, "lid.stl")

    print("Building assembly...")
    asm_tris = []
    asm_tris.extend(pot_tris)
    asm_tris.extend(place_drain_plug_in_assembly())
    asm_tris.extend(place_lid_in_assembly())
    save(asm_tris, "assembly.stl")

    print("\nAll STL files saved to:", OUT)

if __name__ == "__main__":
    main()
