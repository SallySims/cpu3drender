"""Numba kernels: tile binning (group-by-tile) and tile-parallel rasterisation."""
import math

import numpy as np
from numba import njit, prange

DEPTH_CLEAR = 1e30  # finite on purpose: fastmath assumes no infinities


@njit(cache=True)
def bin_triangles(X, Y, tile, tiles_x, tiles_y):
    """Counting-sort triangles into screen tiles (CSR layout).

    Returns (offsets, tri_ids): triangles for tile t are
    tri_ids[offsets[t]:offsets[t + 1]].
    """
    K = X.shape[0]
    n_tiles = tiles_x * tiles_y
    trange = np.empty((K, 4), np.int32)
    counts = np.zeros(n_tiles + 1, np.int64)

    for k in range(K):
        minx = min(X[k, 0], X[k, 1], X[k, 2])
        maxx = max(X[k, 0], X[k, 1], X[k, 2])
        miny = min(Y[k, 0], Y[k, 1], Y[k, 2])
        maxy = max(Y[k, 0], Y[k, 1], Y[k, 2])
        tx0 = max(int(math.floor(minx / tile)), 0)
        tx1 = min(int(math.floor(maxx / tile)), tiles_x - 1)
        ty0 = max(int(math.floor(miny / tile)), 0)
        ty1 = min(int(math.floor(maxy / tile)), tiles_y - 1)
        trange[k, 0], trange[k, 1], trange[k, 2], trange[k, 3] = tx0, tx1, ty0, ty1
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                counts[ty * tiles_x + tx + 1] += 1

    offsets = np.cumsum(counts)
    cursor = offsets[:-1].copy()
    tri_ids = np.empty(offsets[-1], np.int32)
    for k in range(K):
        for ty in range(trange[k, 2], trange[k, 3] + 1):
            for tx in range(trange[k, 0], trange[k, 1] + 1):
                t = ty * tiles_x + tx
                tri_ids[cursor[t]] = k
                cursor[t] += 1
    return offsets, tri_ids


@njit(parallel=True, fastmath=True, cache=True)
def rasterize(X, Y, Z, col, offsets, tri_ids, tiles_x, tiles_y, tile,
              color_buf, depth_buf, bg_r, bg_g, bg_b):
    """One CPU thread per tile. Tiles never overlap, so no locking is needed.

    All triangles passed in are front-facing, which means the signed area is
    negative (screen y points down) and 'inside' means all edge values <= 0.
    """
    H = depth_buf.shape[0]
    W = depth_buf.shape[1]
    n_tiles = tiles_x * tiles_y

    for t in prange(n_tiles):
        ty = t // tiles_x
        tx = t - ty * tiles_x
        px0 = tx * tile
        py0 = ty * tile
        px1 = min(px0 + tile, W)
        py1 = min(py0 + tile, H)

        for y in range(py0, py1):
            for x in range(px0, px1):
                depth_buf[y, x] = DEPTH_CLEAR
                color_buf[y, x, 0] = bg_r
                color_buf[y, x, 1] = bg_g
                color_buf[y, x, 2] = bg_b

        for k in range(offsets[t], offsets[t + 1]):
            i = tri_ids[k]
            # float64 here: triangles clipped at the near plane can reach
            # coordinates of 1e6 pixels, where float32 edge functions break down.
            x0, y0, z0 = np.float64(X[i, 0]), np.float64(Y[i, 0]), np.float64(Z[i, 0])
            x1, y1, z1 = np.float64(X[i, 1]), np.float64(Y[i, 1]), np.float64(Z[i, 1])
            x2, y2, z2 = np.float64(X[i, 2]), np.float64(Y[i, 2]), np.float64(Z[i, 2])

            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            inv_area = 1.0 / area

            # Edge functions as w = A*px + B*py + C
            A0 = -(y2 - y1)
            B0 = x2 - x1
            C0 = (y2 - y1) * x1 - (x2 - x1) * y1
            A1 = -(y0 - y2)
            B1 = x0 - x2
            C1 = (y0 - y2) * x2 - (x0 - x2) * y2
            A2 = -(y1 - y0)
            B2 = x1 - x0
            C2 = (y1 - y0) * x0 - (x1 - x0) * y0

            minx = max(px0, int(math.floor(min(x0, x1, x2))))
            maxx = min(px1 - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(py0, int(math.floor(min(y0, y1, y2))))
            maxy = min(py1 - 1, int(math.ceil(max(y0, y1, y2))))

            r = col[i, 0]
            g = col[i, 1]
            b = col[i, 2]

            for y in range(miny, maxy + 1):
                py = y + 0.5
                for x in range(minx, maxx + 1):
                    pxc = x + 0.5
                    w0 = A0 * pxc + B0 * py + C0
                    w1 = A1 * pxc + B1 * py + C1
                    w2 = A2 * pxc + B2 * py + C2
                    if w0 <= 0.0 and w1 <= 0.0 and w2 <= 0.0:
                        z = (w0 * z0 + w1 * z1 + w2 * z2) * inv_area
                        if z < depth_buf[y, x]:
                            depth_buf[y, x] = z
                            color_buf[y, x, 0] = r
                            color_buf[y, x, 1] = g
                            color_buf[y, x, 2] = b


@njit(parallel=True, fastmath=True, cache=True)
def cull_mask(sx, sy, faces, vert_ok, width, height):
    """Fused cull: one pass over the face table, parallel across faces.

    Returns int8 codes: 0 = culled, 1 = keep, 2 = straddles the near plane
    (some vertices in front, some behind: handed to clip_near).
    """
    M = faces.shape[0]
    code = np.zeros(M, np.int8)
    for m in prange(M):
        a, b, c = faces[m, 0], faces[m, 1], faces[m, 2]
        n_ok = int(vert_ok[a]) + int(vert_ok[b]) + int(vert_ok[c])
        if n_ok == 0:
            continue
        if n_ok < 3:
            code[m] = 2
            continue
        x0, y0 = sx[a], sy[a]
        x1, y1 = sx[b], sy[b]
        x2, y2 = sx[c], sy[c]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if area >= -1e-4:
            continue
        if max(x0, x1, x2) <= 0 or min(x0, x1, x2) >= width:
            continue
        if max(y0, y1, y2) <= 0 or min(y0, y1, y2) >= height:
            continue
        code[m] = 1
    return code


@njit(cache=True)
def clip_near(clip, faces, pidx, near, width, height):
    """Clip triangles that cross the near plane (w = near), then project them.

    Sutherland-Hodgman against one plane turns a triangle into 0, 1 or 2 triangles.
    Winding is preserved, so the usual back-face test still works.
    Returns (face_id, X, Y, Z, IW, B) for the surviving front-facing triangles, where
    IW holds 1/w per vertex and B[k, j, :] gives vertex j of clipped triangle k in
    barycentric coordinates of the ORIGINAL triangle (so attributes can be interpolated).
    """
    P = pidx.shape[0]
    out_face = np.empty(2 * P, np.int32)
    OX = np.empty((2 * P, 3), np.float32)
    OY = np.empty((2 * P, 3), np.float32)
    OZ = np.empty((2 * P, 3), np.float32)
    OW = np.empty((2 * P, 3), np.float32)
    OB = np.zeros((2 * P, 3, 3), np.float32)
    poly = np.empty((4, 4), np.float64)
    pb = np.zeros((4, 3), np.float64)
    sx = np.empty(4, np.float64)
    sy = np.empty(4, np.float64)
    sz = np.empty(4, np.float64)
    iw = np.empty(4, np.float64)
    n_out = 0
    for p in range(P):
        m = pidx[p]
        cnt = 0
        for e in range(3):
            a = faces[m, e]
            b = faces[m, (e + 1) % 3]
            wa = np.float64(clip[a, 3])
            wb = np.float64(clip[b, 3])
            ina = wa > near
            inb = wb > near
            if ina:
                for c in range(4):
                    poly[cnt, c] = clip[a, c]
                for c in range(3):
                    pb[cnt, c] = 0.0
                pb[cnt, e] = 1.0
                cnt += 1
            if ina != inb:
                t = (near - wa) / (wb - wa)
                for c in range(4):
                    poly[cnt, c] = clip[a, c] + t * (np.float64(clip[b, c]) - clip[a, c])
                for c in range(3):
                    pb[cnt, c] = 0.0
                pb[cnt, e] = 1.0 - t
                pb[cnt, (e + 1) % 3] = t
                cnt += 1
        if cnt < 3:
            continue
        for i in range(cnt):
            iw[i] = 1.0 / poly[i, 3]
            sx[i] = (poly[i, 0] * iw[i] * 0.5 + 0.5) * width
            sy[i] = (0.5 - poly[i, 1] * iw[i] * 0.5) * height
            sz[i] = poly[i, 2] * iw[i]
        for k in range(1, cnt - 1):
            x0, y0 = sx[0], sy[0]
            x1, y1 = sx[k], sy[k]
            x2, y2 = sx[k + 1], sy[k + 1]
            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            if area >= -1e-4:
                continue
            if max(x0, x1, x2) <= 0 or min(x0, x1, x2) >= width:
                continue
            if max(y0, y1, y2) <= 0 or min(y0, y1, y2) >= height:
                continue
            out_face[n_out] = m
            OX[n_out, 0], OX[n_out, 1], OX[n_out, 2] = x0, x1, x2
            OY[n_out, 0], OY[n_out, 1], OY[n_out, 2] = y0, y1, y2
            OZ[n_out, 0], OZ[n_out, 1], OZ[n_out, 2] = sz[0], sz[k], sz[k + 1]
            OW[n_out, 0], OW[n_out, 1], OW[n_out, 2] = iw[0], iw[k], iw[k + 1]
            for c in range(3):
                OB[n_out, 0, c] = pb[0, c]
                OB[n_out, 1, c] = pb[k, c]
                OB[n_out, 2, c] = pb[k + 1, c]
            n_out += 1
    return out_face[:n_out], OX[:n_out], OY[:n_out], OZ[:n_out], OW[:n_out], OB[:n_out]



@njit(parallel=True, fastmath=True, cache=True)
def rasterize_vis(X, Y, Z, IW, offsets, tri_ids, tiles_x, tiles_y, tile,
                  vis, vb1, vb2, depth_buf):
    """Visibility pass: for every pixel remember WHICH triangle is in front and where in it.

    vis[y, x] = triangle index + 1 (0 = nothing); vb1/vb2 = perspective-correct barycentric
    weights of the triangle's 2nd and 3rd vertex (the 1st is 1 - vb1 - vb2).
    """
    H = depth_buf.shape[0]
    W = depth_buf.shape[1]
    n_tiles = tiles_x * tiles_y
    for t in prange(n_tiles):
        ty = t // tiles_x
        tx = t - ty * tiles_x
        px0 = tx * tile
        py0 = ty * tile
        px1 = min(px0 + tile, W)
        py1 = min(py0 + tile, H)
        for y in range(py0, py1):
            for x in range(px0, px1):
                depth_buf[y, x] = DEPTH_CLEAR
                vis[y, x] = 0
        for k in range(offsets[t], offsets[t + 1]):
            i = tri_ids[k]
            x0, y0, z0 = np.float64(X[i, 0]), np.float64(Y[i, 0]), np.float64(Z[i, 0])
            x1, y1, z1 = np.float64(X[i, 1]), np.float64(Y[i, 1]), np.float64(Z[i, 1])
            x2, y2, z2 = np.float64(X[i, 2]), np.float64(Y[i, 2]), np.float64(Z[i, 2])
            iw0, iw1, iw2 = np.float64(IW[i, 0]), np.float64(IW[i, 1]), np.float64(IW[i, 2])
            area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
            inv_area = 1.0 / area
            A0 = -(y2 - y1)
            B0 = x2 - x1
            C0 = (y2 - y1) * x1 - (x2 - x1) * y1
            A1 = -(y0 - y2)
            B1 = x0 - x2
            C1 = (y0 - y2) * x2 - (x0 - x2) * y2
            A2 = -(y1 - y0)
            B2 = x1 - x0
            C2 = (y1 - y0) * x0 - (x1 - x0) * y0
            minx = max(px0, int(math.floor(min(x0, x1, x2))))
            maxx = min(px1 - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(py0, int(math.floor(min(y0, y1, y2))))
            maxy = min(py1 - 1, int(math.ceil(max(y0, y1, y2))))
            for y in range(miny, maxy + 1):
                py = y + 0.5
                for x in range(minx, maxx + 1):
                    pxc = x + 0.5
                    w0 = A0 * pxc + B0 * py + C0
                    w1 = A1 * pxc + B1 * py + C1
                    w2 = A2 * pxc + B2 * py + C2
                    if w0 <= 0.0 and w1 <= 0.0 and w2 <= 0.0:
                        z = (w0 * z0 + w1 * z1 + w2 * z2) * inv_area
                        if z < depth_buf[y, x]:
                            depth_buf[y, x] = z
                            q0 = w0 * inv_area * iw0
                            q1 = w1 * inv_area * iw1
                            q2 = w2 * inv_area * iw2
                            inv_s = 1.0 / (q0 + q1 + q2)
                            vis[y, x] = i + 1
                            vb1[y, x] = q1 * inv_s
                            vb2[y, x] = q2 * inv_s


@njit(fastmath=True, inline="always")
def _shadow_lit(px, py, pz, sdepth, sm, bias):
    """Fraction of a 3x3 neighbourhood of the shadow map in which the point is lit."""
    S = sdepth.shape[0]
    x = sm[0, 0] * px + sm[0, 1] * py + sm[0, 2] * pz + sm[0, 3]
    y = sm[1, 0] * px + sm[1, 1] * py + sm[1, 2] * pz + sm[1, 3]
    z = sm[2, 0] * px + sm[2, 1] * py + sm[2, 2] * pz + sm[2, 3]
    ix = int((x * 0.5 + 0.5) * S)
    iy = int((0.5 - y * 0.5) * S)
    if ix < 1 or iy < 1 or ix >= S - 1 or iy >= S - 1:
        return 1.0
    lit = 0.0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if z - bias <= sdepth[iy + dy, ix + dx]:
                lit += 1.0
    return lit / 9.0


@njit(parallel=True, fastmath=True, cache=True)
def shade(vis, vb1, vb2, n_main, fid, bmap,
          faces, P, VN, FN, smooth, col, emis, spec, tex_id, uv, textures,
          l_kind, l_vec, l_col, ambient, cam, fog_col, fog_dens, exposure, bg,
          sh_on, sdepth, sm, sbias, soff, out):
    """Shading pass: for every pixel, interpolate the triangle's data and light it."""
    H = vis.shape[0]
    W = vis.shape[1]
    L = l_kind.shape[0]
    TS = textures.shape[1]
    for y in prange(H):
        for x in range(W):
            k1 = vis[y, x]
            if k1 == 0:
                out[y, x, 0] = bg[0]
                out[y, x, 1] = bg[1]
                out[y, x, 2] = bg[2]
                continue
            k = k1 - 1
            b1 = np.float64(vb1[y, x])
            b2 = np.float64(vb2[y, x])
            b0 = 1.0 - b1 - b2
            if k >= n_main:                      # triangle was clipped at the near plane: remap
                kc = k - n_main
                o0 = b0 * bmap[kc, 0, 0] + b1 * bmap[kc, 1, 0] + b2 * bmap[kc, 2, 0]
                o1 = b0 * bmap[kc, 0, 1] + b1 * bmap[kc, 1, 1] + b2 * bmap[kc, 2, 1]
                o2 = b0 * bmap[kc, 0, 2] + b1 * bmap[kc, 1, 2] + b2 * bmap[kc, 2, 2]
                b0 = o0
                b1 = o1
                b2 = o2
            f = fid[k]
            a = faces[f, 0]
            b = faces[f, 1]
            c = faces[f, 2]
            px = b0 * P[a, 0] + b1 * P[b, 0] + b2 * P[c, 0]
            py = b0 * P[a, 1] + b1 * P[b, 1] + b2 * P[c, 1]
            pz = b0 * P[a, 2] + b1 * P[b, 2] + b2 * P[c, 2]
            if smooth[f]:
                nx = b0 * VN[a, 0] + b1 * VN[b, 0] + b2 * VN[c, 0]
                ny = b0 * VN[a, 1] + b1 * VN[b, 1] + b2 * VN[c, 1]
                nz = b0 * VN[a, 2] + b1 * VN[b, 2] + b2 * VN[c, 2]
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                if nl > 1e-9:
                    nx /= nl
                    ny /= nl
                    nz /= nl
                else:
                    nx = FN[f, 0]
                    ny = FN[f, 1]
                    nz = FN[f, 2]
            else:
                nx = FN[f, 0]
                ny = FN[f, 1]
                nz = FN[f, 2]
            r = np.float64(col[f, 0])
            g = np.float64(col[f, 1])
            bl = np.float64(col[f, 2])
            t = tex_id[f]
            if t >= 0:
                u = b0 * uv[f, 0, 0] + b1 * uv[f, 1, 0] + b2 * uv[f, 2, 0]
                v = b0 * uv[f, 0, 1] + b1 * uv[f, 1, 1] + b2 * uv[f, 2, 1]
                u = u - math.floor(u)
                v = v - math.floor(v)
                tx = min(int(u * TS), TS - 1)
                ty = min(int((1.0 - v) * TS), TS - 1)
                r = textures[t, ty, tx, 0] / 255.0
                g = textures[t, ty, tx, 1] / 255.0
                bl = textures[t, ty, tx, 2] / 255.0
            vx = cam[0] - px
            vy = cam[1] - py
            vz = cam[2] - pz
            vl = math.sqrt(vx * vx + vy * vy + vz * vz)
            dist = vl
            vl = max(vl, 1e-9)
            vx /= vl
            vy /= vl
            vz /= vl
            dr = 0.0
            dg = 0.0
            db = 0.0
            sr = 0.0
            sg = 0.0
            sb = 0.0
            shin = np.float64(spec[f, 0])
            for li in range(L):
                att = 1.0
                if l_kind[li] == 0:
                    lx = np.float64(l_vec[li, 0])
                    ly = np.float64(l_vec[li, 1])
                    lz = np.float64(l_vec[li, 2])
                else:
                    lx = l_vec[li, 0] - px
                    ly = l_vec[li, 1] - py
                    lz = l_vec[li, 2] - pz
                    d2 = lx * lx + ly * ly + lz * lz
                    dl = math.sqrt(d2)
                    lx /= max(dl, 1e-9)
                    ly /= max(dl, 1e-9)
                    lz /= max(dl, 1e-9)
                    att = 1.0 / max(d2, 0.04)
                ndl = nx * lx + ny * ly + nz * lz
                if ndl <= 0.0:
                    continue
                lit = 1.0
                if li == 0 and sh_on:
                    lit = _shadow_lit(px + nx * soff, py + ny * soff, pz + nz * soff, sdepth, sm, sbias)
                    if lit <= 0.0:
                        continue
                w = ndl * att * lit
                dr += l_col[li, 0] * w
                dg += l_col[li, 1] * w
                db += l_col[li, 2] * w
                hx = lx + vx
                hy = ly + vy
                hz = lz + vz
                hl = max(math.sqrt(hx * hx + hy * hy + hz * hz), 1e-9)
                ndh = (nx * hx + ny * hy + nz * hz) / hl
                if ndh > 0.0:
                    sp = (ndh ** shin) * att * lit
                    sr += l_col[li, 0] * sp
                    sg += l_col[li, 1] * sp
                    sb += l_col[li, 2] * sp
            metal = np.float64(spec[f, 2])
            kd = 1.0 - metal
            ks = np.float64(spec[f, 1])
            R = (r * (ambient[0] + dr * kd) + ks * sr * (1.0 + metal * (r - 1.0))) * exposure + emis[f, 0]
            G = (g * (ambient[1] + dg * kd) + ks * sg * (1.0 + metal * (g - 1.0))) * exposure + emis[f, 1]
            B = (bl * (ambient[2] + db * kd) + ks * sb * (1.0 + metal * (bl - 1.0))) * exposure + emis[f, 2]
            if fog_dens > 0.0:
                ff = 1.0 - math.exp(-fog_dens * dist)
                R = R * (1.0 - ff) + fog_col[0] * ff
                G = G * (1.0 - ff) + fog_col[1] * ff
                B = B * (1.0 - ff) + fog_col[2] * ff
            out[y, x, 0] = min(max(R, 0.0), 1.0) * 255.0
            out[y, x, 1] = min(max(G, 0.0), 1.0) * 255.0
            out[y, x, 2] = min(max(B, 0.0), 1.0) * 255.0
