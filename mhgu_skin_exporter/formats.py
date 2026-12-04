# SPDX-License-Identifier: GPL-3.0-or-later
"""MT Framework file formats as MHGU (Switch, v1.4) uses them, only what a skin needs.

  ARC v0x11   archive: 'ARC\\0', u16 version, u16 count, u32 0, count x 0x50 entries {char path[64], u32 type,
              u32 compressed size, u32 size | 2 << 29, u32 offset}, zlib streams from offset 0x8000
  MOD v0xD4   model (rModel). Layout as in RevilLib (github.com/PredatorCZ/RevilLib) and the MH4U port's
              tools/mod.py / mod4u2gu.py (github.com/Scrimas/MH4U-port-to-MHGU), checked against game files
  MRL v0x22   material list: game armor materials are copied and their texture slots repointed
  TEX v0xA0   texture: BC1 / BC3, Tegra X1 block-linear layout, full mip chain
Game data never ships with this add-on: bones, materials and the helm's hair table come from the player's own
copy of the game (its RomFS) at export time.
"""
import struct
import zlib

import numpy as np

T_TEX, T_MRL, T_MOD, T_XFS = 0x241F5DEB, 0x2749C8A8, 0x58A15856, 0x66C89ED2

# ---------------------------------------------------------------------------------------------- ARC


def arc_read(d):
    """-> [(path, type hash, data)]"""
    magic, ver, n = struct.unpack_from('<4sHH', d, 0)
    if magic != b'ARC\0':
        raise ValueError('not an ARC file')
    out = []
    for i in range(n):
        name, th, cs, ds, off = struct.unpack_from('<64s4I', d, 0xC + 0x50 * i)
        raw = d[off:off + cs]
        size = ds & 0x1FFFFFFF
        data = zlib.decompress(raw) if (cs != size or raw[:1] == b'\x78') else raw
        out.append((name.split(b'\0')[0].decode('ascii'), th, data))
    return out


def arc_build(entries):
    n = len(entries)
    hdr = 0xC + 0x50 * n
    start = (hdr + 0x7FFF) // 0x8000 * 0x8000
    table, blobs, off = bytearray(), bytearray(), start
    for path, th, data in entries:
        name = path.encode('ascii')
        if len(name) >= 64:
            raise ValueError('archive path too long: %s' % path)
        z = zlib.compress(data, 9)
        table += struct.pack('<64s4I', name, th, len(z), len(data) | (2 << 29), off)
        blobs += z
        off += len(z)
    out = struct.pack('<4sHHI', b'ARC\0', 0x11, n, 0) + table
    return bytes(out) + b'\0' * (start - len(out)) + bytes(blobs)

# ---------------------------------------------------------------------------------------------- MOD


VERTEX_FMT, VERTEX_STRIDE = 0x14D40022, 28      # "P3s_W1s_N4c_T4c_B4c_U2h_W2h": 4 weights, tangent


def mod_parse(d):
    magic, ver, nb, nm, nmat, nv, ni, ne = struct.unpack_from('<4shHHHIII', d, 0)
    if magic != b'MOD\0' or (ver & 0xFFFF) != 0xD4:
        raise ValueError('not an MHGU model')
    vb_size, _, ngroups, ob, og, omat, omesh, ovb, oib, _ = struct.unpack_from('<10I', d, 0x18)
    m = dict(bones=nb, meshes=nm, ob=ob, omesh=omesh, ovb=ovb, oib=oib, indices=ni)
    m['aabb'] = struct.unpack_from('<8f', d, 0x50)
    bl = []
    for i in range(nb):
        idx, par, mir, _, fur, pd, x, y, z = struct.unpack_from('<4B5f', d, ob + 24 * i)
        bl.append(dict(index=idx, parent=par, pos=(x, y, z)))
    m['bone_list'] = bl
    p = ob + 24 * nb
    m['bone_records'] = d[ob:p]
    m['local'] = d[p:p + 64 * nb]
    p += 64 * nb
    m['invbind'] = [struct.unpack_from('<16f', d, p + 64 * i) for i in range(nb)]
    p += 64 * nb
    m['remap'] = d[p:p + 256] if nb else b''
    meshes = []
    for i in range(nm):
        f = struct.unpack_from('<HHIIIIIIIIBBHHHI', d, omesh + 48 * i)
        meshes.append(dict(drawMode=f[0], numVertices=f[1], vertexStart=f[4], streamOff=f[5], fmt=f[6],
                           indexStart=f[7], numIndices=f[8]))
    m['mesh_list'] = meshes
    m['ib'] = d[oib:oib + 2 * ni]
    m['data'] = d
    return m


def bone_world(m):
    """bone id -> world position. Player bones have no rotations, so positions just add up."""
    bl, out = m['bone_list'], {}
    for b in bl:
        p, j = np.array(b['pos'], np.float64), b['parent']
        while j != 255:
            p = p + np.array(bl[j]['pos'])
            j = bl[j]['parent']
        out[b['index']] = p
    return out


def strip_triangles(ib, start, count):
    idx = struct.unpack_from('<%dH' % count, ib, 2 * start)
    out, strip = [], []
    for v in idx + (0xFFFF,):
        if v != 0xFFFF:
            strip.append(v)
            continue
        for i in range(len(strip) - 2):
            a, b, c = strip[i:i + 3]
            if a == b or b == c or a == c:
                continue
            out.append((a, b, c) if i % 2 == 0 else (b, a, c))
        strip = []
    return out


def mod_mesh_arrays(m):
    """positions (model units) and triangles of a game model's main skinned meshes (for previews)."""
    d = m['data']
    L = m['invbind'][0][0]
    mn = np.array(m['aabb'][:3])
    P, T = [], []
    for x in m['mesh_list']:
        if x['fmt'] != VERTEX_FMT or x['drawMode'] != 0xEFFF:
            continue
        base = m['ovb'] + x['streamOff']
        v = np.frombuffer(d[base:base + VERTEX_STRIDE * (x['vertexStart'] + x['numVertices'])], np.uint8)
        v = v.reshape(-1, VERTEX_STRIDE)
        p = v[:, 0:6].copy().view('<i2').reshape(-1, 3) / 32767.0 * L + mn
        off = sum(len(q) for q in P)
        P.append(p)
        T += [(a + off, b + off, c + off) for a, b, c in strip_triangles(m['ib'], x['indexStart'], x['numIndices'])]
    return np.concatenate(P), np.array(T, np.int64)


def encode_vertices(p01, nrm, uv, gb, w):
    """0x14D40022 rows. p01 (n,3) positions in [0,1]; nrm (n,3) unit; uv (n,2) Blender convention (v up);
    gb (n,4) bone list indices; w (n,4) weights. -> (rows, weight count)."""
    n = len(p01)
    order = np.argsort(-w, axis=1, kind='stable')
    w = np.take_along_axis(w, order, 1)
    gb = np.take_along_axis(gb, order, 1)
    s = w.sum(1, keepdims=True)
    s[s == 0] = 1
    w = w / s
    out = np.zeros((n, VERTEX_STRIDE), np.uint8)
    out[:, 0:6] = np.clip(np.round(p01 * 32767), 0, 32767).astype('<i2').view(np.uint8).reshape(n, 6)
    out[:, 6:8] = np.clip(np.round(w[:, 0] * 32767), 0, 32767).astype('<i2').view(np.uint8).reshape(n, 2)
    n8 = np.zeros((n, 4), np.int8)
    n8[:, :3] = np.clip(np.round(nrm * 127), -127, 127).astype(np.int8)
    n8[:, 3] = 127
    out[:, 8:12] = n8.view(np.uint8)
    t = np.cross(nrm, [0.0, 1.0, 0.0])
    bad = np.linalg.norm(t, axis=1) < 1e-3
    t[bad] = np.cross(nrm[bad], [1.0, 0.0, 0.0])
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    t8 = np.zeros((n, 4), np.int8)
    t8[:, :3] = np.clip(np.round(t * 127), -127, 127).astype(np.int8)
    t8[:, 3] = 127
    out[:, 12:16] = t8.view(np.uint8)
    out[:, 16:20] = gb.astype(np.uint8)
    out[:, 20:24] = np.stack([uv[:, 0], 1.0 - uv[:, 1]], 1).astype('<f2').view(np.uint8).reshape(n, 4)
    out[:, 24:28] = w[:, 1:3].astype('<f2').view(np.uint8).reshape(n, 4)
    nweights = int((w > 1.0 / 512).sum(1).max()) if n else 1
    return out, nweights


def envelopes(pos, gb, w):
    """one 144-byte envelope per bone the mesh uses: sphere, box, axis-aligned OBB."""
    out = []
    for bone in sorted(set(gb[w > 0].tolist())):
        p = pos[((gb == bone) & (w > 0)).any(1)]
        lo, hi = p.min(0), p.max(0)
        c = (lo + hi) / 2
        r = float(np.linalg.norm(p - c, axis=1).max())
        half = (hi - lo) / 2
        obb = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, c[0], c[1], c[2], 1]
        out.append(struct.pack('<I12x4f8f16f4f', bone, c[0], c[1], c[2], r, lo[0], lo[1], lo[2], 0.0,
                               hi[0], hi[1], hi[2], 0.0, *obb, half[0], half[1], half[2], 0.0))
    return out


def mod_build(src, material_names, meshes):
    """A model on the bones of game model `src` (mod_parse). meshes: [(material index, pos (n,3) model units,
    nrm (n,3), uv (n,2), bone ids (n,4), weights (n,4), triangles (m,3))]. Each mesh gets its own vertex stream."""
    remap = src['remap']
    world = bone_world(src)
    allp = np.concatenate([m[1] for m in meshes])
    lo, hi = allp.min(0), allp.max(0)
    L = float(max((hi - lo).max(), 1e-3))
    sc = (lo + hi) / 2
    sr = float(np.linalg.norm(allp - sc, axis=1).max())
    vb, ib, recs, envs, furthest, ntris = bytearray(), bytearray(), [], [], {}, 0
    for mi, (mat, pos, nrm, uv, ids, w, tris) in enumerate(meshes):
        gb = np.array([[remap[int(k)] for k in row] for row in ids], np.int64)
        if (gb == 255).any():
            raise ValueError('a bone the skin uses is missing from the game model')
        enc, nweights = encode_vertices((pos - lo) / L, nrm, uv, gb, w)
        for k in np.unique(gb[w > 0]):
            sel = ((gb == k) & (w > 0)).any(1)
            bid = src['bone_list'][int(k)]['index']
            furthest[int(k)] = max(furthest.get(int(k), 0.0), float(np.linalg.norm(pos[sel] - world[bid], axis=1).max()))
        so = len(vb)
        vb += enc.tobytes()
        e = envelopes(pos, gb, w)
        run = np.concatenate([tris.astype(np.int64), np.full((len(tris), 1), 0xFFFF)], 1).ravel()[:-1]
        istart = len(ib) // 2
        ib += struct.pack('<%dH' % len(run), *run.tolist()) + b'\xff\xff'
        d0 = (mat << 12) | (255 << 24)                                  # group 0, material, lod 255
        d1 = 1 | (min(4, max(3, nweights)) << 3) | (VERTEX_STRIDE << 16) | (4 << 24)
        recs.append(struct.pack('<HHIIIIIIIIBBHHHI', 0xEFFF, len(pos), d0, d1, 0, so, VERTEX_FMT,
                                istart, len(run), 0, 0, len(e), mi + 1, 0, len(pos) - 1, 0))
        envs += e
        ntris += len(tris)
    nb = src['bones']
    rec_b = bytearray(src['bone_records'])
    for k, dmax in furthest.items():
        struct.pack_into('<f', rec_b, 24 * k + 4, max(struct.unpack_from('<f', rec_b, 24 * k + 4)[0], dmax))
    inv = b''.join(struct.pack('<16f', L, 0, 0, 0, 0, L, 0, 0, 0, 0, L, 0, *(lo - world[b['index']]), 1.0)
                   for b in src['bone_list'])
    bones = bytes(rec_b) + src['local'] + inv + src['remap']
    groups = struct.pack('<I12x4f', 0, *sc, sr)
    mats = b''.join(n.encode('ascii').ljust(128, b'\0') for n in material_names)
    o_b = 0x84
    o_g = o_b + len(bones)
    o_m = o_g + len(groups)
    o_me = o_m + len(mats)
    o_vb = o_me + 48 * len(recs) + 144 * len(envs)
    o_ib = o_vb + len(vb)
    end = o_ib + len(ib)
    hdr = struct.pack('<4shHHHIII', b'MOD\0', 0xD4, nb, len(recs), len(material_names),
                      sum(len(m[1]) for m in meshes), len(ib) // 2, ntris)
    hdr += struct.pack('<10I', len(vb), 0, 1, o_b, o_g, o_m, o_me, o_vb, o_ib, end)
    hdr += struct.pack('<4f8f', *sc, sr, *lo, 0.0, *hi, 0.0)
    hdr += struct.pack('<3IB3xI', 1000, 3000, 0x80000001, 0, len(envs))
    out = hdr + bones + groups + mats + b''.join(recs) + b''.join(envs) + bytes(vb) + bytes(ib)
    assert len(out) == end
    return out + b'\0' * 4

# ---------------------------------------------------------------------------------------------- MRL

DESC_GLOBALS = 0x7B2C216D            # descriptor word of the '$Globals' constant buffer
GLOBALS_SPECULAR = 44                # float offset of fSpecularColor (float3) in $Globals


def mrl_material(d, idx):
    """(15 header words, parameter block, shader package hash) of material `idx` of a game MRL."""
    magic, ver, nmat, ntex, pkg, toff, moff = struct.unpack_from('<4sIIIIII', d, 0)
    if magic != b'MRL\0' or ver != 0x22:
        raise ValueError('not an MHGU material list')
    w = list(struct.unpack_from('<15I', d, moff + 60 * idx))
    return w, bytes(d[w[13]:w[13] + w[2]]), pkg


def mrl_build(templates, materials, textures):
    """templates: {key: mrl_material(...)}; materials: [(name, key, 1-based texture index)]; textures: [path]."""
    pkg = next(iter(templates.values()))[2]
    tex_off = 0x1C
    mat_off = tex_off + 76 * len(textures)
    blk_off = mat_off + 60 * len(materials)
    words, blocks = [], []
    for name, key, ti in materials:
        w, block, _ = templates[key]
        w, block = list(w), bytearray(block)
        for k in range(w[6] & 0xFFF):
            a, v, word = struct.unpack_from('<III', block, 12 * k)
            if a & 0xF == 3:                                         # texture slot -> our texture
                struct.pack_into('<I', block, 12 * k + 4, ti)
            elif a & 0xF == 1 and word == DESC_GLOBALS:              # no specular shine
                struct.pack_into('<3f', block, v + 4 * GLOBALS_SPECULAR, 0.0, 0.0, 0.0)
        w[1] = zlib.crc32(name.encode('ascii')) ^ 0xFFFFFFFF
        w[13] = blk_off + sum(len(b) for b in blocks)
        w[12] = w[14] = 0
        words.append(w)
        blocks.append(bytes(block))
    hdr = struct.pack('<4s6I', b'MRL\0', 0x22, len(materials), len(textures), pkg, tex_off, mat_off)
    tt = b''.join(struct.pack('<3I64s', T_TEX, 0, 0, p.encode('ascii')) for p in textures)
    return hdr + tt + b''.join(struct.pack('<15I', *w) for w in words) + b''.join(blocks)

# ---------------------------------------------------------------------------------------------- TEX

TEX_FMT = {'bc1': 0x13, 'bc3': 0x17}
BLOCK_BYTES = {'bc1': 8, 'bc3': 16}


def _div_up(a, b):
    return (a + b - 1) // b


def _block_height_log2(height_blocks):
    p = 1
    while p < _div_up(height_blocks, 8):
        p <<= 1
    return min(16, p).bit_length() - 1


def _mip_block_height(base_log2, h_blocks):
    log2 = base_log2
    while log2 > 0 and h_blocks <= (8 << log2) // 2:
        log2 -= 1
    return 1 << log2


def _bl_size(w, h, bpp, bh):
    return _div_up(w * bpp, 64) * 64 * _div_up(h, 8 * bh) * 8 * bh


def _bl_offsets(w, h, bpp, bh):
    x = np.arange(w)[None, :] * bpp
    y = np.arange(h)[:, None]
    gobs_w = _div_up(w * bpp, 64)
    gob = (y // (8 * bh)) * gobs_w * bh * 512 + (x // 64) * bh * 512 + ((y % (8 * bh)) // 8) * 512
    return gob + ((x % 64) // 32) * 256 + ((y % 8) // 2) * 64 + ((x % 32) // 16) * 32 + (y % 2) * 16 + (x % 16)


def _swizzle(elems, bpp, bh):
    h, w = elems.shape[:2]
    out = np.zeros(_bl_size(w, h, bpp, bh), np.uint8)
    out[_bl_offsets(w, h, bpp, bh)[..., None] + np.arange(bpp)] = elems
    return out.tobytes()


def _rgb565(c):
    return ((c[..., 0].astype(np.uint16) >> 3) << 11) | ((c[..., 1].astype(np.uint16) >> 2) << 5) | \
        (c[..., 2].astype(np.uint16) >> 3)


def _unpack565(v):
    v = v.astype(np.int32)
    r, g, b = (v >> 11) & 31, (v >> 5) & 63, v & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1)


def _bc1(px):
    """(n,4,4,>=3) uint8 -> (n,8): endpoints along the principal colour axis, 4-colour mode."""
    n = len(px)
    p = px[..., :3].reshape(n, 16, 3).astype(np.float32)
    mean = p.mean(1, keepdims=True)
    cov = np.einsum('nki,nkj->nij', p - mean, p - mean)
    axis = np.ones((n, 3), np.float32)
    for _ in range(8):
        axis = np.einsum('nij,nj->ni', cov, axis)
        axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
    proj = np.einsum('nki,ni->nk', p - mean, axis)
    lo = (mean[:, 0] + axis * proj.min(1, keepdims=True)).clip(0, 255)
    hi = (mean[:, 0] + axis * proj.max(1, keepdims=True)).clip(0, 255)
    c0, c1 = _rgb565(hi.astype(np.uint8)), _rgb565(lo.astype(np.uint8))
    swap = c0 < c1
    c0, c1 = np.where(swap, c1, c0), np.where(swap, c0, c1)
    p0, p1 = _unpack565(c0), _unpack565(c1)
    pal = np.stack([p0, p1, (2 * p0 + p1) // 3, (p0 + 2 * p1) // 3], 1).astype(np.float32)
    idx = ((p[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1).argmin(-1).astype(np.uint32)
    idx[c0 == c1] = 0
    bits = np.zeros(n, np.uint32)
    for i in range(16):
        bits |= idx[:, i] << np.uint32(2 * i)
    out = np.zeros((n, 8), np.uint8)
    out[:, 0], out[:, 1], out[:, 2], out[:, 3] = c0 & 0xFF, c0 >> 8, c1 & 0xFF, c1 >> 8
    out[:, 4:8] = bits.view(np.uint8).reshape(n, 4)
    return out


def _bc4(ch):
    """(n,4,4) uint8 -> (n,8), 8-value mode."""
    n = len(ch)
    v = ch.reshape(n, 16).astype(np.int32)
    a0, a1 = v.max(1), v.min(1)
    pal = np.stack([a0, a1] + [((7 - i) * a0 + i * a1) // 7 for i in range(1, 7)], 1)
    idx = np.abs(v[:, :, None] - pal[:, None, :]).argmin(-1).astype(np.uint64)
    idx[a0 == a1] = 0
    bits = np.zeros(n, np.uint64)
    for i in range(16):
        bits |= idx[:, i] << np.uint64(3 * i)
    out = np.zeros((n, 8), np.uint8)
    out[:, 0], out[:, 1] = a0, a1
    for k in range(6):
        out[:, 2 + k] = ((bits >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
    return out


def _blocks(img):
    h, w = img.shape[:2]
    H, W = _div_up(h, 4) * 4, _div_up(w, 4) * 4
    if (H, W) != (h, w):
        img = np.pad(img, ((0, H - h), (0, W - w), (0, 0)), mode='edge')
    return img.reshape(H // 4, 4, W // 4, 4, -1).transpose(0, 2, 1, 3, 4).reshape(-1, 4, 4, img.shape[2])


def _mips(img, count):
    out = [img]
    for _ in range(1, count):
        a = out[-1].astype(np.float32)
        h, w = a.shape[:2]
        if h > 1:
            a = (a[0:h - h % 2:2] + a[1:h - h % 2 + 1:2]) / 2
        if w > 1:
            a = (a[:, 0:w - w % 2:2] + a[:, 1:w - w % 2 + 1:2]) / 2
        out.append(np.round(a).astype(np.uint8))
    return out


def tex_encode(img, fmt):
    """img (h,w,4) uint8, top row first -> MHGU TEX bytes."""
    H, W = img.shape[:2]
    count = max(W, H).bit_length()
    bpp = BLOCK_BYTES[fmt]
    base = _block_height_log2(_div_up(H, 4))
    data, offsets = bytearray(), []
    for m, level in enumerate(_mips(img, count)):
        w, h = _div_up(max(1, W >> m), 4), _div_up(max(1, H >> m), 4)
        bh = _mip_block_height(base, h)
        b = _blocks(level)
        enc = _bc1(b) if fmt == 'bc1' else np.concatenate([_bc4(b[..., 3]), _bc1(b)], 1)
        offsets.append(len(data))
        data += _swizzle(enc.reshape(h, w, bpp), bpp, bh)
    t0 = 0xA0 | (2 << 14) | (2 << 28)
    t1 = count | (W << 6) | (H << 19)
    return struct.pack('<4sIIBBH', b'TEX\0', t0, t1, 1, TEX_FMT[fmt], 1) + struct.pack('<I', len(data)) + \
        struct.pack('<%dI' % count, *offsets) + bytes(data)
