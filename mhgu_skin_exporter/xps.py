# SPDX-License-Identifier: GPL-3.0-or-later
"""XNALara / XPS model import (.mesh, .xps binary; .mesh.ascii text), enough for skins: bones, meshes with
weights and UVs, and the diffuse texture of each mesh.

Binary layout (as XNALara / XPS write it; cf. the XPS Tools add-on by johnzero7):
  [header: u32 323232, u16 major, u16 minor, str 'XNAaraL', u32 settings length, str machine, str user,
   str files, settings (length x 4 bytes, skipped)]  -- older .mesh files have no header
  u32 bones; per bone: str name, i16 parent (-1 or out of range = none), f32 position[3]
  u32 meshes; per mesh: str name, u32 uv layers, u32 textures, per texture: str file, u32 uv layer;
    u32 vertices; per vertex: f32 pos[3], f32 normal[3], u8 colour[4], f32 uv[2] per layer,
    f32 tangent[4] per layer (no header, or version <= 2.12), and with bones: u16 count + count ids + count
    weights (version >= 3) or u16 ids[4] + f32 weights[4];
    u32 faces; per face u32[3]
  strings: 7-bit encoded length, then the bytes.
Text (.mesh.ascii): the same fields, one record per line, '#' comments.
XPS space: Y up, the model facing +Z, DirectX texture coordinates (v down).
"""
import os
import struct

import numpy as np

MAGIC = 323232


class _Reader:
    def __init__(self, d):
        self.d, self.p = d, 0

    def take(self, fmt):
        v = struct.unpack_from('<' + fmt, self.d, self.p)
        self.p += struct.calcsize('<' + fmt)
        return v

    def u32(self):
        return self.take('I')[0]

    def string(self):
        n, shift = 0, 0
        while True:
            b = self.d[self.p]
            self.p += 1
            n |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                break
        s = self.d[self.p:self.p + n]
        self.p += n
        return s.decode('utf-8', 'replace')


def read_binary(path):
    with open(path, 'rb') as f:
        r = _Reader(f.read())
    tangents, variable = True, False
    if struct.unpack_from('<I', r.d, 0)[0] == MAGIC:
        r.u32()
        major, minor = r.take('HH')
        r.string()
        settings = r.u32()
        r.string(); r.string(); r.string()
        r.p += settings * 4
        tangents = major <= 2 and minor <= 12
        variable = major >= 3
    nb = r.u32()
    bones = []
    for _ in range(nb):
        name = r.string()
        parent = r.take('h')[0]
        bones.append([name, parent, r.take('3f')])
    for b in bones:
        if b[1] < 0 or b[1] >= nb:
            b[1] = -1
    meshes = []
    for _ in range(r.u32()):
        name = r.string()
        nuv, ntex = r.u32(), r.u32()
        textures = [(r.string(), r.u32()) for _ in range(ntex)]
        nv = r.u32()
        pos, nrm, uvs, ids, wts = [], [], [], [], []
        for _ in range(nv):
            pos.append(r.take('3f'))
            nrm.append(r.take('3f'))
            r.p += 4
            uvs.append([r.take('2f') for _ in range(nuv)])
            if tangents:
                r.p += 16 * nuv
            if nb:
                if variable:
                    k = r.take('H')[0]
                    ids.append(r.take('%dH' % k))
                    wts.append(r.take('%df' % k))
                else:
                    ids.append(r.take('4H'))
                    wts.append(r.take('4f'))
        faces = [r.take('3I') for _ in range(r.u32())]
        meshes.append(dict(name=name, textures=textures, pos=pos, nrm=nrm, uvs=uvs, ids=ids, wts=wts, faces=faces))
    return dict(bones=bones, meshes=meshes)


def read_ascii(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = [l.split('#')[0].strip() for l in f]
    lines = [l for l in lines if l != '']
    it = iter(lines)

    def nums(cast=float):
        return [cast(x) for x in next(it).split()]
    nb = int(next(it))
    bones = []
    for _ in range(nb):
        name = next(it)
        parent = int(next(it))
        bones.append([name, parent if 0 <= parent < nb else -1, tuple(nums())])
    meshes = []
    for _ in range(int(next(it))):
        name = next(it)
        nuv, ntex = int(next(it)), int(next(it))
        textures = []
        for _ in range(ntex):
            textures.append((next(it), int(next(it))))
        nv = int(next(it))
        pos, nrm, uvs, ids, wts = [], [], [], [], []
        for _ in range(nv):
            pos.append(tuple(nums()))
            nrm.append(tuple(nums()))
            next(it)                                   # colour
            uvs.append([tuple(nums()[:2]) for _ in range(nuv)])
            if nb:
                ids.append(tuple(nums(int)))
                wts.append(tuple(nums()))
        faces = [tuple(nums(int)) for _ in range(int(next(it)))]
        meshes.append(dict(name=name, textures=textures, pos=pos, nrm=nrm, uvs=uvs, ids=ids, wts=wts, faces=faces))
    return dict(bones=bones, meshes=meshes)


def read(path):
    return read_ascii(path) if path.lower().endswith('.ascii') else read_binary(path)


def _to_blender(p):
    p = np.asarray(p, np.float64).reshape(-1, 3)
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)          # Y up / +Z forward -> Z up / -Y forward


def import_xps(path, context):
    """adds the model to the scene: an armature, one mesh per XPS mesh, a material per mesh with its first
    (diffuse) texture. -> the armature object."""
    import bpy
    data = read(path)
    folder = os.path.dirname(os.path.abspath(path))
    base = os.path.splitext(os.path.basename(path))[0].replace('.mesh', '')
    col = context.scene.collection
    allp = _to_blender(np.concatenate([np.asarray(m['pos']).reshape(-1, 3) for m in data['meshes']]))
    height = float(np.ptp(allp[:, 2])) or 1.0
    arm_data = bpy.data.armatures.new(base)
    arm = bpy.data.objects.new(base, arm_data)
    col.objects.link(arm)
    names = []
    if data['bones']:
        context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode='EDIT')
        heads = _to_blender([b[2] for b in data['bones']])
        ebs = []
        for i, (name, parent, _) in enumerate(data['bones']):
            eb = arm_data.edit_bones.new(name)
            eb.head = heads[i]
            eb.tail = heads[i] + np.array([0, 0, 0.03 * height])
            ebs.append(eb)
            names.append(eb.name)
        for i, (name, parent, _) in enumerate(data['bones']):
            if parent >= 0:
                ebs[i].parent = ebs[parent]
        bpy.ops.object.mode_set(mode='OBJECT')
    images = {}
    for m in data['meshes']:
        pos = _to_blender(m['pos'])
        faces = np.asarray(m['faces'], np.int64).reshape(-1, 3)
        nrm = _to_blender(m['nrm'])
        # XPS winding is clockwise for its front faces; check against the stored normals
        if len(faces):
            e1, e2 = pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]]
            agree = (np.cross(e1, e2) * nrm[faces].sum(1)).sum(1)
            if (agree < 0).mean() > 0.5:
                faces = faces[:, ::-1]
        me = bpy.data.meshes.new(m['name'])
        me.from_pydata(pos.tolist(), [], faces.tolist())
        if m['uvs'] and m['uvs'][0]:
            uv = np.array([v[0] for v in m['uvs']], np.float64)
            uv[:, 1] = 1.0 - uv[:, 1]
            loops = faces.ravel()
            me.uv_layers.new(name='UVMap').data.foreach_set('uv', uv[loops].astype(np.float32).ravel())
        me.update()
        try:
            me.normals_split_custom_set_from_vertices(nrm.tolist())
        except (AttributeError, RuntimeError):
            pass
        ob = bpy.data.objects.new(m['name'], me)
        col.objects.link(ob)
        ob.parent = arm
        if names and m['ids']:
            groups = {}
            for vi, (ids, wts) in enumerate(zip(m['ids'], m['wts'])):
                for b, w in zip(ids, wts):
                    if w > 0 and 0 <= b < len(names):
                        g = groups.get(b)
                        if g is None:
                            g = groups[b] = ob.vertex_groups.new(name=names[b])
                        g.add([vi], float(w), 'ADD')
            mod = ob.modifiers.new('Armature', 'ARMATURE')
            mod.object = arm
        mat = bpy.data.materials.new(m['name'])
        mat.use_nodes = True
        if m['textures']:
            tex = m['textures'][0][0]
            p = os.path.join(folder, os.path.basename(tex.replace('\\', '/')))
            if p not in images and os.path.exists(p):
                images[p] = bpy.data.images.load(p, check_existing=True)
            if images.get(p) is not None:
                bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
                tn = mat.node_tree.nodes.new('ShaderNodeTexImage')
                tn.image = images[p]
                mat.node_tree.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
        me.materials.append(mat)
    return arm
