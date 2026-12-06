# SPDX-License-Identifier: GPL-3.0-or-later
"""Valve Source model import (.smd, and .qc for every model part it lists), enough for skins: bones, meshes with
weights and UVs, and a colour texture per material.

SMD (text):
  version 1
  nodes          <id> "<name>" <parent id or -1>                      ... end
  skeleton       time 0 / <id> <x y z> <rx ry rz>  (local to the parent, radians, Euler XYZ)  ... end
  triangles      <material> then 3 lines: <parent bone> <x y z> <nx ny nz> <u v> [<n> <bone weight> * n]  ... end
  Positions in the triangles are already in model space. Weights that do not add up to 1 give the rest to the
  parent bone; a vertex without links belongs to its parent bone.
QC (text): '$body name "x.smd"', '$model name "x.smd"', '$bodygroup name { studio "x.smd" ... }' (the first
  choice of each group), '$cdmaterials "path"' (texture folders), '$upaxis Y'. DMX parts are not read.
Textures: the material name as .png / .tga / .jpg / .bmp / .dds / .tif next to the model, in its $cdmaterials
folders (also under materials/), or anywhere below the model's folder. VTF textures need converting first.
"""
import os
import re

import numpy as np

IMAGE_EXT = ('.png', '.tga', '.jpg', '.jpeg', '.bmp', '.dds', '.tif', '.tiff')


def read_smd(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = [l.split('//')[0].strip() for l in f]
    nodes, skel, tris = [], {}, []
    i, n = 0, len(lines)
    while i < n:
        l = lines[i]
        i += 1
        if l == 'nodes':
            while lines[i] != 'end':
                m = re.match(r'(-?\d+)\s+"(.*)"\s+(-?\d+)', lines[i])
                if m:
                    nodes.append((int(m.group(1)), m.group(2), int(m.group(3))))
                i += 1
        elif l == 'skeleton':                         # the first frame is the reference pose
            first = cur = None
            while lines[i] != 'end':
                p = lines[i].split()
                if p and p[0] == 'time':
                    cur = int(p[1])
                    first = cur if first is None else first
                elif len(p) >= 7 and cur == first:
                    skel[int(p[0])] = tuple(float(x) for x in p[1:7])
                i += 1
        elif l == 'triangles':
            while i < n and lines[i] != 'end':
                mat = lines[i]
                corners = []
                for k in range(3):
                    p = lines[i + 1 + k].split()
                    parent = int(p[0])
                    pos, nrm, uv = tuple(map(float, p[1:4])), tuple(map(float, p[4:7])), tuple(map(float, p[7:9]))
                    links = []
                    if len(p) > 9:
                        cnt = int(p[9])
                        links = [(int(p[10 + 2 * j]), float(p[11 + 2 * j])) for j in range(cnt)]
                    total = sum(w for _, w in links)
                    if total < 0.999:
                        links.append((parent, 1.0 - total))
                    corners.append((pos, nrm, uv, links))
                tris.append((mat, corners))
                i += 4
    return dict(nodes=nodes, skeleton=skel, triangles=tris)


def read_qc(path):
    """-> (model files in order, texture folders, up axis)"""
    with open(path, encoding='utf-8', errors='replace') as f:
        text = '\n'.join(l.split('//')[0] for l in f)
    models, cdmat, up = [], [], 'Z'
    for m in re.finditer(r'\$bodygroup\s+"?[^"{\s]*"?\s*\{([^}]*)\}', text, re.I):
        first = re.search(r'studio\s+"([^"]+)"', m.group(1), re.I)
        if first:
            models.append(first.group(1))
    for m in re.finditer(r'\$(?:body|model)\s+"?[^"\s]+"?\s+"([^"]+\.(?:smd|dmx))"', text, re.I):
        models.append(m.group(1))
    for m in re.finditer(r'\$cdmaterials\s+"([^"]*)"', text, re.I):
        cdmat.append(m.group(1))
    m = re.search(r'\$upaxis\s+(\w)', text, re.I)
    if m:
        up = m.group(1).upper()
    return models, cdmat, up


def _euler_xyz(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def bone_world(data):
    """bone id -> 4x4 world matrix of the reference pose."""
    parent = {i: p for i, _, p in data['nodes']}
    world = {}

    def get(i):
        if i not in world:
            x, y, z, rx, ry, rz = data['skeleton'].get(i, (0, 0, 0, 0, 0, 0))
            M = np.eye(4)
            M[:3, :3] = _euler_xyz(rx, ry, rz)
            M[:3, 3] = (x, y, z)
            world[i] = get(parent[i]) @ M if parent.get(i, -1) >= 0 else M
        return world[i]
    for i, _, _ in data['nodes']:
        get(i)
    return world


def find_texture(name, folders):
    base = os.path.splitext(os.path.basename(name.replace('\\', '/')))[0].lower()
    for d in folders:
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            stem, ext = os.path.splitext(f)
            if stem.lower() == base and ext.lower() in IMAGE_EXT:
                return os.path.join(d, f)
    for d in folders[:1]:                         # anywhere below the model's own folder
        for root, _, files in os.walk(d):
            for f in files:
                stem, ext = os.path.splitext(f)
                if stem.lower() == base and ext.lower() in IMAGE_EXT:
                    return os.path.join(root, f)
    return None


def import_smd(path, context, log=print):
    """adds the model (an .smd, or every part a .qc lists) to the scene. -> the armature object."""
    import bpy
    folder = os.path.dirname(os.path.abspath(path))
    if path.lower().endswith('.qc'):
        models, cdmat, up = read_qc(path)
        files = [os.path.join(folder, m.replace('\\', '/')) for m in models]
        dmx = [f for f in files if f.lower().endswith('.dmx')]
        if dmx:
            log('DMX parts are not read: %s' % ', '.join(os.path.basename(f) for f in dmx))
        files = [f for f in files if f.lower().endswith('.smd') and os.path.exists(f)]
        if not files:
            raise ValueError('the QC lists no SMD model files that exist next to it')
    else:
        files, cdmat, up = [path], [], 'Z'
    tex_dirs = [folder]
    for c in cdmat:
        c = c.replace('\\', '/').strip('/')
        tex_dirs += [os.path.join(folder, c), os.path.join(folder, 'materials', c)]
    parts = [read_smd(f) for f in files]
    nodes = parts[0]['nodes']
    if not nodes:
        raise ValueError('%s has no bones' % os.path.basename(files[0]))
    world = bone_world(parts[0])
    conv = np.eye(3) if up != 'Y' else np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
    base = os.path.splitext(os.path.basename(path))[0]
    arm_data = bpy.data.armatures.new(base)
    arm = bpy.data.objects.new(base, arm_data)
    context.scene.collection.objects.link(arm)
    context.view_layer.objects.active = arm
    heads = {i: conv @ world[i][:3, 3] for i, _, _ in nodes}
    allz = np.array(list(heads.values()))[:, 2]
    blen = max(float(np.ptp(allz)), 1.0) * 0.03
    bpy.ops.object.mode_set(mode='EDIT')
    ebs, names = {}, {}
    for i, name, parent in nodes:
        eb = arm_data.edit_bones.new(name)
        eb.head = heads[i]
        eb.tail = heads[i] + np.array([0, 0, blen])
        ebs[i], names[i] = eb, eb.name
    for i, name, parent in nodes:
        if parent in ebs:
            ebs[i].parent = ebs[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    images, mats = {}, {}
    for f, part in zip(files, parts):
        if not part['triangles']:
            continue
        # weld corners with the same position, normal and weights into vertices; UVs stay per corner
        keys, uvs, mat_of = {}, [], []
        pos, nrm, wts, faces = [], [], [], []
        for mat, corners in part['triangles']:
            face = []
            for p, nm, uv, links in corners:
                k = (tuple(round(c, 5) for c in p), tuple(sorted((b, round(w, 4)) for b, w in links)))
                v = keys.get(k)
                if v is None:
                    v = keys[k] = len(pos)
                    pos.append(p)
                    nrm.append(nm)
                    wts.append(links)
                face.append(v)
                uvs.append(uv)
            faces.append(face)
            if mat not in mats:
                mats[mat] = len(mats)
            mat_of.append(mat)
        P = np.asarray(pos, float) @ conv.T
        N = np.asarray(nrm, float) @ conv.T
        F = np.asarray(faces, np.int64)
        UV = np.asarray(uvs, np.float32).reshape(-1, 3, 2)
        if len(F):                                # winding against the stored normals
            e = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
            if ((e * N[F].sum(1)).sum(1) < 0).mean() > 0.5:
                F, UV = F[:, ::-1], UV[:, ::-1]
        me = bpy.data.meshes.new(os.path.splitext(os.path.basename(f))[0])
        me.from_pydata(P.tolist(), [], F.tolist())
        me.uv_layers.new(name='UVMap').data.foreach_set('uv', UV.ravel())
        local = sorted(set(mat_of), key=lambda m: mats[m])
        for m in local:
            if m not in images:
                tex = find_texture(m, tex_dirs)
                images[m] = bpy.data.images.load(tex, check_existing=True) if tex else None
                if tex is None:
                    log('material %s: no texture file found (VTF textures need converting to PNG / TGA)' % m)
            mt = bpy.data.materials.get('smd_' + m) or bpy.data.materials.new('smd_' + m)
            mt.use_nodes = True
            if images[m] is not None and not any(n.type == 'TEX_IMAGE' for n in mt.node_tree.nodes):
                bsdf = next(n for n in mt.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
                tn = mt.node_tree.nodes.new('ShaderNodeTexImage')
                tn.image = images[m]
                mt.node_tree.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
            me.materials.append(mt)
        me.polygons.foreach_set('material_index', [local.index(m) for m in mat_of])
        me.update()
        try:
            me.normals_split_custom_set_from_vertices(N.tolist())
        except (AttributeError, RuntimeError):
            pass
        ob = bpy.data.objects.new(me.name, me)
        context.scene.collection.objects.link(ob)
        ob.parent = arm
        groups = {}
        for vi, links in enumerate(wts):
            for b, w in links:
                if w <= 0 or b not in names:
                    continue
                g = groups.get(b)
                if g is None:
                    g = groups[b] = ob.vertex_groups.new(name=names[b])
                g.add([vi], float(w), 'ADD')
        ob.modifiers.new('Armature', 'ARMATURE').object = arm
        log('%s: %d vertices, %d triangles, materials %s' % (os.path.basename(f), len(P), len(F), ', '.join(local)))
    return arm
