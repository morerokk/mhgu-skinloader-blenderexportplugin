# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender scene -> Skin Loader skin folders (one per hunter gender)."""
import os
import re

import bpy
import numpy as np

from . import fit, formats as F

PARTS = ('helm', 'body', 'arm', 'wst', 'leg')
ARMOR_NO = 1                      # files are laid out as armor 001; Skin Loader converts them to its own ids
XFS_FROM = {'f': 96, 'm': 18}     # full-cover helms: every hair group and the face hidden
ALPHA_TEMPLATE = ('f', 7, 1)      # f/007 body material 1: alpha-tested
OPAQUE_TEMPLATE = ('f', 1, 1)     # f/001 body material 1: opaque


class ExportError(Exception):
    pass

# ------------------------------------------------------------------------------------------ game data


def find_romfs(path):
    """the RomFS root (the folder holding nativeNX) from a path the user gave: the root itself, its parent,
    a game folder with romfs/ inside, or an MHGURecomp folder (build/data/romfs, data/romfs)."""
    if not path:
        raise ExportError('Set the game\'s RomFS folder in the add-on preferences')
    path = bpy.path.abspath(path)
    for sub in ('', 'romfs', 'data/romfs', 'build/data/romfs', 'game/romfs', '..'):
        p = os.path.normpath(os.path.join(path, sub))
        if os.path.isfile(os.path.join(p, 'nativeNX', 'arc', 'player', 'com', 'f', '001', 'body.arc')):
            return p
    raise ExportError('No MHGU RomFS at %s (looked for nativeNX/arc/player/com/f/001/body.arc)' % path)


class Game:
    def __init__(self, romfs):
        self.root = romfs
        self._arc = {}

    def arc(self, sex, n, part):
        k = (sex, n, part)
        if k not in self._arc:
            p = os.path.join(self.root, 'nativeNX', 'arc', 'player', 'com', sex, '%03d' % n, part + '.arc')
            with open(p, 'rb') as f:
                self._arc[k] = F.arc_read(f.read())
        return self._arc[k]

    def entry(self, sex, n, part, th):
        for p, t, d in self.arc(sex, n, part):
            if t == th:
                return d
        raise ExportError('%s/%03d/%s.arc has no %08x entry' % (sex, n, part, th))

    def model(self, sex, part):
        return F.mod_parse(self.entry(sex, ARMOR_NO, part, F.T_MOD))

    def templates(self):
        out = {}
        for key, (sex, n, idx) in (('opaque', OPAQUE_TEMPLATE), ('alpha', ALPHA_TEMPLATE)):
            out[key] = F.mrl_material(self.entry(sex, n, 'body', F.T_MRL), idx)
        return out

    def helm_xfs(self, sex):
        try:
            return self.entry(sex, XFS_FROM[sex], 'helm', F.T_XFS)
        except (OSError, ExportError):
            return self.entry(sex, ARMOR_NO, 'helm', F.T_XFS)

# ------------------------------------------------------------------------------------------ armature


def pick_armature(context, settings=None):
    if settings is not None and settings.armature is not None:
        return settings.armature
    obj = context.active_object
    if obj is not None:
        if obj.type == 'ARMATURE':
            return obj
        for m in getattr(obj, 'modifiers', []):
            if m.type == 'ARMATURE' and m.object is not None:
                return m.object
        if obj.parent is not None and obj.parent.type == 'ARMATURE':
            return obj.parent
    arms = [o for o in context.scene.objects if o.type == 'ARMATURE']
    if not arms:
        raise ExportError('No armature in the scene')
    return max(arms, key=lambda o: len(o.data.bones))


def bone_table(arm):
    out = {}
    for b in arm.data.bones:
        depth, x = 0, b.parent
        while x is not None:
            depth, x = depth + 1, x.parent
        out[b.name] = (b.parent.name if b.parent else None, depth)
    return out


def bone_geometry(arm):
    """{bone: (parent or None, head position in world space)} for finding bones by shape."""
    mw = arm.matrix_world
    return {b.name: (b.parent.name if b.parent else None, np.array(mw @ b.head_local, np.float64))
            for b in arm.data.bones}


def bone_mass(context, arm):
    """{bone: summed skin weight} over the visible meshes on the armature (finds the head by its face)."""
    out = {}
    for o in context.scene.objects:
        if o.type != 'MESH' or not o.visible_get():
            continue
        if not any(m.type == 'ARMATURE' and m.object == arm for m in o.modifiers):
            continue
        names = {g.index: g.name for g in o.vertex_groups}
        for v in o.data.vertices:
            for g in v.groups:
                n = names.get(g.group)
                if n is not None:
                    out[n] = out.get(n, 0.0) + g.weight
    return out


def vrm_humanoid(arm):
    """{VRM humanoid bone name: bone} from the VRM add-on's data, if the model came in as VRM."""
    out = {}
    try:
        ext = arm.data.vrm_addon_extension
    except AttributeError:
        return out
    try:                                                    # VRM 1.0
        hb = ext.vrm1.humanoid.human_bones
        for k in fit.VRM_ROLE:
            try:
                name = getattr(hb, re.sub(r'([A-Z])', r'_\1', k).lower()).node.bone_name
                if name:
                    out[k] = name
            except AttributeError:
                pass
    except AttributeError:
        pass
    try:                                                    # VRM 0.x
        for h in ext.vrm0.humanoid.human_bones:
            if h.bone in fit.VRM_ROLE and h.node.bone_name:
                out.setdefault(h.bone, h.node.bone_name)
    except AttributeError:
        pass
    return out


def resolve_roles(arm, settings=None):
    """{role: bone}: the panel's choices where set, the automatic guess for the rest."""
    auto, warn = fit.auto_map(bone_table(arm), vrm_humanoid(arm), bone_geometry(arm), bone_mass(bpy.context, arm))
    roles = dict(auto)
    if settings is not None:
        for r in fit.ROLES:
            v = getattr(settings, 'bone_' + r, '')
            if v:
                roles[r] = v
    roles = {r: b for r, b in roles.items() if b in arm.data.bones}
    missing = [fit.ROLE_LABEL[r] for r in fit.ROLES if r not in roles and r not in fit.OPTIONAL and r != 'hips']
    return roles, missing


def joints(arm, roles):
    mw = arm.matrix_world
    j = {r: np.array(mw @ arm.data.bones[b].head_local, np.float64) for r, b in roles.items()}
    if 'hips' not in j:                 # Unity FBX: the Hips bone often became the armature object itself
        j['hips'] = np.array(mw.translation, np.float64)
        if np.linalg.norm(j['hips'] - (j['upper_leg_l'] + j['upper_leg_r']) / 2) > \
                np.linalg.norm(j['head'] - j['upper_leg_l']):
            j['hips'] = (j['upper_leg_l'] + j['upper_leg_r']) / 2
    if 'upper_chest' in j and 'chest' not in j:
        j['chest'] = j.pop('upper_chest')
    return j


def bone_ids(arm, roles):
    """bone name -> hunter id (nearest mapped ancestor; 0 for bones outside the mapped tree)."""
    by_bone = {b: fit.ROLE_ID[r] for r, b in roles.items()}
    out = {}
    for b in arm.data.bones:
        x, k = b, None
        while x is not None and k is None:
            k = by_bone.get(x.name)
            x = x.parent
        out[b.name] = 0 if k is None else k
    out[arm.name] = 0
    return out

# ------------------------------------------------------------------------------------------ meshes


def skin_objects(context, arm, selected_only):
    out = []
    for o in context.scene.objects:
        if o.type != 'MESH' or not o.visible_get():
            continue
        if selected_only and not o.select_get():
            continue
        uses = any(m.type == 'ARMATURE' and m.object == arm for m in o.modifiers) or o.parent == arm
        if uses:
            out.append(o)
    return out


_CANDIDATE_FRAMES = (np.eye(3),
                     np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float64),
                     np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], np.float64))


def extract(obj, arm, ids, basis, jsrc_world, log):
    """-> dict: pos (n,3) hunter axes metres (hips at 0), corner arrays, weights as hunter ids."""
    dg = bpy.context.evaluated_depsgraph_get()
    oe = obj.evaluated_get(dg)
    me = oe.to_mesh()
    try:
        me.calc_loop_triangles()
        nv, nl, nt = len(me.vertices), len(me.loops), len(me.loop_triangles)
        co = np.empty(nv * 3, np.float32)
        me.vertices.foreach_get('co', co)
        mw = np.array(oe.matrix_world, np.float64)
        co = co.reshape(-1, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
        lv = np.empty(nl, np.int64)
        me.loops.foreach_get('vertex_index', lv)
        cn = np.empty(nl * 3, np.float32)
        me.corner_normals.foreach_get('vector', cn)
        cn = cn.reshape(-1, 3).astype(np.float64) @ np.linalg.inv(mw[:3, :3])
        uvl = next((l for l in me.uv_layers if l.active_render), None) or me.uv_layers.active
        uv = np.zeros((nl, 2), np.float32)
        if uvl is not None:
            buf = np.empty(nl * 2, np.float32)
            uvl.data.foreach_get('uv', buf)
            uv = buf.reshape(-1, 2)
        tl = np.empty(nt * 3, np.int64)
        me.loop_triangles.foreach_get('loops', tl)
        tl = tl.reshape(-1, 3)
        tm = np.empty(nt, np.int64)
        me.loop_triangles.foreach_get('material_index', tm)
        gname = {g.index: g.name for g in obj.vertex_groups}
        fallback = ids.get(obj.parent_bone, 0) if obj.parent_type == 'BONE' else 0
        skinned = any(m.type == 'ARMATURE' for m in obj.modifiers) and len(obj.vertex_groups) > 0
        vb = np.zeros((nv, 4), np.int64)
        vw = np.zeros((nv, 4), np.float64)
        for i, v in enumerate(me.vertices):
            acc = {}
            if skinned:
                for g in v.groups:
                    k = ids.get(gname.get(g.group))
                    if k is not None and g.weight > 0:
                        acc[k] = acc.get(k, 0.0) + g.weight
            if not acc:
                acc = {fallback: 1.0}
            top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
            s = sum(w for _, w in top)
            for j, (k, w) in enumerate(top):
                vb[i, j], vw[i, j] = k, w / s
    finally:
        oe.to_mesh_clear()
    # Some importers (Unity FBX) leave skinned meshes turned 90 degrees against their bones: pick the frame in
    # which the vertices sit on their bones.
    dom = vb[:, 0]
    best = None
    for R in _CANDIDATE_FRAMES:
        p = co @ R.T
        err = np.mean([np.linalg.norm(p[dom == k].mean(0) - jsrc_world[k]) for k in np.unique(dom) if k in jsrc_world])
        if best is None or err < best[0]:
            best = (err, R)
    co, cn = co @ best[1].T, cn @ best[1].T
    hips = jsrc_world[0]
    pos = (co - hips) @ basis.T
    cn = cn @ basis.T
    log('  %-24s %6d vertices %6d triangles' % (obj.name[:24], nv, nt))
    return dict(name=obj.name, pos=pos, cn=cn, lv=lv, uv=uv, tl=tl, tm=tm, vb=vb, vw=vw,
                materials=list(obj.data.materials))

# ------------------------------------------------------------------------------------------ materials

_NOT_COLOUR = re.compile(r'(normal|nrm|_n\b|bump|emis|rough|metal|spec|matcap|sphere|shade|mask|_ao|occl|'
                         r'outline|height|disp|gloss|smooth|rim)', re.I)
_GLASS = re.compile(r'(glass|lens|transparen|clear|crystal|_tp\b|highlight|cornea)', re.I)
_COLOUR = re.compile(r'(base|albedo|diffuse|color|colour|col\b|main|lit|tex)', re.I)


def _upstream_image(sock, depth=0):
    if depth > 8:
        return None
    for link in sock.links:
        n = link.from_node
        if n.type == 'TEX_IMAGE' and n.image is not None:
            return n.image
        ins = sorted(n.inputs, key=lambda s: 0 if s.name in ('Color', 'Color1', 'A', 'Base Color', 'Image') else 1)
        for s in ins:
            if s.is_linked:
                img = _upstream_image(s, depth + 1)
                if img is not None:
                    return img
    return None


def material_colour(mat):
    """(image or None, RGBA constant) for a material's base colour."""
    if mat is None:
        return None, (0.8, 0.8, 0.8, 1.0)
    col = tuple(mat.diffuse_color)
    nt = mat.node_tree if mat.node_tree else None
    if nt is None:
        return None, col
    for n in nt.nodes:
        if n.type == 'BSDF_PRINCIPLED':
            s = n.inputs['Base Color']
            col = tuple(s.default_value[:3]) + (n.inputs['Alpha'].default_value,)
            img = _upstream_image(s)
            if img is not None:
                return img, col
    for n in nt.nodes:                       # custom node groups (XPS Tools, MToon ...): a colour-named input
        if n.type == 'GROUP':
            for s in n.inputs:
                if s.is_linked and re.search(r'(diffuse|albedo|base ?colou?r|main|lit colou?r|^colou?r$)', s.name, re.I):
                    img = _upstream_image(s)
                    if img is not None:
                        return img, col
    imgs = [n.image for n in nt.nodes if n.type == 'TEX_IMAGE' and n.image is not None]
    named = [i for i in imgs if _COLOUR.search(i.name) and not _NOT_COLOUR.search(i.name)]
    rest = [i for i in imgs if not _NOT_COLOUR.search(i.name)]
    for group in (named, rest):
        if group:
            return group[0], col
    return None, col


def image_rgba(img, size):
    """Blender image -> (size, size, 4) uint8, top row first, sRGB."""
    tmp = img.copy()
    try:
        if tuple(tmp.size) != (size, size):
            tmp.scale(size, size)
        px = np.empty(size * size * 4, np.float32)
        tmp.pixels.foreach_get(px)
    finally:
        bpy.data.images.remove(tmp)
    px = px.reshape(size, size, 4)
    if img.is_float and img.colorspace_settings.name not in ('Non-Color', 'sRGB'):
        c = np.clip(px[..., :3], 0, 1)
        px[..., :3] = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.clip(np.round(px * 255), 0, 255).astype(np.uint8)[::-1].copy()


def solid_rgba(col, size=8):
    c = np.clip(np.round(np.array(col[:4]) * 255), 0, 255).astype(np.uint8)
    return np.broadcast_to(c, (size, size, 4)).copy()

# ------------------------------------------------------------------------------------------ build


def _split_65k(tris, nverts, limit=65535):
    if nverts <= limit:
        return [(np.arange(nverts), tris)]
    out, local, cur = [], {}, []
    for t in tris.tolist():
        if len(local) + sum(1 for x in t if x not in local) > limit:
            out.append((np.array(list(local), np.int64), np.array(cur, np.int64)))
            local, cur = {}, []
        cur.append([local.setdefault(x, len(local)) for x in t])
    out.append((np.array(list(local), np.int64), np.array(cur, np.int64)))
    return out


class Skin:
    """everything gathered from the scene once; per-gender models come from fitted()."""

    def __init__(self, context, game, settings=None, selected_only=False, tex_size=1024, log=print,
                 untextured=True, neck=fit.NECK_DEFAULT):
        self.game, self.log, self.untextured, self.neck = game, log, untextured, neck
        self.arm = arm = pick_armature(context, settings)
        roles, missing = resolve_roles(arm, settings)
        if missing:
            raise ExportError('Bones not found: %s. Pick them in the MHGU Skin panel.' % ', '.join(missing))
        self.roles = roles
        old_pose = arm.data.pose_position
        arm.data.pose_position = 'REST'
        try:
            context.view_layer.update()
            j = joints(arm, roles)
            self.basis = fit.body_basis(j)
            self.src = fit.source_joints(j, self.basis)          # hunter axes, metres, hips at 0
            ids = bone_ids(arm, roles)
            jw = {k: self.basis.T @ p + j['hips'] for k, p in self.src.items()}
            objs = skin_objects(context, arm, selected_only)
            if not objs:
                raise ExportError('No visible meshes use armature %s' % arm.name)
            log('armature %s: %d bones, %d meshes' % (arm.name, len(arm.data.bones), len(objs)))
            self.geoms = [extract(o, arm, ids, self.basis, jw, log) for o in objs]
        finally:
            arm.data.pose_position = old_pose
            context.view_layer.update()
        self._materials(tex_size)

    def _materials(self, size):
        self.textures, self.materials, tex_key, mat_index = [], [], {}, {}
        for g in self.geoms:
            g['matmap'] = {}
            for slot, mat in enumerate(g['materials'] or [None]):
                key = mat.name if mat else '(none)'
                if key not in mat_index:
                    img, col = material_colour(mat)
                    if img is None and (not self.untextured or col[3] < 0.3 or _GLASS.search(key)):
                        # importers often drop transparency: an untextured lens comes in as opaque white
                        self.log('  material %s: no colour texture, left out' % key)
                        mat_index[key] = None
                    else:
                        if img is None:
                            self.log('  material %s: no colour texture, flat colour %s' % (
                                key, '#%02x%02x%02x' % tuple(int(round(c * 255)) for c in col[:3])))
                        tk = ('img', img.name) if img is not None else ('col',) + tuple(round(c, 3) for c in col)
                        if tk not in tex_key:
                            px = None
                            if img is not None:
                                try:
                                    px = image_rgba(img, size)
                                except RuntimeError:
                                    self.log('  material %s: texture %s could not be loaded (missing file?), using '
                                             'its flat colour. File > External Data > Find Missing Files can fix '
                                             'the path.' % (key, img.filepath or img.name))
                            if px is None:
                                px = solid_rgba(col)
                            alpha = bool((px[..., 3] < 128).mean() > 0.002)
                            tex_key[tk] = len(self.textures)
                            self.textures.append((px, alpha))
                        ti = tex_key[tk]
                        mat_index[key] = len(self.materials)
                        self.materials.append((key, 'alpha' if self.textures[ti][1] else 'opaque', ti))
                g['matmap'][slot] = mat_index[key]

    def fitted(self, sex, scale_mult=1.0):
        body = self.game.model(sex, 'body')
        tgt = F.bone_world(body)
        scale = fit.auto_scale(self.src, tgt) * scale_mult
        maps, _ = fit.segment_maps(self.src, tgt, scale, self.neck)
        meshes = []
        for g in self.geoms:
            pos, nrm = fit.apply(g['pos'], g['lv'], g['cn'], g['vb'], g['vw'], maps, scale)
            for slot, mi in g['matmap'].items():
                if mi is None:
                    continue
                sel = g['tm'] == slot
                if not sel.any():
                    continue
                corners = g['tl'][sel].ravel()
                key = np.concatenate([g['lv'][corners][:, None], np.round(g['uv'][corners] * 8192).astype(np.int64),
                                      np.round(nrm[corners] * 1024).astype(np.int64)], 1)
                _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
                c = corners[first]
                tris = inv.ravel().reshape(-1, 3)
                vid = g['lv'][c]
                for idx, tr in _split_65k(tris, len(c)):
                    meshes.append((mi, pos[vid[idx]], nrm[c[idx]], g['uv'][c[idx]], g['vb'][vid[idx]],
                                   g['vw'][vid[idx]], tr))
        if not meshes:
            raise ExportError('Nothing to export: every material was left out')
        self.log('%s hunter: scale %.1f, %d meshes, %d vertices, %d triangles' % (
            'female' if sex == 'f' else 'male', scale, len(meshes), sum(len(m[1]) for m in meshes),
            sum(len(m[6]) for m in meshes)))
        return body, meshes

    def write(self, out_dir, name, sex, scale_mult=1.0):
        """writes '<out_dir>/<name> (F|M)/romfs/...' and returns that folder."""
        body, meshes = self.fitted(sex, scale_mult)
        tpl = self.game.templates()
        base = 'player\\mod\\%s\\pl%03d\\%s_' % (sex, ARMOR_NO, sex)
        tex_paths = ['%sbody%03d_%02d_BM' % (base, ARMOR_NO, i) for i in range(len(self.textures))]
        mat_names = ['XfB__m00_%s_body%03d_%02d_' % (sex, ARMOR_NO, i) for i in range(len(self.materials))]
        mrl = F.mrl_build(tpl, [(mat_names[i], k, ti + 1) for i, (_, k, ti) in enumerate(self.materials)], tex_paths)
        entries = [(p, F.T_TEX, F.tex_encode(px, 'bc3' if alpha else 'bc1'))
                   for (px, alpha), p in zip(self.textures, tex_paths)]
        entries += [('%sbody%03d' % (base, ARMOR_NO), F.T_MRL, mrl),
                    ('%sbody%03d' % (base, ARMOR_NO), F.T_MOD, F.mod_build(body, mat_names, meshes))]
        folder = os.path.join(bpy.path.abspath(out_dir), '%s (%s)' % (name, sex.upper()))
        arcdir = os.path.join(folder, 'romfs', 'nativeNX', 'arc', 'player', 'com', sex, '%03d' % ARMOR_NO)
        os.makedirs(arcdir, exist_ok=True)
        with open(os.path.join(arcdir, 'body.arc'), 'wb') as f:
            f.write(F.arc_build(entries))
        grey = F.tex_encode(solid_rgba((0.5, 0.5, 0.5, 1.0)), 'bc1')
        for part in PARTS:                       # invisible stand-ins: the real armor never shows
            if part == 'body':
                continue
            m = self.game.model(sex, part)
            bid = m['bone_list'][0]['index']
            P = F.bone_world(m)[bid]
            pos = np.array([P, P + [0.001, 0, 0], P + [0, 0.001, 0]])
            mod = F.mod_build(m, ['XfB__m00_hide_'], [(0, pos, np.array([[0, 0, 1.0]] * 3), np.zeros((3, 2)),
                                                       np.full((3, 4), bid), np.array([[1.0, 0, 0, 0]] * 3),
                                                       np.array([[0, 1, 2]]))])
            p = '%s%s%03d' % (base, part, ARMOR_NO)
            ents = [(p + '_BM', F.T_TEX, grey),
                    (p, F.T_MRL, F.mrl_build(tpl, [('XfB__m00_hide_', 'opaque', 1)], [p + '_BM'])),
                    (p, F.T_MOD, mod)]
            if part == 'helm':
                ents.append((p, F.T_XFS, self.game.helm_xfs(sex)))
            with open(os.path.join(arcdir, part + '.arc'), 'wb') as f:
                f.write(F.arc_build(ents))
        self.log('wrote %s' % folder)
        return folder

# ------------------------------------------------------------------------------------------ preview


def preview(context, skin, sex, scale_mult=1.0):
    """adds the fitted model and the hunter's own body (grey) to a 'MHGU Skin Preview' collection."""
    body, meshes = skin.fitted(sex, scale_mult)
    name = 'MHGU Skin Preview'
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        context.scene.collection.children.link(col)
    for o in list(col.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    origin = np.array(skin.arm.matrix_world.translation) + np.array([1.5, 0, 0])
    mats = []
    for i, (px, alpha) in enumerate(skin.textures):
        im = bpy.data.images.new('MHGU preview %d' % i, px.shape[1], px.shape[0], alpha=True)
        im.pixels.foreach_set((px[::-1].astype(np.float32) / 255).ravel())
        im.pack()                                          # kept in the .blend when it is saved
        mt = bpy.data.materials.new('MHGU preview %d' % i)
        mt.use_nodes = True
        bsdf = next(n for n in mt.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        tn = mt.node_tree.nodes.new('ShaderNodeTexImage')
        tn.image = im
        mt.node_tree.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
        mats.append(mt)

    def add(label, P, T, uv=None, mat=None, offset=(0, 0, 0)):
        me = bpy.data.meshes.new(label)
        Pb = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1) / 100.0 + origin + offset
        me.from_pydata(Pb.tolist(), [], T.tolist())
        if uv is not None:
            me.uv_layers.new().data.foreach_set('uv', uv[T.ravel()].astype(np.float32).ravel())
        if mat is not None:
            me.materials.append(mat)
        ob = bpy.data.objects.new(label, me)
        col.objects.link(ob)
        return ob
    for i, (mi, pos, nrm, uv, ids, w, tris) in enumerate(meshes):
        add('skin %02d' % i, pos, tris, uv, mats[skin.materials[mi][2]])
    P, T = F.mod_mesh_arrays(body)
    add('hunter body', P, T, offset=(1.2, 0, 0))
    return col
