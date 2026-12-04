# SPDX-License-Identifier: GPL-3.0-or-later
"""Fitting a humanoid model onto the MHGU hunter skeleton.

Hunter skeleton (player bone ids, T-pose, Y up, +Z forward, +X = the hunter's left, units ~cm):
  0 hips, 1 spine, 2 chest, 3 neck, 4 head, 5-8 left shoulder / upper arm / forearm / hand, 9-12 the right,
  14-16 left thigh / shin / foot, 17-19 the right. There are no finger, toe, hair or cloth bones: every other bone
  of the model follows its nearest mapped ancestor.

The fit: one global scale, then per hunter bone an affine map that moves the model's joint onto the hunter's.
  - arms and legs: rotate the segment onto the hunter's direction (A-pose arms become T-pose) and stretch it
    to the hunter's length; hands and feet turn with their forearm / shin
  - spine, chest, neck: a stretch + shear along the segment, so the torso stays upright
  - hips (pelvis, skirt): follow the hip joints; head: only moves
Vertices blend these maps through their weights, so the game's animations bend the model at the hunter's joints.
"""
import math
import re

import numpy as np

ROLES = ['hips', 'spine', 'chest', 'upper_chest', 'neck', 'head',
         'shoulder_l', 'upper_arm_l', 'lower_arm_l', 'hand_l',
         'shoulder_r', 'upper_arm_r', 'lower_arm_r', 'hand_r',
         'upper_leg_l', 'lower_leg_l', 'foot_l', 'upper_leg_r', 'lower_leg_r', 'foot_r']
OPTIONAL = {'upper_chest', 'shoulder_l', 'shoulder_r', 'chest', 'neck'}
ROLE_ID = {'hips': 0, 'spine': 1, 'chest': 2, 'upper_chest': 2, 'neck': 3, 'head': 4,
           'shoulder_l': 5, 'upper_arm_l': 6, 'lower_arm_l': 7, 'hand_l': 8,
           'shoulder_r': 9, 'upper_arm_r': 10, 'lower_arm_r': 11, 'hand_r': 12,
           'upper_leg_l': 14, 'lower_leg_l': 15, 'foot_l': 16, 'upper_leg_r': 17, 'lower_leg_r': 18, 'foot_r': 19}
ROLE_LABEL = {'hips': 'Hips', 'spine': 'Spine', 'chest': 'Chest', 'upper_chest': 'Upper Chest', 'neck': 'Neck',
              'head': 'Head', 'shoulder_l': 'Shoulder L', 'upper_arm_l': 'Upper Arm L', 'lower_arm_l': 'Forearm L',
              'hand_l': 'Hand L', 'shoulder_r': 'Shoulder R', 'upper_arm_r': 'Upper Arm R',
              'lower_arm_r': 'Forearm R', 'hand_r': 'Hand R', 'upper_leg_l': 'Thigh L', 'lower_leg_l': 'Shin L',
              'foot_l': 'Foot L', 'upper_leg_r': 'Thigh R', 'lower_leg_r': 'Shin R', 'foot_r': 'Foot R'}
SEG = {1: 2, 2: 3, 3: 4, 5: 6, 6: 7, 7: 8, 9: 10, 10: 11, 11: 12, 14: 15, 15: 16, 17: 18, 18: 19}
LIMB = {5, 6, 7, 9, 10, 11, 14, 15, 17, 18}          # rotated onto the hunter's direction
INHERIT = {8: 7, 12: 11, 16: 15, 19: 18}              # hands / feet turn with their parent segment

# VRM humanoid names -> roles
VRM_ROLE = {'hips': 'hips', 'spine': 'spine', 'chest': 'chest', 'upperChest': 'upper_chest', 'neck': 'neck',
            'head': 'head', 'leftShoulder': 'shoulder_l', 'leftUpperArm': 'upper_arm_l',
            'leftLowerArm': 'lower_arm_l', 'leftHand': 'hand_l', 'rightShoulder': 'shoulder_r',
            'rightUpperArm': 'upper_arm_r', 'rightLowerArm': 'lower_arm_r', 'rightHand': 'hand_r',
            'leftUpperLeg': 'upper_leg_l', 'leftLowerLeg': 'lower_leg_l', 'leftFoot': 'foot_l',
            'rightUpperLeg': 'upper_leg_r', 'rightLowerLeg': 'lower_leg_r', 'rightFoot': 'foot_r'}

# ------------------------------------------------------------------------------------- name heuristics

_PREFIX = re.compile(r'^(mixamorig\d*[:_]|j_bip_[clr]_|j_[clr]_|j_|bip0*1[ _]?|def[-_.]|org[-_.]|cc_base_|'
                     r'valvebiped\.bip01_|armature[|_]|skeleton[|_]|rig[|_])', re.I)
_SKIP = re.compile(r'(twist|roll|ik|pole|target|end|tip|helper|phys|jiggle|offset|null|nub|share|'
                   r'proxy|ctrl|control|mch|const|adj|sub|dummy|_t$)', re.I)
# core name -> role (without side); checked as whole cores after prefix / side removal
_CORE = {
    'hips': 'hips', 'hip': 'hips', 'pelvis': 'hips', '下半身': 'hips', 'センター': None,
    'spine': 'spine', 'spine0': 'spine', 'spine00': 'spine', '上半身': 'spine',
    'chest': 'chest', 'spine1': 'chest', 'spine01': 'chest', '上半身2': 'chest',
    'upperchest': 'upper_chest', 'spine2': 'upper_chest', 'spine02': 'upper_chest', 'chest2': 'upper_chest',
    '上半身3': 'upper_chest',
    'neck': 'neck', 'neck1': 'neck', 'neck01': 'neck', '首': 'neck',
    'head': 'head', '頭': 'head',
    'shoulder': 'shoulder', 'clavicle': 'shoulder', 'collar': 'shoulder', 'collarbone': 'shoulder', '肩': 'shoulder',
    'upperarm': 'upper_arm', 'arm': 'upper_arm', '腕': 'upper_arm',
    'lowerarm': 'lower_arm', 'forearm': 'lower_arm', 'elbow': 'lower_arm', 'ひじ': 'lower_arm',
    'hand': 'hand', 'wrist': 'hand', '手首': 'hand',
    'upperleg': 'upper_leg', 'upleg': 'upper_leg', 'thigh': 'upper_leg', '足': 'upper_leg',
    'lowerleg': 'lower_leg', 'shin': 'lower_leg', 'calf': 'lower_leg', 'knee': 'lower_leg', 'ひざ': 'lower_leg',
    'foot': 'foot', 'ankle': 'foot', '足首': 'foot',
    'leg': 'leg',               # Mixamo: lower leg (next to 'UpLeg'); older Unity rigs: upper leg
}
_SIDED = {'shoulder', 'upper_arm', 'lower_arm', 'hand', 'upper_leg', 'lower_leg', 'foot', 'leg'}


def _side_and_core(name):
    s = name.strip()
    side = None
    if s.startswith('左'):
        side, s = 'l', s[1:]
    elif s.startswith('右'):
        side, s = 'r', s[1:]
    m = re.match(r'^j_(?:bip_)?([lr])_', s, re.I)           # VRM 'J_Bip_L_UpperArm'
    if m:
        side = m.group(1).lower()
    s = _PREFIX.sub('', s)
    low = s.lower()
    m = re.match(r'^(left|right)[ _.\-]?(.*)$', low)
    if m:
        side, low = m.group(1)[0], m.group(2)
    else:
        m = re.match(r'^(.*?)[ _.\-](l|r|left|right)$', low)
        if m:
            side, low = m.group(2)[0], m.group(1)
        else:
            m = re.match(r'^(l|r)[ _.\-](.*)$', low)
            if m:
                side, low = m.group(1), m.group(2)
            else:
                m = re.match(r'^(.*[a-z])(l|r)$', low)        # 'UpperArmL', 'ThighR' (only for sided cores)
                if m and re.sub(r'[ _.\-]', '', m.group(1)) in ('upperarm', 'lowerarm', 'forearm', 'hand', 'thigh',
                                                               'upperleg', 'lowerleg', 'shin', 'calf', 'foot',
                                                               'shoulder', 'clavicle', 'arm', 'leg', 'upleg'):
                    side, low = m.group(2), m.group(1)
    core = re.sub(r'[ _.\-]', '', low)
    return side, core


def auto_map(bones, vrm=None):
    """bones: {name: (parent name or None, depth)}. vrm: {vrm humanoid name: bone name} if the model has
    VRM humanoid data. -> ({role: bone name}, [warnings])"""
    roles, warn = {}, []
    if vrm:
        for k, b in vrm.items():
            r = VRM_ROLE.get(k)
            if r and b in bones:
                roles[r] = b
    cand = {}
    has_upleg = any(_side_and_core(n)[1] == 'upleg' for n in bones)
    for name, (parent, depth) in bones.items():
        if _SKIP.search(_side_and_core(name)[1]):
            continue
        side, core = _side_and_core(name)
        role = _CORE.get(core)
        if role is None:
            continue
        if role == 'leg':
            role = 'lower_leg' if has_upleg else 'upper_leg'
        if role in _SIDED or role == 'leg':
            if side is None:
                continue
            role = '%s_%s' % (role, side)
        elif side is not None:
            continue
        cand.setdefault(role, []).append((depth, name))
    for role, lst in cand.items():
        if role not in roles:
            roles[role] = sorted(lst)[0][1]              # the one nearest the root
    # structural fallback: a chain bone with an odd name ('Head_Dummy') is the previous bone's biggest child
    children, size = {}, {}
    for name, (parent, depth) in bones.items():
        children.setdefault(parent, []).append(name)

    def subtree(n):
        if n not in size:
            size[n] = 1 + sum(subtree(c) for c in children.get(n, []))
        return size[n]
    chain = [('neck', 'head')] + [(a + s, b + s) for s in ('_l', '_r') for a, b in
                                  (('upper_arm', 'lower_arm'), ('lower_arm', 'hand'),
                                   ('upper_leg', 'lower_leg'), ('lower_leg', 'foot'))]
    for prev, role in chain:
        if role not in roles and prev in roles and children.get(roles[prev]):
            roles[role] = max(children[roles[prev]], key=subtree)
    if 'spine' not in roles and 'chest' in roles:        # Unreal-style spine_01 / spine_02 / spine_03
        roles['spine'] = roles.pop('chest')
        if 'upper_chest' in roles:
            roles['chest'] = roles.pop('upper_chest')
    for r in ROLES:
        if r not in roles and r not in OPTIONAL:
            warn.append('no bone found for %s' % ROLE_LABEL[r])
    return roles, warn

# ------------------------------------------------------------------------------------- orientation


def body_basis(joint):
    """3x3 rows (left, up, forward) from the model's joints (Blender world space): maps world -> hunter axes."""
    up = joint['head'] - joint['hips']
    up /= np.linalg.norm(up)
    left = (joint['upper_arm_l'] - joint['upper_arm_r']) + (joint['upper_leg_l'] - joint['upper_leg_r'])
    left -= up * (left @ up)
    left /= np.linalg.norm(left)
    fwd = np.cross(left, up)
    return np.stack([left, up, fwd])


def source_joints(joint, basis):
    """hunter id -> model joint in hunter axes (metres, hips at the origin). Missing optional bones are
    put where they would be."""
    def j(r):
        return basis @ (joint[r] - joint['hips'])
    s = {0: j('hips'), 1: j('spine'), 4: j('head')}
    for side, base in (('l', 5), ('r', 9)):
        s[base + 1], s[base + 2], s[base + 3] = j('upper_arm_' + side), j('lower_arm_' + side), j('hand_' + side)
    for side, base in (('l', 14), ('r', 17)):
        s[base], s[base + 1], s[base + 2] = j('upper_leg_' + side), j('lower_leg_' + side), j('foot_' + side)
    s[3] = j('neck') if 'neck' in joint else s[1] + (s[4] - s[1]) * 0.8
    s[2] = j('chest') if 'chest' in joint else (s[1] + s[3]) / 2
    for side, base in (('l', 5), ('r', 9)):
        if 'shoulder_' + side in joint:
            s[base] = j('shoulder_' + side)
        else:                                            # between the chest's centre line and the upper arm
            ua = s[base + 1]
            s[base] = np.array([ua[0] * 0.3, ua[1], ua[2]])
    return s


def _rotation(a, b):
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    if c < -0.999999:
        axis = np.cross(a, [1.0, 0, 0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0, 1.0, 0])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def auto_scale(src, tgt):
    num = den = 0.0
    for a, b in SEG.items():
        ls, lt = np.linalg.norm(src[b] - src[a]), np.linalg.norm(tgt[b] - tgt[a])
        if ls > 1e-6:
            num += lt * math.log(lt / ls)
            den += lt
    return math.exp(num / den)


NECK_DEFAULT = 0.25


def segment_maps(src_m, tgt, scale, neck=NECK_DEFAULT):
    """hunter id -> (A, hs, ht): x' = A (S x - hs) + ht, with x in hunter axes (metres, hips at 0).
    neck: 0 keeps the model's own neck length (the head sits on it, a little below the hunter's head joint, which
    the game still turns the head around), 1 stretches the neck to the hunter's (head on the hunter's head joint).
    Anime models have far shorter necks than the hunter's, so 1 looks stretched (about 1.6x on the test models)."""
    src = {k: scale * p for k, p in src_m.items()}
    tgt = dict(tgt)
    ds, dt = src[4] - src[3], tgt[4] - tgt[3]
    tgt[4] = tgt[3] + ds + min(max(neck, 0.0), 1.0) * (dt - ds)
    maps = {}
    for k in tgt:
        if k not in src:
            continue
        hs, ht, A = src[k], tgt[k], np.eye(3)
        if k in SEG:
            ds, dt = src[SEG[k]] - hs, tgt[SEG[k]] - ht
            if k in LIMB:
                u = dt / np.linalg.norm(dt)
                A = (np.eye(3) + (np.linalg.norm(dt) / np.linalg.norm(ds) - 1) * np.outer(u, u)) @ _rotation(ds, dt)
            else:
                A = np.eye(3) + np.outer(dt - ds, ds) / max(ds @ ds, 1e-12)
        elif k == 0:
            hs, ht = (src[14] + src[17]) / 2, (tgt[14] + tgt[17]) / 2
        maps[k] = [A, hs, ht]
    for k, parent in INHERIT.items():
        p = parent
        ds, dt = src[SEG[p]] - src[p], tgt[SEG[p]] - tgt[p]
        maps[k][0] = _rotation(ds, dt)
    return maps, src


def apply(pos, corner_vertex, corner_normal, bone_ids, weights, maps, scale):
    """pos (n,3) hunter axes metres -> hunter model units; corner normals blended with the same maps."""
    y = scale * pos
    out = np.zeros_like(y)
    nmat = np.zeros((len(y), 3, 3))
    ninv = {k: np.linalg.inv(A).T for k, (A, _, _) in maps.items()}
    for j in range(bone_ids.shape[1]):
        w = weights[:, j]
        for k in np.unique(bone_ids[:, j]):
            sel = (bone_ids[:, j] == k) & (w > 0)
            if not sel.any():
                continue
            A, hs, ht = maps[int(k)]
            out[sel] += w[sel, None] * ((y[sel] - hs) @ A.T + ht)
            nmat[sel] += w[sel, None, None] * ninv[int(k)]
    n = np.einsum('cij,cj->ci', nmat[corner_vertex], corner_normal)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return out, n
