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
    'head': 'head', 'head1': 'head', '頭': 'head',
    'shoulder': 'shoulder', 'clavicle': 'shoulder', 'collar': 'shoulder', 'collarbone': 'shoulder', '肩': 'shoulder',
    'upperarm': 'upper_arm', 'arm': 'upper_arm', '腕': 'upper_arm',
    'lowerarm': 'lower_arm', 'forearm': 'lower_arm', 'elbow': 'lower_arm', 'ひじ': 'lower_arm',
    'hand': 'hand', 'wrist': 'hand', '手首': 'hand',
    'upperleg': 'upper_leg', 'upleg': 'upper_leg', 'thigh': 'upper_leg', '足': 'upper_leg',
    'lowerleg': 'lower_leg', 'shin': 'lower_leg', 'calf': 'lower_leg', 'knee': 'lower_leg', 'ひざ': 'lower_leg',
    'foot': 'foot', 'ankle': 'foot', '足首': 'foot',
    'leg': 'leg',               # Mixamo: lower leg (next to 'UpLeg'); older Unity rigs: upper leg
    # XNALara / XPS: 'root hips', 'spine lower', 'arm left shoulder 2', 'leg right knee' ...
    'roothips': 'hips', 'spinelower': 'spine', 'spinemiddle': 'chest', 'spineupper': 'upper_chest',
    'headnecklower': 'neck', 'shoulder1': 'shoulder', 'shoulder2': 'upper_arm',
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
    m = re.match(r'^(?:arm|leg)[ _.\-](left|right|l|r)[ _.\-](.+)$', low)      # XPS 'arm left elbow'
    if m:
        side, low = m.group(1)[0], m.group(2)
    elif re.match(r'^(left|right)[ _.\-]?(.*)$', low):
        m = re.match(r'^(left|right)[ _.\-]?(.*)$', low)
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


def structural_map(geo, mass=None):
    """Find the humanoid bones by shape, for rigs whose names say nothing ('Bone10' ... from game rips).
    geo: {bone: (parent or None, head position (3,) in world space)}. Needs a standing humanoid in T- or A-pose.
    mass: {bone: total skin weight on it} (optional): picks the head (the face sits on it) over hair roots.
    -> ({role: bone}, [notes])"""
    if len(geo) < 15:
        return {}, ['too few bones to find a body by shape']
    roots0 = [n for n, (p, _) in geo.items() if p is None]
    if len(roots0) > 1:              # several roots (Unity FBX: the Hips bone became the armature object):
        geo = dict(geo)              # join them under a virtual root at their centre
        centre0 = np.mean([np.asarray(geo[r][1], np.float64) for r in roots0], 0)
        for r in roots0:
            geo[r] = (_VROOT, geo[r][1])
        geo[_VROOT] = (None, centre0)
    names = list(geo)
    P = {n: np.asarray(geo[n][1], np.float64) for n in names}
    children = {}
    for n in names:
        children.setdefault(geo[n][0], []).append(n)
    roots = children.get(None, [])
    allp = np.array([P[n] for n in names])
    ext = allp.max(0) - allp.min(0)
    # up: the larger of the Z / Y extents (X is the arm span in Blender's usual import), pointing to where most
    # bones are (head, face, hair and fingers sit above the hips)
    ax = 2 if ext[2] >= ext[1] else 1
    up = np.zeros(3)
    up[ax] = 1.0
    root = max(roots, key=lambda r: len(_desc(r, children)))
    if (allp[:, ax] > P[root][ax]).mean() < 0.5:
        up = -up
    h = allp @ up
    floor, top = h.min(), h.max()
    H = top - floor

    def height(n):
        return (P[n] @ up - floor) / H

    sub_min, sub_max, sub_n = {}, {}, {}

    def stats(n):
        if n not in sub_min:
            hs = [height(n)]
            k = 1
            for c in children.get(n, []):
                stats(c)
                hs += [sub_min[c], sub_max[c]]
                k += sub_n[c]
            sub_min[n], sub_max[n], sub_n[n] = min(hs), max(hs), k
        return sub_min[n]
    for r in roots:
        stats(r)
    # spine chain: from the root, always into the child that reaches highest
    chain, n = [], root
    while True:
        chain.append(n)
        up_kids = [c for c in children.get(n, []) if sub_max[c] > height(n) + 0.02]
        if not up_kids:
            break
        n = max(up_kids, key=lambda c: (sub_max[c], sub_n[c]))
    # legs: subtrees hanging off the root's side of the chain that reach the floor. Both legs can hang from one
    # pelvis bone: follow single floor-reaching children down to where they split.
    def split(c):
        n = c
        while True:
            kids = [k for k in children.get(n, []) if sub_min[k] < 0.08]
            if len(kids) >= 2:
                return kids
            if len(kids) == 1 and np.linalg.norm(lateral(kids[0])) < 0.03 * H:
                n = kids[0]
                continue
            return [c]
    centre = P[chain[len(chain) // 2]]

    def lateral(n):
        d = P[n] - centre
        return d - up * (d @ up)
    leg_starts = []
    for b in chain[:max(1, len(chain) // 2)]:
        for c in children.get(b, []):
            if c not in chain and sub_min[c] < 0.08:
                leg_starts += [(b, k) for k in split(c)]

    def walk(start, key):
        out, n = [], start
        while n is not None:
            out.append(n)
            kids = children.get(n, [])
            n = max(kids, key=key) if kids else None
        return out
    legs = []
    for b, c in leg_starts:
        lc = walk(c, lambda k: (-sub_min[k], sub_n[k]))       # down the lowest-reaching child
        lc = [x for x in lc if np.linalg.norm(lateral(x)) > 0.02 * H or height(x) < 0.4] or lc
        legs.append((b, lc))
    notes = []
    if len(legs) < 2:
        return {}, ['could not find two legs by shape']
    # forward: the way the feet point (toes in front of the ankles); left = up x forward
    fwd = np.zeros(3)
    for b, lc in legs:
        ank = next((x for x in lc if height(x) < 0.12), lc[-1])
        tip = lc[-1]
        d = P[tip] - P[ank]
        fwd += d - up * (d @ up)
    if np.linalg.norm(fwd) < 1e-6 * H:
        fwd = np.array([0.0, -1.0, 0.0]) if ax == 2 else np.array([0.0, 0.0, 1.0])
        notes.append('feet show no direction: assumed the model faces -Y')
    fwd /= np.linalg.norm(fwd)
    left = np.cross(up, fwd)

    def sideways(n):                 # distance along the left-right axis (hair and capes trail backwards)
        return abs(lateral(n) @ left)

    def side_reach(n):
        return max(sideways(x) for x in _desc(n, children) + [n])
    arms_roots = []
    for b in chain:
        for c in children.get(b, []):
            if c not in chain and side_reach(c) > 0.28 * H and sub_min[c] > 0.35:
                arms_roots.append((b, c))

    def side_of(n):
        return 'l' if lateral(n) @ left > 0 else 'r'
    roles = {}
    by_side = {}

    def leg_score(lc):               # a leg reaches the floor in a few long bones; cloth chains in many short ones
        down = [x for x in lc if height(x) >= 0.12]
        return (height(lc[0]) - 0.12) / max(1, len(down) - 1)
    for b, lc in legs:
        s = side_of(lc[-1])
        if s not in by_side or leg_score(lc) > leg_score(by_side[s][1]):
            by_side[s] = (b, lc)
    if set(by_side) != {'l', 'r'}:
        return {}, ['found legs on one side only']
    for s, (b, lc) in by_side.items():
        hip = lc[0]
        ankle = next((x for x in lc if height(x) < 0.12), lc[-2] if len(lc) > 2 else lc[-1])
        i_a = lc.index(ankle)
        mid = (height(hip) + height(ankle)) / 2
        knee = min(lc[1:i_a] or [lc[0]], key=lambda x: abs(height(x) - mid))
        roles['upper_leg_' + s], roles['lower_leg_' + s], roles['foot_' + s] = hip, knee, ankle
    hips_bone = max((b for b, _ in by_side.values()), key=chain.index)
    roles['hips'] = hips_bone
    arm_side = {}
    for b, c in arms_roots:
        s = side_of(max(_desc(c, children) + [c], key=sideways))
        if s not in arm_side or side_reach(c) > side_reach(arm_side[s][1]):
            arm_side[s] = (b, c)
    if set(arm_side) != {'l', 'r'}:
        return {}, ['found arms on one side only']
    for s, (b, c) in arm_side.items():
        ac = walk(c, lambda k: (side_reach(k), sub_n[k]))
        # wrist: the first bone that fans out into three or more fingers; else at 85 % of the reach
        reach = max(sideways(x) for x in ac)

        def fingers(x):              # branches that reach well past the joint (helper bones stay near it)
            return sum(1 for k in children.get(x, []) if side_reach(k) - sideways(x) > 0.03 * H)
        cand = [(fingers(x), -i, x) for i, x in enumerate(ac) if sideways(x) >= 0.6 * reach and fingers(x) >= 3]
        wrist = max(cand)[2] if cand else next(x for x in ac if sideways(x) >= 0.85 * reach)
        iw = ac.index(wrist)
        before = [x for x in ac[:iw] if sideways(x) > 0.05 * H]
        best = None
        for i, u in enumerate(before):                 # upper arm about 1.15 x the forearm
            for e in before[i + 1:]:
                a, f = np.linalg.norm(P[e] - P[u]), np.linalg.norm(P[wrist] - P[e])
                if f < 0.04 * H or a < 0.04 * H:
                    continue
                score = abs(math.log(a / f) - math.log(1.15))
                if best is None or score < best[0]:
                    best = (score, u, e)
        if best is None:
            return {}, ['could not find the elbows by shape']
        _, ua, el = best
        roles['upper_arm_' + s], roles['lower_arm_' + s], roles['hand_' + s] = ua, el, wrist
        iu = ac.index(ua)
        if iu > 0:
            roles['shoulder_' + s] = ac[iu - 1]
    chest = min((b for b, _ in arm_side.values()), key=chain.index)
    ic = chain.index(chest)
    roles['chest'] = chest
    roles['spine'] = chain[chain.index(hips_bone) + 1] if chain.index(hips_bone) + 1 < ic else chest
    # head: above the shoulders, near the centre line, the bone with the most children (eyes, jaw, hair roots)
    shoulder_h = max(height(roles['upper_arm_l']), height(roles['upper_arm_r']))
    arm_bones = {x for _, c in arm_side.values() for x in _desc(c, children) + [c]}
    above = [x for x in _desc(chest, children) if x not in arm_bones and height(x) > shoulder_h
             and sideways(x) < 0.05 * H]
    if above:
        if mass:
            head = max(above, key=lambda x: (mass.get(x, 0.0), len(children.get(x, []))))
        else:
            head = max(above, key=lambda x: (len(children.get(x, [])), -height(x)))
        roles['head'] = head
        path, x = [], geo[head][0]
        while x is not None and x != chest:
            path.append(x)
            x = geo[x][0]
        if path:
            roles['neck'] = path[-1]                  # the first bone above the chest towards the head
    if 'head' not in roles:
        return {}, ['could not find the head by shape']
    notes.append('bones found by shape (the names gave no clue): check them in the Bones panel')
    return {r: b for r, b in roles.items() if b != _VROOT}, notes


_VROOT = '\0root'


def _desc(n, children):
    out, todo = [], list(children.get(n, []))
    while todo:
        x = todo.pop()
        out.append(x)
        todo += children.get(x, [])
    return out


def auto_map(bones, vrm=None, geo=None, mass=None):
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
    required = [r for r in ROLES if r not in OPTIONAL and r != 'hips']
    if geo is not None and any(r not in roles for r in required):
        shape, notes = structural_map(geo, mass)
        if shape and all(r in shape for r in required):
            named = {k: v for k, v in roles.items() if k in required}
            # names win where they exist, unless too few were found to be trusted on their own
            roles = dict(shape) if len(named) < len(required) // 2 else {**shape, **roles}
        warn += notes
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


def _even_torso(src, tgt):
    """The torso stretches as one piece: the model's chest joint is put where the hunter's sits between spine and
    neck (about 40 % up). Rigs put their 'chest' anywhere from mid-torso to where the arms attach (Raven: 87 %),
    and stretching spine and chest separately then squashes the waist and stretches the upper chest (x0.6 / x2.5)."""
    src = dict(src)
    a, b = np.linalg.norm(tgt[2] - tgt[1]), np.linalg.norm(tgt[3] - tgt[2])
    src[2] = src[1] + a / (a + b) * (src[3] - src[1])
    return src


def auto_scale(src, tgt):
    """overall size: the length-weighted geometric mean of hunter / model segment lengths. It sets only the size:
    the torso-to-leg ratio follows the hunter's joint heights whatever the size."""
    src = _even_torso(src, tgt)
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
    src = _even_torso({k: scale * p for k, p in src_m.items()}, tgt)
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
