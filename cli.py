# SPDX-License-Identifier: GPL-3.0-or-later
"""Command-line use of MHGU Skin Exporter (no add-on install needed):

  blender -b --factory-startup --python cli.py -- MODEL --romfs ROMFS --name "My Skin" --out OUTDIR
          [--sex both|f|m] [--tex 512|1024|2048] [--size 1.0] [--neck 0.25] [--bone role=BoneName ...] [--skip-untextured]
          [--textures DIR] [--preview FILE.blend]

MODEL: .fbx, .glb / .gltf, .vrm (needs the VRM add-on: leave out --factory-startup), XNALara / XPS
(.mesh, .mesh.ascii, .xps), Valve .smd / .qc or .blend.
Every visible mesh on the model's armature is exported, with shape keys as they are set in the file.
--bone overrides one automatic bone choice; roles: hips spine chest upper_chest neck head shoulder_l upper_arm_l
lower_arm_l hand_l (and _r) upper_leg_l lower_leg_l foot_l (and _r).
--textures searches DIR (and its subfolders) for texture files the model refers to but Blender cannot find.
--preview saves a .blend with the fitted model and the hunter's body next to it, to check the fit.
"""
import argparse
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mhgu_skin_exporter import build, fit  # noqa: E402


def load(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == '.blend':
        bpy.ops.wm.open_mainfile(filepath=path)
        return
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if ext == '.fbx':
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext in ('.glb', '.gltf'):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext in ('.mesh', '.ascii', '.xps'):
        from mhgu_skin_exporter import xps
        xps.import_xps(path, bpy.context)
    elif ext in ('.smd', '.qc'):
        from mhgu_skin_exporter import smd
        smd.import_smd(path, bpy.context)
    elif ext == '.vrm':
        if not hasattr(bpy.ops.import_scene, 'vrm'):
            sys.exit('VRM import needs the "VRM format" add-on enabled (run Blender without --factory-startup)')
        bpy.ops.import_scene.vrm(filepath=path)
    else:
        sys.exit('unknown model type: %s' % ext)


class Settings:
    armature = None


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    ap = argparse.ArgumentParser(prog='cli.py')
    ap.add_argument('model')
    ap.add_argument('--romfs', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sex', default='both', choices=('both', 'f', 'm'))
    ap.add_argument('--tex', type=int, default=1024, choices=(512, 1024, 2048))
    ap.add_argument('--size', type=float, default=1.0)
    ap.add_argument('--neck', type=float, default=fit.NECK_DEFAULT, help="0 = the model's own neck length, 1 = the hunter's")
    ap.add_argument('--bone', action='append', default=[])
    ap.add_argument('--armature')
    ap.add_argument('--skip-untextured', action='store_true', help='leave out materials without a colour texture (default: flat colour)')
    ap.add_argument('--preview')
    ap.add_argument('--textures', help='folder to search for texture files the model cannot find')
    a = ap.parse_args(argv)
    load(os.path.abspath(a.model))
    if a.textures:
        bpy.ops.file.find_missing_files(directory=os.path.abspath(a.textures))
    s = Settings()
    for r in fit.ROLES:
        setattr(s, 'bone_' + r, '')
    for b in a.bone:
        role, _, name = b.partition('=')
        if role not in fit.ROLES:
            sys.exit('unknown role %s (one of: %s)' % (role, ' '.join(fit.ROLES)))
        setattr(s, 'bone_' + role, name)
    if a.armature:
        s.armature = bpy.data.objects[a.armature]
    try:
        game = build.Game(build.find_romfs(a.romfs))
        skin = build.Skin(bpy.context, game, s, False, a.tex, print, not a.skip_untextured, a.neck)
        print('bones:', ', '.join('%s=%s' % (r, skin.roles[r]) for r in fit.ROLES if r in skin.roles))
        for sex in ('fm' if a.sex == 'both' else a.sex):
            skin.write(a.out, a.name, sex, a.size)
        if a.preview:
            build.preview(bpy.context, skin, 'm' if a.sex == 'm' else 'f', a.size)
            bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.preview), copy=True)
            print('preview saved to', a.preview)
    except build.ExportError as e:
        sys.exit('error: %s' % e)


main()
