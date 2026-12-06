# SPDX-License-Identifier: GPL-3.0-or-later
"""MHGU Skin Exporter: a humanoid model in Blender -> a skin for Skin Loader (Monster Hunter Generations Ultimate).

UI: 3D View > Sidebar (N) > MHGU Skin, and File > Export > MHGU Skin (Skin Loader).
Preferences: the game's RomFS folder (bones, materials and the helm's hair table are read from it).
"""
import os
import traceback

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, PointerProperty, StringProperty
from bpy.types import AddonPreferences, Operator, Panel, PropertyGroup

from . import build, fit

SEXES = [('BOTH', 'Both', 'A female and a male version'),
         ('F', 'Female', 'Only the female hunter version'),
         ('M', 'Male', 'Only the male hunter version')]
SIZES = [('512', '512', ''), ('1024', '1024', ''), ('2048', '2048', 'Big skins may not fit the game\'s memory')]


class MHGUSkinPreferences(AddonPreferences):
    bl_idname = __package__
    romfs: StringProperty(name='Game RomFS', subtype='DIR_PATH',
                          description='Your MHGU RomFS (the folder holding nativeNX), or an MHGURecomp folder')

    def draw(self, context):
        self.layout.prop(self, 'romfs')
        self.layout.label(text='Ryujinx: right-click the game > Extract Data > RomFS. MHGURecomp: its folder.')


def _arm_poll(self, obj):
    return obj.type == 'ARMATURE'


_ann = {
    'armature': PointerProperty(name='Armature', type=bpy.types.Object, poll=_arm_poll,
                                description='Armature of the model (empty: the selected one)'),
    'skin_name': StringProperty(name='Name', default='My Skin', maxlen=26,
                                description='Shown in Skin Loader\'s list (" (F)" / " (M)" is added)'),
    'sex': EnumProperty(name='Hunter', items=SEXES, default='BOTH'),
    'tex_size': EnumProperty(name='Textures', items=SIZES, default='1024'),
    'selected_only': BoolProperty(name='Selected Only', default=False,
                                  description='Only selected meshes (default: every visible mesh on the armature)'),
    'untextured': BoolProperty(name='Untextured as Flat Colour', default=True,
                               description='Export materials without a colour texture in their flat colour. Off: '
                                           'leave them out. Glass-like names (glass, lens...) are always left out, '
                                           'since importers often turn see-through glass into opaque white'),
    'neck': FloatProperty(name='Neck Length', default=0.25, min=0.0, max=1.0, subtype='FACTOR',
                          description="0: keep the model's own neck. 1: stretch it to the hunter's (the head then "
                                      "sits exactly on the hunter's head joint; anime necks look long)"),
    'scale_mult': FloatProperty(name='Size', default=1.0, min=0.5, max=2.0,
                                description='Multiplies the automatic size (1 = proportions matched to the hunter)'),
    'output_dir': StringProperty(name='Output', subtype='DIR_PATH',
                                 description='Folder the skin folders go in, e.g. skin-loader-skins/romfs/nativeNX/arc/skins'),
}
for _r in fit.ROLES:
    _ann['bone_' + _r] = StringProperty(name=fit.ROLE_LABEL[_r])
MHGUSkinSettings = type('MHGUSkinSettings', (PropertyGroup,), {'__annotations__': _ann})


def _prefs(context):
    return context.preferences.addons[__package__].preferences


def _game(context):
    return build.Game(build.find_romfs(_prefs(context).romfs))


class MHGU_OT_detect_bones(Operator):
    bl_idname = 'mhgu_skin.detect_bones'
    bl_label = 'Detect Bones'
    bl_description = 'Fill in the bone list from the bone names (and VRM humanoid data)'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.mhgu_skin
        try:
            arm = build.pick_armature(context, s)
        except build.ExportError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        s.armature = arm
        roles, warn = fit.auto_map(build.bone_table(arm), build.vrm_humanoid(arm), build.bone_geometry(arm),
                                   build.bone_mass(context, arm))
        for r in fit.ROLES:
            setattr(s, 'bone_' + r, roles.get(r, ''))
        if warn:
            self.report({'WARNING'}, '; '.join(warn) + ' - pick them by hand')
        else:
            self.report({'INFO'}, 'Found %d bones' % len(roles))
        return {'FINISHED'}


class _Runner:
    def _run(self, context, fn):
        msgs = []

        def log(*a):
            line = ' '.join(str(x) for x in a)
            print('[MHGU Skin]', line)
            msgs.append(line)
        try:
            fn(log)
        except build.ExportError as e:
            self.report({'ERROR'}, str(e))
            return {'CANCELLED'}
        except Exception as e:                              # noqa: BLE001 - shown to the user, full trace in console
            traceback.print_exc()
            self.report({'ERROR'}, 'Export failed: %s (details in the system console)' % e)
            return {'CANCELLED'}
        for m in msgs:
            if m.startswith('wrote') or 'left out' in m:
                self.report({'INFO'}, m)
        return {'FINISHED'}


class MHGU_OT_preview(Operator, _Runner):
    bl_idname = 'mhgu_skin.preview'
    bl_label = 'Preview Fit'
    bl_description = 'Add the fitted model and the hunter\'s own body next to your model, to check the fit'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = context.scene.mhgu_skin

        def go(log):
            skin = build.Skin(context, _game(context), s, s.selected_only, int(s.tex_size), log, s.untextured, s.neck)
            build.preview(context, skin, 'm' if s.sex == 'M' else 'f', s.scale_mult)
        return self._run(context, go)


class MHGU_OT_export(Operator, _Runner):
    bl_idname = 'mhgu_skin.export'
    bl_label = 'Export MHGU Skin'
    bl_description = 'Write the skin folders for Skin Loader'
    directory: StringProperty(subtype='DIR_PATH')
    filter_folder: BoolProperty(default=True, options={'HIDDEN'})

    def invoke(self, context, event):
        s = context.scene.mhgu_skin
        if s.output_dir and not self.directory:
            self.directory = s.output_dir
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def draw(self, context):
        s = context.scene.mhgu_skin
        col = self.layout.column()
        for p in ('skin_name', 'sex', 'tex_size', 'selected_only', 'untextured', 'scale_mult', 'neck'):
            col.prop(s, p)
        col.label(text='Bones: 3D View sidebar > MHGU Skin')

    def execute(self, context):
        s = context.scene.mhgu_skin
        out = self.directory or s.output_dir
        if not out:
            self.report({'ERROR'}, 'Choose an output folder')
            return {'CANCELLED'}
        s.output_dir = out
        name = s.skin_name.strip() or 'My Skin'
        if any(c in name for c in '\\/:*?"<>|'):
            self.report({'ERROR'}, 'The name cannot contain \\ / : * ? " < > |')
            return {'CANCELLED'}

        def go(log):
            skin = build.Skin(context, _game(context), s, s.selected_only, int(s.tex_size), log, s.untextured, s.neck)
            sexes = {'BOTH': 'fm', 'F': 'f', 'M': 'm'}[s.sex]
            for sex in sexes:
                skin.write(out, name, sex, s.scale_mult)
        return self._run(context, go)


class MHGU_PT_panel(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'MHGU Skin'
    bl_label = 'MHGU Skin'

    def draw(self, context):
        s = context.scene.mhgu_skin
        lay = self.layout
        if not _prefs(context).romfs:
            box = lay.box()
            box.label(text='Set the game RomFS first:', icon='ERROR')
            box.operator('preferences.addon_show', text='Open Preferences').module = __package__
        lay.prop(s, 'armature')
        lay.prop(s, 'skin_name')
        row = lay.row()
        row.prop(s, 'sex', expand=True)
        lay.prop(s, 'tex_size')
        lay.prop(s, 'scale_mult')
        lay.prop(s, 'neck')
        lay.prop(s, 'selected_only')
        lay.prop(s, 'untextured')
        lay.prop(s, 'output_dir')
        row = lay.row(align=True)
        row.operator('mhgu_skin.preview', icon='HIDE_OFF')
        row.operator('mhgu_skin.export', icon='EXPORT')


class MHGU_PT_bones(Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'MHGU Skin'
    bl_label = 'Bones'
    bl_parent_id = 'MHGU_PT_panel'

    def draw(self, context):
        s = context.scene.mhgu_skin
        lay = self.layout
        lay.operator('mhgu_skin.detect_bones', icon='BONE_DATA')
        arm = s.armature
        col = lay.column(align=True)
        for r in fit.ROLES:
            if arm is not None:
                col.prop_search(s, 'bone_' + r, arm.data, 'bones', text=fit.ROLE_LABEL[r] + (' (optional)' if r in fit.OPTIONAL else ''))
            else:
                col.prop(s, 'bone_' + r)
        lay.label(text='Empty fields use the automatic guess')


class MHGU_OT_import_xps(Operator):
    bl_idname = 'mhgu_skin.import_xps'
    bl_label = 'Import XNALara / XPS'
    bl_description = 'Import an XNALara / XPS model (.mesh, .mesh.ascii, .xps) with its bones, weights and textures'
    bl_options = {'REGISTER', 'UNDO'}
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default='*.mesh;*.ascii;*.xps', options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from . import xps
        try:
            arm = xps.import_xps(self.filepath, context)
        except Exception as e:                              # noqa: BLE001
            traceback.print_exc()
            self.report({'ERROR'}, 'Could not read %s: %s' % (os.path.basename(self.filepath), e))
            return {'CANCELLED'}
        context.scene.mhgu_skin.armature = arm
        return {'FINISHED'}


class MHGU_OT_import_smd(Operator):
    bl_idname = 'mhgu_skin.import_smd'
    bl_label = 'Import Valve SMD / QC'
    bl_description = ('Import a Valve Source model: an .smd, or a .qc with every model part it lists, with bones, '
                      'weights and textures (PNG / TGA; VTF needs converting first)')
    bl_options = {'REGISTER', 'UNDO'}
    filepath: StringProperty(subtype='FILE_PATH')
    filter_glob: StringProperty(default='*.smd;*.qc', options={'HIDDEN'})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {'RUNNING_MODAL'}

    def execute(self, context):
        from . import smd
        notes = []
        try:
            arm = smd.import_smd(self.filepath, context, notes.append)
        except Exception as e:                              # noqa: BLE001
            traceback.print_exc()
            self.report({'ERROR'}, 'Could not read %s: %s' % (os.path.basename(self.filepath), e))
            return {'CANCELLED'}
        for n in notes:
            print('[MHGU Skin]', n)
            if 'not' in n:
                self.report({'WARNING'}, n)
        context.scene.mhgu_skin.armature = arm
        return {'FINISHED'}


def menu_import(self, context):
    self.layout.operator(MHGU_OT_import_xps.bl_idname, text='XNALara / XPS (.mesh, .ascii, .xps)')
    self.layout.operator(MHGU_OT_import_smd.bl_idname, text='Valve SMD / QC (.smd, .qc)')


def menu_export(self, context):
    self.layout.operator(MHGU_OT_export.bl_idname, text='MHGU Skin (Skin Loader)')


CLASSES = (MHGUSkinPreferences, MHGUSkinSettings, MHGU_OT_detect_bones, MHGU_OT_preview, MHGU_OT_export, MHGU_OT_import_xps,
           MHGU_OT_import_smd,
           MHGU_PT_panel, MHGU_PT_bones)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.mhgu_skin = PointerProperty(type=MHGUSkinSettings)
    bpy.types.TOPBAR_MT_file_export.append(menu_export)
    bpy.types.TOPBAR_MT_file_import.append(menu_import)


def unregister():
    bpy.types.TOPBAR_MT_file_export.remove(menu_export)
    bpy.types.TOPBAR_MT_file_import.remove(menu_import)
    del bpy.types.Scene.mhgu_skin
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
