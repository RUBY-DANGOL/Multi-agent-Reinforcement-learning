"""Run with Blender --background --factory-startup --python-exit-code 1 -P visualization/balance_blender.py"""
from pathlib import Path
import json
import bpy
from mathutils import Vector

root = Path(__file__).resolve().parents[1]/"results"
frames = json.loads((root/"balance.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_end = len(frames)
scene.render.resolution_x = 960
scene.render.resolution_y = 540
scene.render.resolution_percentage = 100

def material(name,color):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*color,1)
    return mat

green = material("Dog",(.04,.74,.42))
blue = material("Drone",(.03,.39,.95))
dark = material("Joint",(.035,.065,.11))
white = material("Trim",(.8,.9,1))
floor = material("Pad",(.18,.25,.32))

def box(name,dims,mat,loc=(0,0,0),parent=None):
    bpy.ops.mesh.primitive_cube_add(size=1,location=loc)
    obj = bpy.context.object
    obj.name = name
    obj.dimensions = dims
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    obj.data.materials.append(mat)
    obj.parent = parent
    bevel = obj.modifiers.new("Rounded edges","BEVEL")
    bevel.width = min(.018,min(dims)*.3)
    bevel.segments = 3
    return obj

dog = box("Quadruped",(.63,.28,.14),green)
box("Visor",(.06,.24,.09),dark,(.31,0,.015),dog)
drone = box("UAV",(.32,.21,.08),blue)
for side in [-1,1]:
    box("Arm",(.40,.035,.032),dark,(0,side*.15,0),drone)
    for end in [-1,1]:
        box("Rotor",(.15,.032,.012),white,(end*.2,side*.15,.05),drone)
        box("Hub",(.045,.045,.08),blue,(end*.2,side*.15,.01),drone)
links = []
for i in range(8):
    link = box("Limb "+str(i),(.045,.05,.2),green if i%2==0 else dark)
    box("Pivot",(.06,.065,.06),dark,(0,0,.1),link)
    if i%2:
        box("Foot",(.048,.055,.048),dark,(0,0,-.1),link)
    links.append(link)

def animate(obj,pose,depth=0):
    x,z,pitch = pose
    obj.location = (x,depth,z)
    obj.rotation_euler.y = -pitch
    obj.keyframe_insert(data_path="location",frame=index)
    obj.keyframe_insert(data_path="rotation_euler",frame=index)

for index,f in enumerate(frames,1):
    animate(dog,f["dog"])
    animate(drone,f["drone"])
    for i,(link,pose) in enumerate(zip(links,f["links"])):
        animate(link,pose,-.135 if i<4 else .135)
    if index==1 or f["waiting"]!=frames[index-2]["waiting"]:
        scene.timeline_markers.new("Regroup" if f["waiting"] else "Ready",frame=index)

box("Ground",(10,6,.06),floor,(1,0,-.03))
for i in range(-5,10):
    box("Scale",(.012,5,.003),white,(i*.5,0,0))
bpy.ops.object.light_add(type='SUN',location=(0,-3,5))
bpy.context.object.data.energy = 3
bpy.context.object.rotation_euler = (.5,-.4,0)
scene.world = bpy.data.worlds.new("Sky")
scene.world.color = (.18,.25,.36)
bpy.ops.object.camera_add(location=(2,-6,2.4))
cam = scene.camera = bpy.context.object
cam.rotation_euler = (Vector((.5,0,.85))-cam.location).to_track_quat('-Z','Y').to_euler()
cam.data.type = 'ORTHO'
cam.data.ortho_scale = 3.8
scene.render.engine = 'CYCLES'
scene.cycles.samples = 4
scene.cycles.use_denoising = False
prefs = bpy.context.preferences.addons['cycles'].preferences
try:
    prefs.compute_device_type = 'CUDA'
    prefs.refresh_devices()
    for device in prefs.devices:
        device.use = device.type=='CUDA'
    if any(d.use for d in prefs.devices):
        scene.cycles.device = 'GPU'
except (TypeError,RuntimeError) as exc:
    print(exc)
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(root/'balance.blend'))
scene.frame_set(175)
scene.render.filepath = str(root/'balance_preview.png')
try:
    bpy.ops.render.render(write_still=True)
except RuntimeError as exc:
    print(exc)
    scene.cycles.device = 'CPU'
    bpy.ops.render.render(write_still=True)
