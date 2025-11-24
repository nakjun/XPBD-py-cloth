import bpy
import os

def clear_scene():
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)

def setup_lighting_and_camera():
    """
    3-Point 조명과 카메라 설정
    물리 기반 렌더링에 적합한 조명 구성
    """
    # 카메라 추가
    bpy.ops.object.camera_add(location=(8, -8, 6))
    camera = bpy.context.object
    camera.rotation_euler = (1.1, 0, 0.785)  # 대략 45도 각도
    bpy.context.scene.camera = camera
    
    # Key Light (주 조명) - 강하고 약간 따뜻한 색
    bpy.ops.object.light_add(type='AREA', location=(5, -5, 8))
    key_light = bpy.context.object
    key_light.data.energy = 500
    key_light.data.size = 5
    key_light.data.color = (1.0, 0.95, 0.9)  # 따뜻한 백색
    
    # Fill Light (보조 조명) - 부드럽고 차갑게
    bpy.ops.object.light_add(type='AREA', location=(-5, -3, 5))
    fill_light = bpy.context.object
    fill_light.data.energy = 200
    fill_light.data.size = 4
    fill_light.data.color = (0.9, 0.95, 1.0)  # 차갑게
    
    # Rim Light (윤곽 조명) - 뒤에서 비춤
    bpy.ops.object.light_add(type='SPOT', location=(0, 5, 6))
    rim_light = bpy.context.object
    rim_light.data.energy = 300
    rim_light.rotation_euler = (1.57, 0, 3.14)
    rim_light.data.spot_size = 1.5
    rim_light.data.spot_blend = 0.5
    
    print("조명과 카메라 설정 완료!")

def setup_scene(total_frames):
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = total_frames
    scene.frame_set(1)

def animate_shape_keys(obj, total_frames):
    shape_keys = obj.data.shape_keys.key_blocks
    for i, sk in enumerate(shape_keys[1:]):  # Basis 제외
        fn = i + 1
        if fn > 1:
            sk.value = 0.0
            sk.keyframe_insert(data_path="value", frame=fn - 1)
        sk.value = 1.0
        sk.keyframe_insert(data_path="value", frame=fn)
        if fn < total_frames:
            sk.value = 0.0
            sk.keyframe_insert(data_path="value", frame=fn + 1)
    shape_keys[0].value = 1.0

def add_checker_texture_to_object(obj):
    # 재질 생성
    mat = bpy.data.materials.new(name="CheckerMaterial")
    mat.use_nodes = True

    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Checker Texture 노드 추가
    checker = nodes.new(type='ShaderNodeTexChecker')
    checker.inputs['Scale'].default_value = 12.0  # 패턴 크기 조절

    # Texture Coordinate와 Mapping 노드로 UV 맵핑 보조
    tex_coord = nodes.new(type='ShaderNodeTexCoord')
    mapping = nodes.new(type='ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = (1.0, 1.0, 1.0)

    # Checker Texture -> BSDF Base Color 연결
    links.new(tex_coord.outputs['UV'], mapping.inputs['Vector'])
    links.new(mapping.outputs['Vector'], checker.inputs['Vector'])
    links.new(checker.outputs['Color'], bsdf.inputs['Base Color'])

    # 격자 색상(흰색/검정) 조금 예쁘게: 밝은색, 어두운색
    checker.inputs['Color1'].default_value = (0.9, 0.9, 0.9, 1.0)
    checker.inputs['Color2'].default_value = (0.15, 0.15, 0.2, 1.0)

    # 재질 할당
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)

    # UV 맵이 있으면 그대로, 없으면 생성 및 전개
    if not obj.data.uv_layers:
        me = obj.data
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(island_margin=0.03)
        bpy.ops.object.mode_set(mode='OBJECT')
    print("Cloth에 격자 텍스쳐 패턴이 적용되었습니다!")

def import_cloth_obj_sequence_as_animation(obj_dir):
    obj_files = [f for f in os.listdir(obj_dir) if f.endswith('.obj')]
    obj_files.sort()
    if not obj_files: return
    total_frames = len(obj_files)
    setup_scene(total_frames)

    # 첫 obj mesh 가져오기
    obj_path0 = os.path.join(obj_dir, obj_files[0])
    bpy.ops.wm.obj_import(filepath=obj_path0)
    base_obj = bpy.context.selected_objects[0]
    base_obj.name = 'ClothMesh'
    bpy.context.view_layer.objects.active = base_obj
    base_obj.select_set(True)

    # basis shape key 추가
    if not base_obj.data.shape_keys:
        base_obj.shape_key_add(name='Basis')
    # frame별 obj를 추가 shape key로 불러옴
    for i, f in enumerate(obj_files[1:], start=1):  # 첫 프레임은 이미 있음
        bpy.ops.wm.obj_import(filepath=os.path.join(obj_dir, f))
        temp = bpy.context.selected_objects[0]
        sk = base_obj.shape_key_add(name=f'Frame_{i:04d}')
        # 빠르게 copy
        verts_src = temp.data.vertices
        verts_dst = sk.data
        n = min(len(verts_src), len(verts_dst))
        coords = [0.0] * (n * 3)
        verts_src.foreach_get('co', coords)
        verts_dst.foreach_set('co', coords)
        bpy.data.objects.remove(temp, do_unlink=True)
    # 애니메이션 curve 생성
    animate_shape_keys(base_obj, total_frames)
    print("애니메이션 완성!")

    # === 격자 텍스쳐 패턴 추가 ===
    add_checker_texture_to_object(base_obj)

# 실행 예시
if __name__ == "__main__":
    obj_directory = r"C:\Users\MSI\Desktop\nj\XPBD\output"  # 본인의 cloth_****.obj 경로로!
    clear_scene()
    import_cloth_obj_sequence_as_animation(obj_directory)
    setup_lighting_and_camera()
    print("✅ Cloth Shape Key Animation Import 완료.")