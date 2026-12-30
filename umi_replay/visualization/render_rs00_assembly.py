"""Render the assembled RS00 visual meshes and check the two EEF transforms offline."""
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pinocchio as pin
from PIL import Image, ImageDraw

from umi_replay.visualization.preview_034 import renderer, font
from umi_replay.kinematics.robot_description import URDF, PACKAGE_ROOT, model_hash

OUT = URDF.with_name('rs00_assembly.png')
INK, MUTED, RULE = (18, 43, 66), (70, 96, 118), (210, 222, 231)
WHITE, LEFT, RIGHT = (255, 255, 255), (0, 139, 143), (210, 84, 39)
ARM_MARK, EEF_MARK = (39, 93, 199), (163, 47, 126)
SIDES = [('left', 'L', LEFT, '左腕'), ('right', 'R', RIGHT, '右腕')]
AA = 3


def assembly():
    model_hash()
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    q = pin.neutral(model)
    q[model.joints[model.getJointId('waist_jiont_1_prismatic')].idx_q] = .660
    for side, letter, _, _ in SIDES:
        for finger, sign in [('left', -1), ('right', 1)]:
            name = f'{side}_taccap_{finger}_finger_joint'
            if not model.existJointName(name):
                raise ValueError(f'Missing RS00 joint {name}')
            iq = model.joints[model.getJointId(name)].idx_q
            q[iq] = (model.lowerPositionLimit if sign < 0 else model.upperPositionLimit)[iq]
            np.testing.assert_allclose(q[iq], sign*np.deg2rad(28.92), atol=1.e-8)
    pin.framesForwardKinematics(model, data, q)

    def frame(name):
        if not model.existFrame(name):
            raise ValueError(f'Missing frame {name}')
        return data.oMf[model.getFrameId(name)]

    landmarks = {}
    for side, letter, _, _ in SIDES:
        arm = frame('arm_tcp_' + letter)
        eef = frame(side + '_taccap_eef_link')
        delta = arm.inverse() * eef
        np.testing.assert_allclose(arm.homogeneous, frame('TCP_Link_' + letter).homogeneous,
                                   atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(eef.homogeneous, frame('finger_tcp_' + letter).homogeneous,
                                   atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(delta.rotation, np.diag([-1., -1., 1.]), atol=1.e-10, rtol=0.)
        np.testing.assert_allclose(delta.translation*1000., [-34.85, 0., 221.257751567],
                                   atol=1.e-7, rtol=0.)
        landmarks[side] = (arm.translation.copy(), eef.translation.copy())
        print(side, 'arm_tcp to EEF, mm', delta.translation*1000.)

    # Keep the RS00 visual mesh materials. The body CAD uses saturated RGB part
    # IDs, replaced by the arm palette of the other offline geometry previews.
    root = ET.parse(URDF)
    materials = {m.get('name'): np.fromstring(m.find('color').get('rgba'), sep=' ')[:3]
                 for m in root.findall('material')}
    pieces = []
    for link in root.findall('link'):
        name = link.get('name')
        pose = frame(name)
        for visual in link.findall('visual'):
            src = visual.find('geometry/mesh')
            path = PACKAGE_ROOT / src.get('filename').removeprefix('package://')
            stl = np.fromfile(path, dtype=[('normal','<f4',3), ('points','<f4',(3,3)),
                                           ('tag','<u2')], offset=84)
            if not len(stl) or stl.nbytes + 84 != path.stat().st_size:
                raise ValueError(f'Unexpected mesh {path}')
            pts = stl['points'] * np.fromstring(src.get('scale', '1 1 1'), sep=' ')
            origin = visual.find('origin')
            r = pin.rpy.rpyToMatrix(np.fromstring(origin.get('rpy'), sep=' '))
            t = np.fromstring(origin.get('xyz'), sep=' ')
            transform = pose * pin.SE3(r, t)
            pts = np.ascontiguousarray(pts @ transform.rotation.T + transform.translation, dtype='f')
            rgb = (166, 187, 205)
            if '_taccap_' in name:
                rgb = materials[visual.find('material').get('name')]
                rgb = 255 * np.where(rgb < .0031308, 12.92*rgb, 1.055*rgb**(1/2.4)-.055)
            elif name.endswith('_L'):
                rgb = (24, 169, 168)
            elif name.endswith('_R'):
                rgb = (237, 111, 62)
            elif name == 'head_Link_2' or name in ('ZQL_Link','ZHL_Link','YQL_Link','YHL_Link'):
                rgb = (60, 82, 100)
            pieces.append((name, pts, np.array(rgb, dtype='f')))
    print(len(pieces), 'visual meshes')
    return pieces, landmarks


def view(raster, pieces, size, eye):
    """Orthographic view fitted to the true extent of its projected meshes."""
    w, h = size
    camera = np.array(eye, dtype=float)
    camera /= np.linalg.norm(camera)
    horizontal = np.cross([0, 0, 1], camera)
    horizontal /= np.linalg.norm(horizontal)
    rotation = np.array([horizontal, np.cross(horizontal, camera), camera])
    lower, upper = np.full(2, np.inf), np.full(2, -np.inf)
    for _, pts, _ in pieces:
        uv = pts.reshape(-1, 3) @ rotation[:2].T
        lower = np.minimum(lower, uv.min(0))
        upper = np.maximum(upper, uv.max(0))
    scale = np.min((np.asarray(size)-6) / (upper-lower))
    offset = np.r_[(np.asarray(size)-scale*(lower+upper))/2., 0.]
    matrix = np.ascontiguousarray(np.column_stack((rotation*scale, offset))*AA, dtype='f')
    img = np.full((h*AA, w*AA, 3), 255, np.uint8)
    depth = np.full(img.shape[:2], -1.e7, dtype='f')
    for _, pts, rgb in pieces:
        raster(img.ctypes.data, depth.ctypes.data, w*AA, h*AA, pts.ctypes.data,
               len(pts), matrix.ctypes.data, rgb.ctypes.data)
    # Subtle crevice shading derived from the rendered depth, in screen pixels.
    occ = np.zeros_like(depth)
    for radius in (2*AA, 6*AA):
        for axis in (0, 1):
            for sign in (-1, 1):
                dz = (np.roll(depth, sign*radius, axis=axis)-depth)/radius
                occ += np.clip(dz-.65, 0., 1.) * np.clip((10.-dz)/7, 0., 1.)
    occ[depth < -1.e6] = 0.
    img = (img*(1.-.045*occ[:,:,None])).astype('uint8')
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return Image.fromarray(img), lambda pt: (rotation[:2]@pt)*scale + offset[:2]


def render():
    cv2.setNumThreads(2)
    pieces, landmarks = assembly()
    draw_mesh = renderer()
    sheet = Image.new('RGB', (1900, 1150), WHITE)
    p = ImageDraw.Draw(sheet)

    def text(x, y, value, size=23, color=INK, bold=False, anchor='lm'):
        p.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)

    text(54, 62, 'Gento Skye v2.0', 41, INK, True)
    text(447, 63, '千觉 RS00 双腕装配', 34, INK, True)
    text(1846, 62, '离线几何核对    /    URDF 可视网格', 24, MUTED, False, 'rm')
    p.line((54, 117, 1846, 117), RULE, 2)
    p.line((1090, 150, 1090, 1027), RULE, 2)
    p.line((1134, 589, 1846, 589), RULE, 2)
    p.line((54, 1054, 1846, 1054), RULE, 2)

    overview, project = view(draw_mesh, pieces, (1018, 838), (1., -.29, .19))
    sheet.paste(overview, (38, 166))
    for j, (side, letter, hue, title) in enumerate(SIDES):
        y = 145 + 449*j
        text(1130, y+22, title, 26, hue, True)
        finger = f'{side}_taccap_'
        selected = [piece for piece in pieces if piece[0].startswith(finger)
                    or piece[0] in (f'Link6_{letter}', f'Link7_{letter}', f'TCP_Link_{letter}')]
        close, mapping = view(draw_mesh, selected, (702, 312), (1., .42 if j == 0 else -.42, .32))
        origin = np.array([1138, y+59])
        sheet.paste(close, tuple(origin))
        arm_pt, eef_pt = [np.rint(mapping(pt) + origin).astype(int).tolist()
                          for pt in landmarks[side]]
        for point, col, title, is_right in [
                (arm_pt, ARM_MARK, 'arm_tcp_' + letter, j == 1),
                (eef_pt, EEF_MARK, 'RS00 EEF · 闭合指心', j == 0)]:
            x, v = point
            tx = 1723 if is_right else 1260
            points = [(x,v), (x,y+376), (tx,y+376)]
            p.line(points, fill=WHITE, width=6, joint='curve')
            p.line(points, fill=col, width=2, joint='curve')
            p.ellipse((x-10,v-10,x+10,v+10), col, outline=WHITE, width=3)
            text(tx, y+402, title, 21, col, True, 'mm')
        # Locate the corresponding wrist on the complete robot.
        x, v = np.rint(project(landmarks[side][0]) + [38,166]).astype(int).tolist()
        p.line((x,v+30,x,v+72), hue, 2)
        text(x, v+96, '左腕' if j == 0 else '右腕', 22, hue, True, 'mm')

    text(53, 1096, '升降 660 mm     ·     双臂零位     ·     两侧夹爪全开', 23)
    text(1846, 1096, '腕端到指心    X −34.85 mm     Y 0 mm     Z +221.26 mm     ·     绕 Z 轴旋转 180°',
         22, MUTED, False, 'rm')
    return sheet


if __name__ == '__main__':
    render().save(OUT)
    print(OUT)
