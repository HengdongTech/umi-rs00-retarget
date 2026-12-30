"""Lowest point of each collision mesh at body samples, independent finger angles."""
import numpy as np
import pinocchio as pin
from scipy.spatial import ConvexHull
from umi_replay.validation.verify_openings_034 import configure, DT
from umi_replay.validation.verify_whole_body_mesh import MeshChecker
from umi_replay.validation.verify_rs00_mesh import load
from umi_replay.kinematics.robot_description import verify_v2_034_meshes
from umi_replay.planning.repeat_034 import PATH
from umi_replay.grippers.openings_034 import schedule


def check():
    verify_v2_034_meshes()
    joints,_,_,_ = load(PATH)
    c = MeshChecker()
    q = configure(c)
    ext = schedule()
    subset = [(i,obj) for i,obj in enumerate(c.geom.geometryObjects) if '_taccap_' in obj.name]
    assert len(subset)==12
    hull = {}
    for i,obj in subset:
        vertices = obj.geometry.vertices().copy()
        hull[i] = vertices[ConvexHull(vertices).vertices]
    minima = np.zeros((len(joints),2,2))+np.inf
    local = {}
    # Sample 17 angles per hinge. Between two angles separated by h, the
    # vertical component deviates from its chord by at most radius*h^2/8.
    for u in np.linspace(0,1,17):
        row = q.copy()
        row[c.layout.fingers] *= u
        pin.updateGeometryPlacements(c.model,c.data,c.geom,c.gd,row)
        pin.updateFramePlacements(c.model,c.data)
        for i,obj in subset:
            side = int(obj.name.startswith('right'))
            if 'finger' not in obj.name and u:
                continue
            T = c.data.oMf[c.layout.arm_tcp[side]].inverse()*c.gd.oMg[i]
            local.setdefault(i,[]).append(hull[i]@T.rotation.T + T.translation)
    z = np.empty((2,len(joints),4))
    for n,j in enumerate(joints):
        row = q.copy()
        row[c.layout.moving] = j
        row[c.layout.fingers] *= ext[n].repeat(2)
        pin.updateGeometryPlacements(c.model,c.data,c.geom,c.gd,row)
        pin.updateFramePlacements(c.model,c.data)
        inv = c.data.oMf[c.base].inverse()
        for side,f in enumerate(c.layout.arm_tcp):
            T = inv*c.data.oMf[f]
            z[side,n] = [*T.rotation[2],T.translation[2]]
        for i,obj in subset:
            side = int(obj.name.startswith('right'))
            T = inv*c.gd.oMg[i]
            low = (hull[i]@T.rotation[2]).min()+T.translation[2]
            minima[n,side,0] = min(minima[n,side,0],low)
    for i,obj in subset:
        side = int(obj.name.startswith('right'))
        points = np.concatenate(local[i])
        allowance = 0.
        if 'finger' in obj.name:
            r = np.linalg.norm(hull[i]@obj.placement.rotation.T+obj.placement.translation,axis=1).max()
            allowance = r*(np.max(abs(q[c.layout.fingers]))/16)**2/8
        for n in range(0,len(joints),128):
            part = z[side,n:n+128]
            low = (part[:,:3] @ points.T).min(axis=1)+part[:,3]-allowance
            minima[n:n+128,side,1] = np.minimum(minima[n:n+128,side,1],low)
    assert (minima[:,:,1]<=minima[:,:,0]+1e-10).all()
    print('In base_link at 17,336 body samples only. No allowance for tracking or physical tolerances.')
    for side in range(2):
        print(('Left','Right')[side], 'nominal minimum Z mm, time s',minima[:,side,0].min()*1e3,
              minima[:,side,0].argmin()*DT,'all CAD openings lower bound mm',minima[:,side,1].min()*1e3)


if __name__=='__main__':
    check()
