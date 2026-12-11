"""Export editable OBB scenes and their camera path as self-contained glTF 2.0."""
import argparse
import base64
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def export(source):
    spec=json.loads(source.read_text())
    faces=[
        ([[.5,-.5,-.5],[.5,.5,-.5],[.5,.5,.5],[.5,-.5,.5]],[1,0,0]),
        ([[-.5,-.5,-.5],[-.5,-.5,.5],[-.5,.5,.5],[-.5,.5,-.5]],[-1,0,0]),
        ([[-.5,.5,-.5],[-.5,.5,.5],[.5,.5,.5],[.5,.5,-.5]],[0,1,0]),
        ([[-.5,-.5,-.5],[.5,-.5,-.5],[.5,-.5,.5],[-.5,-.5,.5]],[0,-1,0]),
        ([[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]],[0,0,1]),
        ([[-.5,-.5,-.5],[-.5,.5,-.5],[.5,.5,-.5],[.5,-.5,-.5]],[0,0,-1]),
    ]
    positions=np.array([v for verts,n in faces for v in verts],'<f4')
    normals=np.array([n for verts,n in faces for _ in verts],'<f4')
    indices=np.array([4*i+j for i in range(6) for j in (0,1,2,0,2,3)],'<u2')
    data=bytearray(); views=[]; accessors=[]
    def add(values,ctype,typ,target=None):
        while len(data)%4:data.append(0)
        offset=len(data);data.extend(values.tobytes())
        view=dict(buffer=0,byteOffset=offset,byteLength=values.nbytes)
        if target:view['target']=target
        views.append(view)
        acc=dict(bufferView=len(views)-1,componentType=ctype,count=len(values),type=typ)
        if typ in ('VEC3','SCALAR'):
            acc['min']=np.atleast_1d(values.min(axis=0)).tolist();acc['max']=np.atleast_1d(values.max(axis=0)).tolist()
        accessors.append(acc);return len(accessors)-1
    pa=add(positions,5126,'VEC3',34962);na=add(normals,5126,'VEC3',34962);ia=add(indices,5123,'SCALAR',34963)
    materials=[dict(name='Neutral architecture',pbrMetallicRoughness=dict(baseColorFactor=[.8,.79,.75,1],metallicFactor=0,roughnessFactor=.9),doubleSided=True),
               dict(name='Untextured furniture proxy',pbrMetallicRoughness=dict(baseColorFactor=[.56,.65,.6,1],metallicFactor=0,roughnessFactor=.9))]
    meshes=[dict(name=f'Unit OBB material {i}',primitives=[dict(attributes=dict(POSITION=pa,NORMAL=na),indices=ia,material=i)]) for i in range(2)]
    nodes=[]
    for obj in spec['objects']:
        M=np.eye(4);M[:3,:3]=np.array(obj['R'])@np.diag(obj['size']);M[:3,3]=obj['center']
        nodes.append(dict(name=f'{obj["label"]:03d}_{obj["object_id"]}',mesh=0 if obj['structural'] else 1,
                          matrix=M.flatten(order='F').tolist(),extras={k:obj[k] for k in ('object_id','label','category','caption','structural')}))
    camera_idx=len(nodes)
    c2w=np.array(spec['c2w']); rotations=c2w[:,:3,:3]@np.diag([1.,-1.,-1.])
    quats=Rotation.from_matrix(rotations).as_quat()
    for i in range(1,len(quats)):
        if quats[i]@quats[i-1]<0:quats[i]*=-1
    translations=c2w[:,:3,3].astype('<f4');quats=quats.astype('<f4')
    nodes.append(dict(name='PlannedCamera',camera=0,translation=translations[0].tolist(),rotation=quats[0].tolist()))
    nodes.append(dict(name='Z-up source to glTF Y-up',rotation=[-math.sqrt(.5),0,0,math.sqrt(.5)],children=list(range(len(nodes)))))
    times=np.arange(len(c2w),dtype='<f4')/24
    ti=add(times,5126,'SCALAR');tr=add(translations,5126,'VEC3');qr=add(quats,5126,'VEC4')
    fx=spec['K_target'][0][0][0]
    result=dict(asset=dict(version='2.0',generator='floorplan_preview.export_gltf',extras=dict(source=str(source.name),no_gt=True)),
                scenes=[dict(nodes=[len(nodes)-1])],scene=0,nodes=nodes,meshes=meshes,materials=materials,
                cameras=[dict(type='perspective',perspective=dict(aspectRatio=4/3,yfov=2*math.atan(768/(2*fx)),znear=.03,zfar=256))],
                animations=[dict(name=f'{len(c2w)} frame planned camera at 24 fps',samplers=[dict(input=ti,output=tr,interpolation='LINEAR'),dict(input=ti,output=qr,interpolation='LINEAR')],
                                 channels=[dict(sampler=0,target=dict(node=camera_idx,path='translation')),dict(sampler=1,target=dict(node=camera_idx,path='rotation'))])],
                buffers=[dict(byteLength=len(data),uri='data:application/octet-stream;base64,'+base64.b64encode(data).decode())],
                bufferViews=views,accessors=accessors)
    out=source.with_name('editable_scene.gltf');out.write_text(json.dumps(result,indent=2)+'\n')
    assert len(base64.b64decode(result['buffers'][0]['uri'].split(',',1)[1]))==result['buffers'][0]['byteLength']
    print(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene',type=Path,nargs='+');args=p.parse_args()
    for source in args.scene:export(source)
