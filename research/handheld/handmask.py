import cv2,numpy as np,json
BONES=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(0,17),(17,18),(18,19),(19,20)]
PALM=[0,1,5,9,13,17]
def handmask(hands,W,H,k=0.28):
    m=np.zeros((H,W),'u1')
    for h in hands:
        p=np.array(h['pts'])[:,:2]*[W,H]
        palmw=np.linalg.norm(p[5]-p[17]);r=max(4,int(palmw*k))
        cv2.fillPoly(m,[p[PALM].astype(np.int32)],1)
        for a,b in BONES:cv2.line(m,tuple(p[a].astype(int)),tuple(p[b].astype(int)),1,2*r)
        # wrist / forearm: extend from wrist away from middle knuckle
        d=p[0]-p[9];d/=np.linalg.norm(d)+1e-9
        cv2.line(m,tuple(p[0].astype(int)),tuple((p[0]+d*palmw*3).astype(int)),1,int(palmw*1.1))
    return m
