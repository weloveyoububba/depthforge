import cv2,numpy as np,json,sys
from scipy.spatial.transform import Rotation as Ro
name=sys.argv[1];D=f'/home/claude/agents/solo/f/{name}/';J=json.load(open(D+'j'));n=J['n'];W,H=J['w'],J['h']
C=np.fromfile(D+'cams','<f4').reshape(n,12);f=(max(W,H)/2)/np.tan(np.radians(67.3/2));K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]])
Dg=np.diag([1,-1,-1])
def img(i):
    b=open(D+f'{i:03d}.ppm','rb').read();a=np.frombuffer(b[len(b)-W*H*3:],'u1').reshape(H,W,3);return cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
def mask(i):
    s=np.fromfile(D+f'{i:03d}.sg','u1').reshape(H//2,W//2);m=(s==1).astype('u1');return cv2.resize(m,(W,H),interpolation=0)
VAR=int(sys.argv[4]) if len(sys.argv)>4 else 0
MODE=sys.argv[2] if len(sys.argv)>2 else 'orb'
det=cv2.ORB_create(3000,1.2,8,15) if MODE=='orb' else cv2.SIFT_create(3000)
norm=cv2.NORM_HAMMING if MODE=='orb' else cv2.NORM_L2
bf=cv2.BFMatcher(norm)
step=int(sys.argv[3]) if len(sys.argv)>3 else 1
errs=[];prev=None
for i in range(0,n,step):
    g=img(i);m=cv2.erode(mask(i),np.ones((9,9),'u1'))
    kp,ds=det.detectAndCompute(g,m)
    if prev is not None and ds is not None and prev[1] is not None and len(kp)>8:
        mt=bf.knnMatch(prev[1],ds,k=2);good=[a for a,b in (x for x in mt if len(x)==2) if a.distance<.8*b.distance]
        tr=(Ro.from_quat(C[i-step,3:7]).inv()*Ro.from_quat(C[i,3:7]));ang=np.degrees(tr.magnitude())
        if len(good)>=8:
            p1=np.float32([prev[0][a.queryIdx].pt for a in good]);p2=np.float32([kp[a.trainIdx].pt for a in good])
            E,inl=cv2.findEssentialMat(p1,p2,K,cv2.RANSAC,.999,1.0)
            if E is not None and E.shape==(3,3):
                _,R,t,_=cv2.recoverPose(E,p1,p2,K,mask=inl)
                # R maps cam1 coords to cam2; camera rotation cam2 in cam1 frame = R^T ; convert to three.js
                es=[np.degrees((Ro.from_matrix(Dg@M@Dg)*T).magnitude()) for M in (R,R.T) for T in (tr,tr.inv())];e=es[VAR]
                errs.append(e);print(i,len(kp),len(good),int(inl.sum()),f'true {ang:.1f} err {e:.2f}') if e>2 else None
            else:print(i,'noE')
        else:print(i,'few',len(good),f'true {ang:.1f}')
    prev=(kp,ds)
e=np.array(errs);print(MODE,'steps',len(e),'med err',np.median(e).round(2),'p90',np.percentile(e,90).round(2),'>3deg',(e>3).sum())
