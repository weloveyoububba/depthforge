import cv2,numpy as np,json,sys
sys.path.insert(0,'/home/claude/ihs');from handmask import BONES,PALM
def plane_fg(d,thr=0.12):
    # robust plane fit to the background disparity (RANSAC on a grid), foreground = clearly above it
    h,w=d.shape;ys,xs=np.mgrid[0:h:6,0:w:6];v=d[ys,xs].ravel();X=np.c_[xs.ravel(),ys.ravel(),np.ones(xs.size)]
    rng=np.random.default_rng(1);best=None;scale=np.percentile(v,95)-np.percentile(v,5)
    for _ in range(200):
        k=rng.choice(len(v),3,replace=False)
        try:c=np.linalg.solve(X[k],v[k])
        except:continue
        r=v-X@c;n=(np.abs(r)<scale*.03).sum()
        if best is None or n>best[0]:best=(n,c)
    c=best[1];r=v-X@c;inl=np.abs(r)<scale*.03;c=np.linalg.lstsq(X[inl],v[inl],rcond=None)[0]
    Y,Xg=np.mgrid[0:h,0:w];above=d-(c[0]*Xg+c[1]*Y+c[2])
    return above>scale*thr,above/scale
def segment(im,d,hands,dbg=None,W0=None):
    H,W=im.shape[:2];d=cv2.resize(d,(W,H));fg,ab=plane_fg(d)
    m=np.full((H,W),cv2.GC_BGD,'u1')
    model=np.zeros((H,W),'u1');tip=np.zeros((H,W),'u1');armz=np.zeros((H,W),'u1');near=np.zeros((H,W),'u1');samp=[]
    for h in hands:
        p=np.array(h['pts'])[:,:2]*[W,H];pw=np.linalg.norm(p[5]-p[17])
        c=p[PALM].mean(0);cv2.fillPoly(model,[((p[PALM]-c)*GROW+c).astype(np.int32)],1)
        cv2.circle(model,tuple(p[0].astype(int)),int(pw*.55),1,-1)
        for a,b in BONES:
            cv2.line(model,tuple(p[a].astype(int)),tuple(p[b].astype(int)),1,max(3,int(pw*FW)))
        for a,b in [(3,4),(7,8),(11,12),(15,16),(19,20)]:cv2.line(tip,tuple(p[a].astype(int)),tuple(p[b].astype(int)),1,max(2,int(pw*.08)))
        for k in (0,1,2,3,4,8,12,16,20):samp.append(p[k])
        dd=p[0]-p[9];dd/=np.linalg.norm(dd)+1e-9
        cv2.line(armz,tuple((p[0]+dd*pw*.4).astype(int)),tuple((p[0]+dd*pw*4).astype(int)),1,int(pw*1.4))
        g=p[[0,5,9,13,17,4,8]].mean(0);cv2.circle(near,tuple(g.astype(int)),int(pw*2.2),1,-1)
        global GRIP,PW;GRIP=(g[0],g[1]);PW=pw
    if not samp:return np.zeros((H,W),'u1')
    # The hand's own depth, as a tilted plane through its fingertips and wrist (robust)
    P=np.array(samp);P=P[(P[:,0]>=0)&(P[:,1]>=0)&(P[:,0]<W)&(P[:,1]<H)]
    if len(P)<4:return np.zeros((H,W),'u1')
    v=np.array([np.median(d[max(0,int(y)-3):int(y)+4,max(0,int(x)-3):int(x)+4]) for x,y in P]);X=np.c_[P,np.ones(len(P))]
    cf=np.linalg.lstsq(X,v,rcond=None)[0];r=v-X@cf;k=np.abs(r)<=np.percentile(np.abs(r),75)+1e-9;cf=np.linalg.lstsq(X[k],v[k],rcond=None)[0]
    Y,Xg=np.mgrid[0:H,0:W];scale=np.percentile(d,95)-np.percentile(d,5)
    front=(d-(cf[0]*Xg+cf[1]*Y+cf[2]))>scale*FRONT
    zone=fg&(near>0)&(armz==0)
    m[zone]=cv2.GC_PR_FGD
    m[zone&(model>0)]=cv2.GC_BGD
    m[zone&(model>0)&front]=cv2.GC_PR_FGD
    m[zone&(tip>0)&~front]=cv2.GC_BGD
    sure=cv2.erode((zone&(model==0)).astype('u1'),np.ones((9,9),'u1'))>0
    m[sure]=cv2.GC_FGD
    if dbg is not None:dbg.append((front,model,zone))
    if (m==cv2.GC_PR_FGD).sum()+(m==cv2.GC_FGD).sum()<200:return np.zeros((H,W),'u1')
    bg=np.zeros((1,65));fgm=np.zeros((1,65))
    cv2.grabCut(im,m,None,bg,fgm,4,cv2.GC_INIT_WITH_MASK)
    out=((m==cv2.GC_FGD)|(m==cv2.GC_PR_FGD)).astype('u1')
    out=cv2.morphologyEx(out,cv2.MORPH_OPEN,np.ones((5,5),'u1'))
    n,labs,st,_=cv2.connectedComponentsWithStats(out)
    if n>1:
        # The item is the piece held by the hand: score pieces by size, closeness to the grip, and not touching the arm or the edge
        gx,gy=GRIP
        best=-1;kbest=0
        for k in range(1,n):
            x,y,w2,h2,a=st[k]
            if a<150:continue
            yy,xx=np.nonzero(labs==k);dist=np.hypot(xx.mean()-gx,yy.mean()-gy)/PW
            edge=(x<=1 or y<=1 or x+w2>=W-1 or y+h2>=H-1)
            sc=np.sqrt(a)/(1+dist)*(0.3 if edge else 1)
            if sc>best:best=sc;kbest=k
        out=(labs==kbest).astype('u1') if kbest else np.zeros((H,W),'u1')
    return out
GROW=float(__import__('os').environ.get('GROW',1.3));FW=float(__import__('os').environ.get('FW',.5))
FRONT=float(__import__('os').environ.get('FRONT',0.04))
if __name__=='__main__':
    D='/home/claude/real/inhand/';A=json.load(open(D+'a_hands.json'));ims=[]
    for i in (1,40,76,121,151,181,199,241,280):
        i=i-((i-1)%3);im=cv2.imread(D+f'a/{i:03d}.jpg');im=cv2.resize(im,(360,640));d=np.load(D+f'a/{i:03d}.npy')
        o=segment(im,d,A[i-1]);v=im.copy();v[o>0]=(v[o>0]*.4+np.array([0,255,0])*.6).astype('u1');ims.append(cv2.resize(v,(270,480)))
    cv2.imwrite('/tmp/segA.jpg',np.hstack(ims))
