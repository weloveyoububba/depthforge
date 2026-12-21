"""Incremental point-map tracking of an item turned in front of a still phone.
Seen from the item the phone moves round it, so this is ordinary structure-from-motion on the item's pixels only.
Usage: python3 sfm2.py rig box-hand | python3 sfm2.py real a
"""
import cv2, numpy as np, json, sys, os
from scipy.spatial.transform import Rotation as Ro
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

Dg = np.diag([1., -1, -1])
kind, name = sys.argv[1], sys.argv[2]
STEP = int(os.environ.get('STEP', 1))
TRIAL = int(os.environ.get('TRIAL', 12))
MAXJ = float(os.environ.get('MAXJ', 15))
BA_EVERY = int(os.environ.get('BA', 10))

# ---------- frames
truth = None
if kind == 'rig':
    D = f'/home/claude/agents/solo/f/{name}/'; J = json.load(open(D + 'j')); n = J['n']; W, H = J['w'], J['h']
    C = np.fromfile(D + 'cams', '<f4').reshape(n, 12); fov = 67.3
    def gray(i):
        b = open(D + f'{i:03d}.ppm', 'rb').read(); a = np.frombuffer(b[len(b) - W * H * 3:], 'u1').reshape(H, W, 3); return cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    def mask(i):
        s = np.fromfile(D + f'{i:03d}.sg', 'u1').reshape(H // 2, W // 2); return cv2.resize((s == 1).astype('u1'), (W, H), interpolation=0)
    truth = lambda i: Ro.from_quat(C[i, 3:7])
else:
    D = f'/home/claude/real/inhand/{name}/'; n = len([f for f in os.listdir(D) if f.endswith('.jpg')]); W, H = 720, 1280
    fov = float(os.environ.get('FOV', 65))
    gray = lambda i: cv2.cvtColor(cv2.imread(D + f'{i+1:03d}.jpg'), cv2.COLOR_BGR2GRAY)
    def mask(i):
        m = cv2.imread(D + f'{i+1:03d}' + os.environ.get('MSUF', '.m.png'), 0)
        if m is None:
            for o in (1, -1, 2, -2):
                m = cv2.imread(D + f'{i+1+o:03d}' + os.environ.get('MSUF', '.m.png'), 0)
                if m is not None: m = cv2.dilate(m, np.ones((9, 9), 'u1')); break
        return np.zeros((H, W), 'u1') if m is None else cv2.resize((m > 0).astype('u1'), (W, H), interpolation=0)
def aidepth(i):
    # AI nearness (bigger = nearer) at full frame size
    if kind == 'rig':
        a = np.fromfile(D + f'{i:03d}.ai', '<f4').reshape(J['ah'], J['aw'])
    else:
        p = D + f'{i+1:03d}.npy'
        if not os.path.exists(p): return None
        a = np.load(p)
    return cv2.resize(a, (W, H))
f = (max(W, H) / 2) / np.tan(np.radians(fov / 2)); K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.]])

orb = cv2.ORB_create(int(os.environ.get('NF', 2500)), 1.2, 8, 15, 0, 2, cv2.ORB_HARRIS_SCORE, 31, int(os.environ.get('FT', 20))); bf = cv2.BFMatcher(cv2.NORM_HAMMING)
# Details followed smoothly from picture to picture (optical flow) inside the item; each keeps an id while it lasts.
# ORB descriptors at the same spots let far-apart pictures be matched too (re-finding the item after a re-grip).
fr = []; ids = []; nid = 0; prev = None
lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
for i in range(int(os.environ.get('OFF', 0)), n, STEP):
    g = gray(i); m = cv2.erode(mask(i), np.ones((7, 7), 'u1'))
    pts = np.zeros((0, 2), np.float32); tid = np.zeros(0, int)
    if prev is not None and len(prev[1]) and m.sum() > 500:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev[0], g, prev[1].reshape(-1, 1, 2), None, **lk)
        p0, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev[0], p1, None, **lk)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0.reshape(-1, 2) - prev[1], axis=1) < 1.0)
        p1 = p1.reshape(-1, 2); xi = np.clip(p1[:, 0].astype(int), 0, W - 1); yi = np.clip(p1[:, 1].astype(int), 0, H - 1)
        ok &= m[yi, xi] > 0
        pts = p1[ok]; tid = prev[2][ok]
    if m.sum() > 500:
        # Top up with new details where there are none
        room = m.copy()
        for x, y in pts: cv2.circle(room, (int(x), int(y)), 7, 0, -1)
        new = cv2.goodFeaturesToTrack(g, int(os.environ.get('NF', 1500)) - len(pts), 0.004, 7, mask=room)
        if new is not None:
            new = new.reshape(-1, 2); pts = np.vstack([pts, new]); tid = np.concatenate([tid, np.arange(nid, nid + len(new))]); nid += len(new)
    kps = [cv2.KeyPoint(float(x), float(y), 31) for x, y in pts]
    ds = None
    if kps:
        kps2, ds = orb.compute(g, kps)
        keep = {(round(k.pt[0], 2), round(k.pt[1], 2)) for k in kps2}
        sel = [q for q, k in enumerate(kps) if (round(k.pt[0], 2), round(k.pt[1], 2)) in keep]
        pts = pts[sel]; tid = tid[sel]
    fr.append((i, np.float32(pts).reshape(-1, 2), ds)); ids.append(tid)
    prev = (g, np.float32(pts).reshape(-1, 2), tid)
# Start where the item is first seen well
s0 = next((j for j, x in enumerate(fr) if len(x[1]) >= 150), 0); fr = fr[s0:]; ids = ids[s0:]
N = len(fr)
print('start frame', s0)
print('frames', N, 'mean features', int(np.mean([len(x[1]) for x in fr])), flush=True)

_mc = {}
def match(a, b):
    key = (a, b)
    if key in _mc: return _mc[key]
    if abs(a - b) <= int(os.environ.get('TW', 6)):
        ia = {t: q for q, t in enumerate(ids[a])}
        r = [(ia[t], q) for q, t in enumerate(ids[b]) if t in ia]
        if len(r) >= 30: _mc[key] = r; return r
    A, B = fr[a][2], fr[b][2]
    if A is None or B is None or len(A) < 2 or len(B) < 2: _mc[key] = []; return []
    mt = bf.knnMatch(A, B, k=2)
    r = [(x.queryIdx, x.trainIdx) for x, y in (m for m in mt if len(m) == 2) if x.distance < .75 * y.distance]
    _mc[key] = r; return r

class Map:
    def __init__(s):
        s.pose = {}; s.X = []; s.obs = {}  # obs[(frame,kp)] = point id
    def tri(s, a, b, mm):
        Ra, ta = s.pose[a]; Rb, tb = s.pose[b]
        if not mm: return 0
        P1 = K @ np.hstack([Ra, ta[:, None]]); P2 = K @ np.hstack([Rb, tb[:, None]])
        p1 = fr[a][1][[q for q, _ in mm]].T; p2 = fr[b][1][[r for _, r in mm]].T
        X = cv2.triangulatePoints(P1, P2, p1, p2); X = (X[:3] / X[3]).T
        oa = -Ra.T @ ta; ob = -Rb.T @ tb; added = 0
        for (q, r), x in zip(mm, X):
            if (a, q) in s.obs and (b, r) in s.obs: continue
            if (a, q) in s.obs: s.obs[(b, r)] = s.obs[(a, q)]; continue
            if (b, r) in s.obs: s.obs[(a, q)] = s.obs[(b, r)]; continue
            ca = Ra @ x + ta; cb = Rb @ x + tb
            if ca[2] <= 0 or cb[2] <= 0: continue
            e1 = np.linalg.norm((K @ ca)[:2] / ca[2] - fr[a][1][q]); e2 = np.linalg.norm((K @ cb)[:2] / cb[2] - fr[b][1][r])
            v1 = x - oa; v2 = x - ob; ang = np.degrees(np.arccos(np.clip(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1)))
            if e1 > 2 or e2 > 2 or ang < 1.0: continue
            s.X.append(x); pid = len(s.X) - 1; s.obs[(a, q)] = pid; s.obs[(b, r)] = pid; added += 1
        return added
    def place(s, k):
        best = None
        for a in sorted(s.pose, key=lambda a: abs(a - k))[:8]:
            mm = match(a, k); P3 = []; P2 = []; ids = []
            for q, r in mm:
                if (a, q) in s.obs: P3.append(s.X[s.obs[(a, q)]]); P2.append(fr[k][1][r]); ids.append((r, s.obs[(a, q)]))
            if best is None or len(P3) > len(best[0]): best = (P3, P2, ids)
        if best is None or len(best[0]) < 15: return s.bridge(k)
        P3, P2, ids = best
        ok, rv, tv, inl = cv2.solvePnPRansac(np.float32(P3), np.float32(P2), K, None, iterationsCount=400, reprojectionError=3.0, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 12: return s.bridge(k)
        rv, tv = cv2.solvePnPRefineLM(np.float32(P3)[inl.ravel()], np.float32(P2)[inl.ravel()], K, None, rv, tv)
        Rk = cv2.Rodrigues(rv)[0]
        # A picture cannot show the item turned much further than it could turn in the time between pictures
        nb = min(s.pose, key=lambda a: abs(a - k))
        gap = abs(nb - k)
        jump = np.degrees(Ro.from_matrix(Rk @ s.pose[nb][0].T).magnitude())
        if jump > MAXJ * max(1, gap) ** 0.7: return None
        s.pose[k] = (Rk, tv.ravel())
        for j in inl.ravel(): s.obs[(k, ids[j][0])] = ids[j][1]
        # Depth needs a wider gap than the next picture: use placed pictures a few steps away
        near_ = sorted([a for a in s.pose if a != k], key=lambda a: abs(a - k))
        far_ = [a for a in near_ if abs(a - k) >= int(os.environ.get('GAPT', 4))]
        for a in (far_[:2] + near_[:1]): s.tri(a, k, match(a, k))
        return len(inl) / len(P3)
    def bridge(s, k):
        """A new face with no 3D points yet: carry on from the last picture by how the details moved"""
        a = max([x for x in s.pose if abs(x - k) <= int(os.environ.get("BGAP", 3))], key=lambda x: -abs(x - k), default=None)
        if a is None: return None
        mm = match(a, k)
        if len(mm) < 30: return None
        p1 = fr[a][1][[q for q, _ in mm]]; p2 = fr[k][1][[r for _, r in mm]]
        E, inl = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, .999, 1.0)
        if E is None or E.shape != (3, 3): return None
        n_, R, t, pm = cv2.recoverPose(E, p1, p2, K, mask=inl.copy())
        if n_ < 20: return None
        # Step length like the recent ones
        steps = [np.linalg.norm((-s.pose[x][0].T @ s.pose[x][1]) - (-s.pose[y][0].T @ s.pose[y][1])) for x, y in zip(sorted(s.pose)[-6:], sorted(s.pose)[-5:]) if abs(x - y) == 1]
        step = np.median(steps) if steps else 0.05
        Ra, ta = s.pose[a]
        s.pose[k] = (R @ Ra, R @ ta + t.ravel() * step * abs(k - a))
        near_ = sorted([x for x in s.pose if x != k], key=lambda x: abs(x - k))
        for x in near_[:3]: s.tri(x, k, match(x, k))
        s.bridged = getattr(s, 'bridged', 0) + 1
        return 0.5

    def ba(s, frames, fixed):
        frames = [x for x in frames if x in s.pose]
        fi = {x: j for j, x in enumerate(frames)}
        ob = [(fi[a], pid, fr[a][1][q]) for (a, q), pid in s.obs.items() if a in fi]
        pids = sorted(set(o[1] for o in ob)); pi = {p: j for j, p in enumerate(pids)}
        cnt = {}
        for o in ob: cnt[o[1]] = cnt.get(o[1], 0) + 1
        ob = [o for o in ob if cnt[o[1]] >= 2]
        if len(ob) < 30: return
        pids = sorted(set(o[1] for o in ob)); pi = {p: j for j, p in enumerate(pids)}
        nc, npnt = len(frames), len(pids)
        x0 = np.zeros(nc * 6 + npnt * 3)
        for x, j in fi.items():
            R, t = s.pose[x]; x0[j * 6:j * 6 + 3] = cv2.Rodrigues(R)[0].ravel(); x0[j * 6 + 3:j * 6 + 6] = t
        for p, j in pi.items(): x0[nc * 6 + j * 3:nc * 6 + j * 3 + 3] = s.X[p]
        ci = np.array([o[0] for o in ob]); pj = np.array([pi[o[1]] for o in ob]); uv = np.array([o[2] for o in ob])
        fixmask = np.array([frames[c] in fixed for c in range(nc)])
        def res(x):
            r = x[:nc * 6].reshape(nc, 6).copy(); r[fixmask] = x0[:nc * 6].reshape(nc, 6)[fixmask]
            P = x[nc * 6:].reshape(npnt, 3)
            Rm = Ro.from_rotvec(r[ci, :3]).apply(P[pj]) + r[ci, 3:]
            z = np.maximum(Rm[:, 2], 1e-6); pr = np.c_[K[0, 0] * Rm[:, 0] / z + K[0, 2], K[1, 1] * Rm[:, 1] / z + K[1, 2]]
            return (pr - uv).ravel()
        A = lil_matrix((len(ob) * 2, len(x0)), dtype=int)
        for k2 in range(len(ob)):
            A[2 * k2:2 * k2 + 2, ci[k2] * 6:ci[k2] * 6 + 6] = 1; A[2 * k2:2 * k2 + 2, nc * 6 + pj[k2] * 3:nc * 6 + pj[k2] * 3 + 3] = 1
        r = least_squares(res, x0, jac_sparsity=A, loss='huber', f_scale=2.0, x_scale='jac', max_nfev=30, method='trf')
        x = r.x; cam = x[:nc * 6].reshape(nc, 6)
        for c, fx in enumerate(frames):
            if fx in fixed: continue
            s.pose[fx] = (cv2.Rodrigues(cam[c, :3])[0], cam[c, 3:].copy())
        P = x[nc * 6:].reshape(npnt, 3)
        for p, j in pi.items(): s.X[p] = P[j]
        # drop observations that still disagree
        e = np.abs(res(x)).reshape(-1, 2).max(1); bad = 0
        for k2 in np.nonzero(e > 6)[0]:
            a = frames[ci[k2]]
            for key in [kk for kk, v in s.obs.items() if kk[0] == a and v == pids[pj[k2]]]: del s.obs[key]; bad += 1

AI0 = aidepth(fr[0][0])
def start(a0=0):
    for k in range(a0 + 3, min(a0 + 60, N)):
        mm = match(a0, k)
        if len(mm) < 40: continue
        p1 = fr[a0][1][[q for q, _ in mm]]; p2 = fr[k][1][[r for _, r in mm]]
        med = np.median(np.linalg.norm(p1 - p2, axis=1))
        if med < 15: continue
        E, inl = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, .999, 1.0); Hm, hin = cv2.findHomography(p1, p2, cv2.RANSAC, 2.0)
        cands = []
        if E is not None and E.shape == (3, 3):
            _, R, t, _ = cv2.recoverPose(E, p1, p2, K, mask=inl.copy()); cands.append((R, t.ravel()))
        if Hm is not None:
            _, Rs, ts, _ = cv2.decomposeHomographyMat(Hm, K); cands += [(Rr, tt.ravel() / max(1e-9, np.linalg.norm(tt))) for Rr, tt in zip(Rs, ts)]
        scored = []
        for R, t in cands:
            P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))]); P2 = K @ np.hstack([R, t[:, None]])
            X = cv2.triangulatePoints(P1, P2, p1.T, p2.T); X = (X[:3] / X[3]).T; c2 = (R @ X.T).T + t
            ok = (X[:, 2] > 0) & (c2[:, 2] > 0)
            e1 = np.linalg.norm((K @ X.T).T[:, :2] / X[:, 2:3] - p1, axis=1); e2 = np.linalg.norm((K @ c2.T).T[:, :2] / c2[:, 2:3] - p2, axis=1)
            good = ok & (e1 < 3) & (e2 < 3)
            # Which way round the relief is: the AI knows which parts are nearer
            corr = 0.0
            if AI0 is not None and good.sum() > 10:
                pp = p1[good].astype(int); nz = AI0[np.clip(pp[:, 1], 0, H - 1), np.clip(pp[:, 0], 0, W - 1)]
                from scipy.stats import spearmanr
                corr = spearmanr(-X[good, 2], nz).correlation
            scored.append((good.sum(), R, t, good, corr))
        top = max(sc[0] for sc in scored)
        print('   candidates', [(int(sc[0]), round(float(sc[4]), 2)) for sc in scored])
        if top < 25: continue
        trials = []
        for sc, R, t, good, corr in scored:
            if sc < top * 0.6: continue
            M = Map(); M.pose[a0] = (np.eye(3), np.zeros(3)); M.pose[k] = (R, t); M.tri(a0, k, [m for m, g in zip(mm, good) if g])
            got = 0; q = 0
            for j in range(a0 + 1, min(N, k + TRIAL)):
                if j in M.pose: continue
                r = M.place(j)
                if r: got += 1; q += r
            trials.append((got, q / max(1, got), M, sc, corr))
        # Relief the right way round first, then how well the next pictures fit
        mg = max(t[0] for t in trials)
        trials.sort(key=lambda x: (x[4] > 0.15, x[0] >= mg - 1, x[4], x[1]), reverse=True)
        if os.environ.get('FORCE'):
            f_=int(os.environ['FORCE']);trials=[t for t in trials if t[3]==sorted([t2[3] for t2 in trials],reverse=True)[f_]]+trials
        if truth:
            for t in trials:
                R=t[2].pose[k][0];Tr=truth(fr[a0][0]).inv()*truth(fr[k][0]);print('   trial score',t[3],'placed',t[0],'truth err',round(np.degrees((Ro.from_matrix(Dg@R.T@Dg)*Tr.inv()).magnitude()),1))
        print('start pair', a0, '-', k, 'trials', [(t[0], round(t[1], 2), t[3]) for t in trials], flush=True)
        return trials[0][2]
    return None

def start_any():
    for a0 in range(0, min(40, N - 5), 4):
        r = start(a0)
        if r is not None: return r
    return None
M = start_any()
if M is None: print('could not start'); sys.exit()
maps = [M]; lost = []
order = list(range(min(M.pose), N)) + list(range(min(M.pose) - 1, -1, -1))
for k in order:
    if any(k in m.pose for m in maps): continue
    cur = maps[-1]
    r_ = cur.place(k)
    if not r_:
        lost.append(k)
        # Lost for a while: start a fresh piece of map here, to be joined up later
        last = max(cur.pose)
        if k > last + 3 and k + 6 < N:
            nm = start(k)
            if nm is not None: maps.append(nm); print('new piece at', fr[k][0], flush=True)
    if BA_EVERY and k % BA_EVERY == 0 and len(cur.pose) > 5: cur.ba(sorted(cur.pose, key=lambda a: abs(a - k))[:30], {min(cur.pose)})

def relocate(A, k):
    """Where picture k sits in map A, by its details matched to A's 3D points"""
    P3 = []; P2 = []
    for a in sorted(A.pose, key=lambda a: abs(a - k)):
        for q, r in match(a, k):
            if (a, q) in A.obs: P3.append(A.X[A.obs[(a, q)]]); P2.append(fr[k][1][r])
        if len(P3) > 400: break
    if len(P3) < 20: return None
    ok, rv, tv, inl = cv2.solvePnPRansac(np.float32(P3), np.float32(P2), K, None, iterationsCount=400, reprojectionError=3.0, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 20: return None
    return cv2.Rodrigues(rv)[0], tv.ravel()

def join(A, B):
    """Bring map B into map A's frame using pictures of B that A also recognises (similarity: turn, shift, scale)"""
    pairs = []
    for k in sorted(B.pose)[::2]:
        p = relocate(A, k)
        if p is not None: pairs.append((p, B.pose[k]))
    if len(pairs) < 3: return False
    ca = np.array([-R.T @ t for (R, t), _ in pairs]); cb = np.array([-R.T @ t for _, (R, t) in pairs])
    # turn from B's world to A's world, from the camera turns
    Rs = [Ra.T @ Rb for (Ra, _), (Rb, _) in pairs]
    from scipy.spatial.transform import Rotation as Rr
    G = Rr.from_matrix(np.array(Rs)).mean().as_matrix()
    ma, mb = ca.mean(0), cb.mean(0)
    sc = np.sqrt(((ca - ma) ** 2).sum() / max(1e-9, ((cb - mb) ** 2).sum()))
    for k, (R, t) in list(B.pose.items()):
        c = -R.T @ t; c2 = sc * (G @ (c - mb)) + ma; R2 = R @ G.T
        A.pose[k] = (R2, -R2 @ c2)
    # B's 3D points come along too, so later pieces can be recognised against them
    off = len(A.X)
    for x in B.X: A.X.append(sc * (G @ (x - mb)) + ma)
    for key, pid in B.obs.items():
        if key not in A.obs: A.obs[key] = pid + off
    print('joined piece with', len(pairs), 'shared pictures', flush=True)
    return True

M = maps[0]; left = maps[1:]
while left:
    done_ = [B for B in left if join(M, B)]
    if not done_: break
    left = [B for B in left if B not in done_]
print('pieces not joined', len(left), [len(B.pose) for B in left])
print('bridged', getattr(M, 'bridged', 0))
print(name, 'placed', len(M.pose), '/', N, 'points', len(M.X), 'lost', len(lost), flush=True)
if truth:
    e = []
    for k in sorted(M.pose):
        R, t = M.pose[k]; Rc = Ro.from_matrix(Dg @ R.T @ Dg); Tr = truth(fr[0][0]).inv() * truth(fr[k][0])
        e.append(np.degrees((Rc * Tr.inv()).magnitude()))
    e = np.array(e); print('turn error deg: median', np.median(e).round(2), 'p90', np.percentile(e, 90).round(2), 'max', e.max().round(1))
    print('every 10th:', ' '.join(f'{x:.1f}' for x in e[::10]))
np.save(f'/tmp/sfm_{kind}_{name}.npy', {'pose': {fr[k][0]: (M.pose[k][0], M.pose[k][1]) for k in M.pose}, 'X': np.array(M.X), 'K': K, 'W': W, 'H': H}, allow_pickle=True)
