"""Depth Anything 3 on cut-out keyframes: camera poses + depth in one pass. Checks that the views agree."""
import sys, os, cv2, numpy as np, onnxruntime as ort, time
name = sys.argv[1]; frames = [int(x) for x in sys.argv[2].split(',')]; S = int(os.environ.get('S', 504))
D = f'/home/claude/real/inhand/{name}/'
MODEL = os.environ.get('MODEL', '/home/claude/da3/repo/model/da3-small-dyn-fp16.onnx')
sess = ort.InferenceSession(MODEL, providers=['CPUExecutionProvider']); INP = sess.get_inputs()[0].name
ims = []; masks = []
for i in frames:
    im = cv2.cvtColor(cv2.imread(D + f'{i:03d}.jpg'), cv2.COLOR_BGR2RGB)
    m = cv2.imread(D + f'{i:03d}.v.png', 0); m = cv2.resize(m, (im.shape[1], im.shape[0])) > 0
    # Crop square around the item, background to grey, so the model sees only the item turning
    ys, xs = np.nonzero(m); cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = int(max(ys.max() - ys.min(), xs.max() - xs.min()) * 0.65)
    im = im.copy(); im[~m] = 127
    pad = cv2.copyMakeBorder(im, half, half, half, half, cv2.BORDER_CONSTANT, value=(127, 127, 127)); mp = cv2.copyMakeBorder(m.astype('u1'), half, half, half, half, cv2.BORDER_CONSTANT, value=0)
    y0, x0 = int(cy), int(cx)
    crop = pad[y0:y0 + 2 * half, x0:x0 + 2 * half]; mc = mp[y0:y0 + 2 * half, x0:x0 + 2 * half]
    ims.append(cv2.resize(crop, (S, S), interpolation=cv2.INTER_AREA)); masks.append(cv2.resize(mc, (S, S), interpolation=0) > 0)
x = np.stack(ims).astype(np.float32) / 255.; x = (x - [.485, .456, .406]) / [.229, .224, .225]
x = x.transpose(0, 3, 1, 2)[None].astype(np.float32)
t = time.time(); dep, conf, ext, intr = sess.run(None, {INP: x}); print('secs', round(time.time() - t, 1))
dep, ext, intr = dep[0], ext[0], intr[0]
print('depth shape', dep.shape, 'K0', np.round(intr[0],1).tolist(), 'E0', np.round(ext[0],2).tolist())
# Fuse: every view's item pixels into one cloud, using the predicted cameras
pts = []; per = []
for v in range(len(frames)):
    K = intr[v]; E = ext[v]  # world-to-camera 3x4 assumed
    yy, xx = np.nonzero(masks[v]); z = dep[v][yy, xx]
    P = np.stack([(xx - K[0, 2]) / K[0, 0] * z, (yy - K[1, 2]) / K[1, 1] * z, z], 1)
    R, tt = E[:, :3], E[:, 3]
    W = (P - tt) @ R if not os.environ.get('INV') else P @ R.T + tt
    W = W[np.isfinite(W).all(1)]; pts.append(W[::4]); per.append(W[::4])
A = np.concatenate(pts)
# Agreement: for each view's points, distance to the nearest point from the other views, relative to item size
from scipy.spatial import cKDTree
size = np.ptp(np.percentile(A, [5, 95], axis=0), axis=0).max()
errs = []
for v in range(len(per)):
    other = np.concatenate([per[u] for u in range(len(per)) if u != v]); d, _ = cKDTree(other).query(per[v])
    errs.append(np.median(d) / size)
print('item size', round(float(size), 3), 'median disagreement per view (% of size):', ' '.join(f'{100*e:.1f}' for e in errs))
def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0); S_ = src - ms; D_ = dst - md
    U, sv, Vt = np.linalg.svd(D_.T @ S_ / len(src)); d = np.sign(np.linalg.det(U @ Vt)); Dm = np.diag([1, 1, d])
    R = U @ Dm @ Vt; return 1.0, R, md - R @ ms
def icp(src, dst, it=40):
    src = src.astype(np.float64); dst = dst.astype(np.float64); tree = cKDTree(dst); cur = src.copy()
    for _ in range(it):
        d, j = tree.query(cur); keep = d <= np.percentile(d, 70)
        if keep.sum() < 10: break
        s_, R_, t_ = umeyama(cur[keep], dst[j[keep]]); cur = s_ * cur @ R_.T + t_
    d, _ = tree.query(cur); return cur, float(np.median(d))
# Frames that disagree are fitted onto the shape the others agree on
bad = [v for v in range(len(per)) if errs[v] > 0.05]
good = [v for v in range(len(per)) if v not in bad]
print('re-fitting', [frames[v] for v in bad])
for v in bad:
    ref = np.concatenate([per[u] for u in good]); per[v], e = icp(per[v], ref)
    print('  frame', frames[v], 'after fit', round(100 * e / size, 1), '%'); good.append(v)
A = np.concatenate(per)
c = np.median(A, 0); Y = A - c; u, sv, vt = np.linalg.svd(Y[::3] - Y[::3].mean(0), full_matrices=False); P = Y @ vt.T
print('shape axes', np.round(sv / sv[0], 2))
out = []
for a, b in [(0, 1), (0, 2), (1, 2)]:
    im = np.zeros((260, 260), 'u1'); s = np.percentile(np.abs(P), 98); q = np.clip((P[:, [a, b]] / s * 110 + 130).astype(int), 0, 259)
    np.add.at(im, (q[:, 1], q[:, 0]), 40)
    out.append(im)
cv2.imwrite('/tmp/da3pc.png', np.hstack(out))
