"""Item cut-out with MobileSAM, prompted by the hand finder (not-this points) and depth / the last frame (this point, box)."""
import cv2, numpy as np, json, sys, os
import onnxruntime as ort
sys.path.insert(0, '/home/claude/ihs'); from handmask import BONES, PALM
M = '/home/claude/dl/liyu/package/sam/'
enc = ort.InferenceSession(M + 'mobile_sam_image_encoder.onnx'); dec = ort.InferenceSession(M + 'sam_mask_decoder_single.onnx'); decm = ort.InferenceSession(M + 'sam_mask_decoder_multi.onnx')
L = 1024

def embed(rgb):
    h, w = rgb.shape[:2]; k = L / max(h, w)
    im = cv2.resize(rgb, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA).astype(np.float32)
    return enc.run(None, {'input_image': im})[0], k

def decode(emb, k, shape, pos, neg, box=None, prev=None):
    pts = [p for p in pos] + [q for q in neg]; lab = [1] * len(pos) + [0] * len(neg)
    if box is not None: pts += [box[:2], box[2:]]; lab += [2, 3]
    else: pts += [[0, 0]]; lab += [-1]
    c = (np.array(pts, np.float32) * k)[None]; l = np.array(lab, np.float32)[None]
    mi = np.zeros((1, 1, 256, 256), np.float32); hm = np.zeros(1, np.float32)
    if prev is not None: mi = prev; hm[:] = 1
    masks, iou, low = dec.run(None, {'image_embeddings': emb, 'point_coords': c, 'point_labels': l, 'mask_input': mi, 'has_mask_input': hm, 'orig_im_size': np.array(shape[:2], np.float32)})
    return masks[0, 0] > 0, float(iou[0, 0]), low[:, :1]

def decode3(emb, k, shape, pos, neg):
    """Three sizes for one click: a small part, a bigger part, the whole thing"""
    pts = [p for p in pos] + [q for q in neg] + [[0, 0]]; lab = [1] * len(pos) + [0] * len(neg) + [-1]
    c = (np.array(pts, np.float32) * k)[None]; l = np.array(lab, np.float32)[None]
    masks, iou, low = decm.run(None, {'image_embeddings': emb, 'point_coords': c, 'point_labels': l, 'mask_input': np.zeros((1, 1, 256, 256), np.float32), 'has_mask_input': np.zeros(1, np.float32), 'orig_im_size': np.array(shape[:2], np.float32)})
    return [(masks[0, j] > 0, float(iou[0, j]), low[:, j:j + 1]) for j in range(1, masks.shape[1])]

def hist(lab_im, m):
    a = lab_im[m][::5]
    if len(a) < 20: return None
    h, _, _ = np.histogram2d(a[:, 1], a[:, 2], bins=16, range=[[0, 255], [0, 255]]); h = h.ravel(); return h / h.sum()
def like(h1, h2): return float(np.sum(np.sqrt(h1 * h2))) if h1 is not None and h2 is not None else 0.5

def handbits(hands, W, H):
    model = np.zeros((H, W), 'u1'); neg = []; grip = None; pw = 50
    for h in hands:
        p = np.array(h['pts'])[:, :2] * [W, H]; pw = np.linalg.norm(p[5] - p[17])
        c = p[PALM].mean(0); cv2.fillPoly(model, [((p[PALM] - c) * 1.2 + c).astype(np.int32)], 1)
        for a, b in BONES: cv2.line(model, tuple(p[a].astype(int)), tuple(p[b].astype(int)), 1, max(3, int(pw * .4)))
        neg += [p[i] for i in (4, 8, 12, 16, 20, 0)]
        grip = p[[0, 5, 9, 13, 17, 4, 8]].mean(0)
    return model, neg, grip, pw

def run(name, frames=None, step=1, out=None):
    D = f'/home/claude/real/inhand/{name}/'; A = json.load(open(f'/home/claude/real/inhand/{name}_hands.json')); n = len(A)
    prev_mask = None; prev_low = None; res = {}; memory = None; areas = []
    for i in (frames or range(1, n + 1, step)):
        bgr = cv2.imread(D + f'{i:03d}.jpg'); H, W = bgr.shape[:2]; rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        model, neg, grip, pw = handbits(A[i - 1], W, H)
        d = np.load(D + f'{i:03d}.npy') if os.path.exists(D + f'{i:03d}.npy') else None
        emb, k = embed(rgb)
        dd = cv2.resize(d, (W, H)) if d is not None else None
        if dd is not None: dd = (dd - np.percentile(dd, 2)) / (np.percentile(dd, 98) - np.percentile(dd, 2) + 1e-6)
        cands = []; box = None
        if prev_mask is not None and prev_mask.sum() > 500:
            ys, xs = np.nonzero(prev_mask); box = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
            pad = 0.15 * max(box[2] - box[0], box[3] - box[1]); box += [-pad, -pad, pad, pad]
            free = (prev_mask > 0) & (model == 0)
            if free.sum() > 200:
                dt = cv2.distanceTransform(free.astype('u1'), cv2.DIST_L2, 5); y, x = np.unravel_index(dt.argmax(), dt.shape); cands.append(([x, y], box))
        # Skin colour from the fingertips, to tell the hand's own outline from the item's
        lab_im = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        tips = [q for q in neg[:5]] if neg else []
        sk = np.array([lab_im[min(H - 1, max(0, int(q[1]))), min(W - 1, max(0, int(q[0])))] for q in tips]) if tips else None
        skin_med = np.median(sk, 0) if sk is not None and len(sk) else None
        quick = None
        if cands and cands[0][1] is not None:
            pt, bx = cands[0]; m, iou, low = decode(emb, k, (H, W), [pt], neg, bx)
            n_, lab = cv2.connectedComponents(m.astype('u1')); kk = lab[int(pt[1]), int(pt[0])]
            if kk > 0: m = lab == kk
            a = m.sum(); inhand = ((model > 0) & m).sum() / max(1, a)
            grow = a / max(1, prev_mask.sum())
            bd = (m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum()) / (2 * (W + H))
            hm = hist(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32), m)
            if iou > 0.85 and inhand < 0.3 and 0.7 < grow < 1.4 and bd < 0.02 and (memory is None or like(hm, memory) > 0.75):
                nr = float(dd[m].mean()) if dd is not None else 0.5
                quick = (like(hm, memory) ** 2 * iou * min(1, (a / (W * H) / 0.08)) ** 0.6 * (0.3 + nr) * 1.15, m, iou, low, pt)
        # Every few frames, or if the item seems to have shrunk, look afresh and let the best outline win
        if quick is not None:
            areas.append(quick[1].sum()); typical = np.median(areas[-15:])
            fresh = (i % 8 == 0) or quick[1].sum() < 0.75 * typical
            if not fresh: cands = []
            else: cands = [c for c in cands if c[1] is None]
        if grip is not None and quick is None:
            g = max(12, int(pw * 0.45))
            for gy in range(-4, 5, 2):
                for gx in range(-4, 5, 2):
                    x, y = int(grip[0] + gx * g), int(grip[1] + gy * g)
                    if 0 <= x < W and 0 <= y < H and not model[y, x]: cands.append(([x, y], None))
            if dd is not None:
                zone = np.zeros((H, W), 'u1'); cv2.circle(zone, tuple(grip.astype(int)), int(pw * 2.2), 1, -1)
                for excl in (True, False):
                    cand = (zone > 0) & ((model == 0) if excl else True)
                    if cand.sum() > 100:
                        thr = np.percentile(dd[cand], 85); sel = (cand & (dd >= thr)).astype('u1')
                        dt = cv2.distanceTransform(sel, cv2.DIST_L2, 5); y, x = np.unravel_index(dt.argmax(), dt.shape); cands.append(([x, y], None))
        if not cands and quick is None: res[i] = np.zeros((H, W), 'u1'); prev_mask = None; continue
        best = quick
        tries = []
        for pt, bx in cands:
            for m, iou, low in (decode3(emb, k, (H, W), [pt], neg) if bx is None else [decode(emb, k, (H, W), [pt], neg, bx)]): tries.append((pt, bx, m, iou, low))
        for pt, bx, m, iou, low in tries:
            n_, lab = cv2.connectedComponents(m.astype('u1')); kk = lab[int(pt[1]), int(pt[0])]
            if kk > 0: m = lab == kk
            a = m.sum()
            if a < 300: continue
            border = (m[0].sum() + m[-1].sum() + m[:, 0].sum() + m[:, -1].sum()) / (2 * (W + H))
            nearness = float(dd[m].mean()) if dd is not None else 0.5
            inhand = ((model > 0) & m).sum() / a
            size = a / (W * H)
            skin = 0.0
            if skin_med is not None:
                dl = lab_im[m][::7] - skin_med; skin = float((np.abs(dl[:, 1]) < 8).mean() * (np.abs(dl[:, 2]) < 10).mean()) if len(dl) else 0
                skin = float(((np.abs(dl[:, 1]) < 8) & (np.abs(dl[:, 2]) < 10)).mean())
            cover = ((model > 0) & m).sum() / max(1, (model > 0).sum())
            if cover > 0.55 and skin > 0.35: continue
            cm = like(hist(lab_im, m), memory) if memory is not None else 0.7
            sc = cm ** 2 * iou * (1 - 0.35 * skin) * (0.15 if border > 0.04 else 1 - 4 * border) * min(1, (size / 0.08)) ** 0.6 * (0.3 + nearness) * (1 - 0.7 * inhand) * (0.3 if size > 0.35 else 1) * (1.15 if bx is not None else 1)
            if best is None or sc > best[0]: best = (sc, m, iou, low, pt)
        if best is None: res[i] = np.zeros((H, W), 'u1'); prev_mask = None; continue
        _, m, iou, low, pt = best; pos = [pt]
        hm = hist(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32), m)
        if hm is not None and iou > 0.85: memory = hm if memory is None else 0.9 * memory + 0.1 * hm
        res[i] = m.astype('u1'); prev_mask = m; prev_low = low
        if out: cv2.imwrite(out.format(i), res[i] * 255)
        print(i, 'iou', round(iou, 2), 'px', int(m.sum()), flush=True)
    return res

if __name__ == '__main__':
    name = sys.argv[1]; fr = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 and sys.argv[2] != 'all' else None
    r = run(name, fr, out=('/home/claude/real/inhand/' + name + '/{:03d}.s.png') if fr is None else None)
    ims = []
    for i in (fr or [])[:9]:
        im = cv2.imread(f'/home/claude/real/inhand/{name}/{i:03d}.jpg'); m = r[i] > 0
        im[m] = (im[m] * .4 + np.array([0, 255, 0]) * .6).astype('u1'); ims.append(cv2.resize(im, (216, 384)))
    if ims: cv2.imwrite(f'/tmp/sam_{name}.jpg', np.hstack(ims))
