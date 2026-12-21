"""SAM 2 video: point at the item once, let SAM 2's memory follow it through the video."""
import sys, json, cv2, numpy as np, torch, time
from transformers import Sam2VideoModel, Sam2VideoProcessor
name = sys.argv[1]; start = int(sys.argv[2]); step = int(sys.argv[3]) if len(sys.argv) > 3 else 2
D = f'/home/claude/real/inhand/{name}/'; A = json.load(open(f'/home/claude/real/inhand/{name}_hands.json')); n = len(A)
idx = list(range(start, n + 1, step))
frames = [cv2.cvtColor(cv2.resize(cv2.imread(D + f'{i:03d}.jpg'), (360, 640)), cv2.COLOR_BGR2RGB) for i in idx]
H, W = frames[0].shape[:2]
model = Sam2VideoModel.from_pretrained('facebook/sam2.1-hiera-tiny').eval(); proc = Sam2VideoProcessor.from_pretrained('facebook/sam2.1-hiera-tiny')
sess = proc.init_video_session(video=frames, inference_device='cpu', dtype=torch.float32)
# Prompt on the first frame: points inside the good cut-out, not-this points on the fingertips
import os
if os.environ.get('POS'):
    pos = [[float(a) * W, float(b) * H] for a, b in (q.split(':') for q in os.environ['POS'].split(','))]
else:
    m = cv2.resize(cv2.imread(D + f'{start:03d}.s.png', 0), (W, H)) > 0
    dt = cv2.distanceTransform(m.astype('u1'), cv2.DIST_L2, 5); pos = []
    for _ in range(3):
        y, x = np.unravel_index(dt.argmax(), dt.shape); pos.append([int(x), int(y)]); cv2.circle(dt, (int(x), int(y)), int(dt.max() * 1.5) + 5, 0, -1)
neg = [[float(p[0] * W), float(p[1] * H)] for h in A[start - 1] for k, p in enumerate(h['pts']) if k in (4, 8, 12, 16, 20)]
pts = pos + neg; lab = [1] * len(pos) + [0] * len(neg)
proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=1, input_points=[[pts]], input_labels=[[lab]])
model(inference_session=sess, frame_idx=0)
t = time.time(); got = 0
with torch.no_grad():
    for out in model.propagate_in_video_iterator(sess):
        mk = proc.post_process_masks([out.pred_masks], original_sizes=[[H, W]], binarize=True)[0][0, 0].numpy().astype('u1')
        i = idx[out.frame_idx]; cv2.imwrite(D + f'{i:03d}.v.png', mk * 255); got += 1
print('frames', got, 'secs', round(time.time() - t))
