import os
import cv2
import numpy as np
import torch

from model_fan.MTFAN import FAN, GeoDistill

# ---- settings ----
VIDEO_PATH = r"/mnt/e/CGB_ULD-main/Exp_10/video.mp4"
CHECKPOINT = r"/mnt/e/CGB_ULD-main/Exp_10/model_65.fan.pth"
OUT_VIDEO = r"/mnt/e/CGB_ULD-main/Exp_10/video_keypoints.mp4"

INPUT_SIZE = 128
NPTS = 10

# ---- load model ----
device = "cuda" if torch.cuda.is_available() else "cpu"
net = FAN(1, n_points=NPTS).to(device)
net_dict = net.state_dict()
ckpt = torch.load(CHECKPOINT, map_location=device)
ckpt = {k: v for k, v in ckpt.items() if k in net_dict and v.shape == net_dict[k].shape}
net_dict.update(ckpt)
net.load_state_dict(net_dict, strict=True)
net.eval()

bot = GeoDistill(sigma=0.5, temperature=0.1, out_res=int(INPUT_SIZE / 4)).to(device)

def center_crop_square(img):
    h, w = img.shape[:2]
    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    return img[y1:y1 + side, x1:x1 + side]

def draw_points(image_bgr, pts, color=(0, 255, 0), radius=3):
    for x, y in pts:
        cv2.circle(image_bgr, (int(x), int(y)), radius, color, -1)

# ---- video IO ----
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

fps = cap.get(cv2.CAP_PROP_FPS) or 25
orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (orig_w, orig_h))

frame_idx = 0
with torch.no_grad():
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        # preprocess
        crop = center_crop_square(frame_bgr)
        crop_resized = cv2.resize(crop, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        img_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        img_t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)

        # forward
        H, _ = net(img_t)
        _, pts = bot(H)

        # scale points back to crop_resized
        heatmap_size = H.shape[-1]
        scale = float(INPUT_SIZE) / float(heatmap_size)
        pts = pts[0].cpu().numpy() * scale

        # draw on crop_resized then paste back to original frame
        draw_points(crop_resized, pts, color=(0, 255, 0), radius=3)

        # paste crop back into original frame
        h, w = frame_bgr.shape[:2]
        side = min(h, w)
        y1 = (h - side) // 2
        x1 = (w - side) // 2
        frame_bgr[y1:y1 + side, x1:x1 + side] = cv2.resize(
            crop_resized, (side, side), interpolation=cv2.INTER_LINEAR
        )

        writer.write(frame_bgr)
        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f"Processed {frame_idx} frames")

cap.release()
writer.release()
print("Saved:", OUT_VIDEO)