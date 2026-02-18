import os
import argparse

import cv2
import numpy as np
import torch

from model_fan.MTFAN import FAN, GeoDistill


def center_crop_square(img):
    h, w = img.shape[:2]
    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    return img[y1:y1 + side, x1:x1 + side]


def draw_points(image_bgr, pts, color=(0, 255, 0), radius=3):
    for x, y in pts:
        cv2.circle(image_bgr, (int(x), int(y)), radius, color, -1)


def main():
    parser = argparse.ArgumentParser(description='Visualize predictions on arbitrary images')
    parser.add_argument('--input', required=True, help='Image file or folder')
    parser.add_argument('--checkpoint', required=True, help='Path to FAN checkpoint')
    parser.add_argument('--out_dir', default='vis_custom', help='Output directory')
    parser.add_argument('--size', type=int, default=128, help='Input image size')
    parser.add_argument('--npts', type=int, default=10, help='Number of landmarks')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = FAN(1, n_points=args.npts).to(device)
    net_dict = net.state_dict()
    ckpt = torch.load(args.checkpoint, map_location=device)
    ckpt = {k: v for k, v in ckpt.items() if (k in net_dict)}
    ckpt = {k: v for k, v in ckpt.items() if ckpt[k].shape == net_dict[k].shape}
    net_dict.update(ckpt)
    net.load_state_dict(net_dict, strict=True)
    net.eval()

    bot = GeoDistill(sigma=0.5, temperature=0.1, out_res=int(args.size / 4)).to(device)

    if os.path.isdir(args.input):
        images = [os.path.join(args.input, f) for f in os.listdir(args.input)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    else:
        images = [args.input]

    with torch.no_grad():
        for img_path in images:
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue
            img_bgr = center_crop_square(img_bgr)
            img_bgr = cv2.resize(img_bgr, (args.size, args.size), interpolation=cv2.INTER_LINEAR)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            img_t = torch.from_numpy(img_rgb).permute(2, 0, 1).unsqueeze(0).to(device)

            H, _ = net(img_t)
            _, pts = bot(H)
            heatmap_size = H.shape[-1]
            scale = float(args.size) / float(heatmap_size)
            pts = pts[0].cpu().numpy() * scale

            draw_points(img_bgr, pts, color=(0, 255, 0), radius=3)
            out_path = os.path.join(args.out_dir, os.path.basename(img_path))
            cv2.imwrite(out_path, img_bgr)


if __name__ == '__main__':
    main()
