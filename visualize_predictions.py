import os
import argparse

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from model_fan.MTFAN import FAN, GeoDistill
from database.databases import Full_DB


def draw_points(image_bgr, pts, color, radius=2):
    for x, y in pts:
        cv2.circle(image_bgr, (int(x), int(y)), radius, color, -1)


def main():
    parser = argparse.ArgumentParser(description='Visualize predicted landmarks')
    parser.add_argument('--data_path', required=True, help='Path to CelebA image folder')
    parser.add_argument('--db', default='CelebA', help='Database name')
    parser.add_argument('--checkpoint', required=True, help='Path to FAN checkpoint')
    parser.add_argument('--out_dir', default='vis', help='Output directory')
    parser.add_argument('--num_images', type=int, default=20, help='Number of images to save')
    parser.add_argument('--size', type=int, default=128, help='Input image size')
    parser.add_argument('--tight', type=int, default=70, help='Tight value')
    parser.add_argument('--npts', type=int, default=10, help='Number of landmarks')
    parser.add_argument('--show_gt', action='store_true', help='Overlay ground-truth points if available')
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

    dataset = Full_DB(
        path=args.data_path,
        size=args.size,
        flip=False,
        angle=0.0,
        tight=args.tight,
        db=args.db,
        affine=True,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=True, num_workers=2, pin_memory=False)

    saved = 0
    with torch.no_grad():
        for sample in loader:
            img = sample['Im'].to(device)
            H, _ = net(img)
            _, pts = bot(H)
            heatmap_size = H.shape[-1]
            scale = float(args.size) / float(heatmap_size)
            pts = pts[0].cpu().numpy() * scale

            img_np = img[0].cpu().numpy().transpose(1, 2, 0)
            img_np = np.clip(img_np * 255.0, 0, 255).astype(np.uint8)
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            draw_points(img_bgr, pts, color=(0, 255, 0), radius=3)

            if args.show_gt and 'pts' in sample:
                gt = sample['pts'][0].numpy()
                draw_points(img_bgr, gt, color=(0, 0, 255), radius=2)

            out_path = os.path.join(args.out_dir, f'pred_{saved:04d}.jpg')
            cv2.imwrite(out_path, img_bgr)
            saved += 1
            if saved >= args.num_images:
                break


if __name__ == '__main__':
    main()
