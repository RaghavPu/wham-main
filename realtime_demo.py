#!/usr/bin/env python3
"""
Real-time WHAM webcam demo.

Fast mode (default):  YOLO bbox → HMR2 → SMPL mesh per frame.
                      No ViTPose, no WHAM temporal model.
                      Target: 15-30 FPS on RTX 5090.

Usage:
  python realtime_demo.py --camera 0
  python realtime_demo.py --camera 0 --save output.mp4
  python realtime_demo.py --camera 0 --skip 2   # process every 2nd frame
"""

import argparse
import os.path as osp

import cv2
import torch
import numpy as np
from ultralytics import YOLO
from loguru import logger

from configs.config import get_cfg_defaults
from lib.models import build_body_model
from lib.models.preproc.extractor import FeatureExtractor
from lib.models.preproc.backbone.utils import process_image
from lib.models.smpl import cam_crop2full
from lib.vis.renderer import Renderer

DEVICE      = 'cuda'
BBOX_CONF   = 0.5    # YOLO confidence threshold
S_FACTOR    = 1.2   # bbox padding factor

ROOT_DIR = osp.abspath(f"{__file__}/../")


def xyxy_to_cxcys(bbox, s_factor=S_FACTOR):
    """Convert [x1,y1,x2,y2] bbox to [cx, cy, scale] where scale=size/200."""
    cx    = (bbox[0] + bbox[2]) / 2.0
    cy    = (bbox[1] + bbox[3]) / 2.0
    scale = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 200.0 * s_factor
    return cx, cy, scale


class FastRealtimeWHAM:
    def __init__(self, cfg, camera_id=0, skip=1, save_path=None):
        self.camera_id = camera_id
        self.skip      = skip          # process every Nth frame
        self.save_path = save_path

        logger.info("Loading YOLO...")
        self.yolo = YOLO(osp.join(ROOT_DIR, 'checkpoints', 'yolov8x.pt'))

        logger.info("Loading HMR2...")
        self.extractor = FeatureExtractor(DEVICE, cfg.FLIP_EVAL)

        logger.info("Loading SMPL...")
        self.smpl = build_body_model(DEVICE, 1)

        self.renderer     = None
        self.focal_length = None
        self.width        = None
        self.height       = None

        # Cache last rendered frame so skipped frames still show mesh
        self.last_rgb = None

        logger.info("Ready.")

    def init_renderer(self, width, height):
        self.width        = int(width)
        self.height       = int(height)
        self.focal_length = (width ** 2 + height ** 2) ** 0.5
        self.renderer     = Renderer(
            self.width, self.height, self.focal_length,
            DEVICE, self.smpl.faces
        )

    @torch.no_grad()
    def process_frame(self, frame_bgr):
        """Run YOLO + HMR2 on one frame. Returns rendered RGB image."""
        # ── YOLO person detection ──────────────────────────────────────────
        results = self.yolo.predict(
            frame_bgr, device=DEVICE, classes=0,
            conf=BBOX_CONF, save=False, verbose=False
        )
        bboxes = results[0].boxes.xyxy.cpu().numpy()  # (N, 4)

        img_rgb = frame_bgr[..., ::-1].copy()

        for bbox in bboxes:
            cx, cy, scale = xyxy_to_cxcys(bbox)
            if scale <= 0:
                continue

            # ── HMR2: crop → SMPL params ──────────────────────────────────
            norm_img, _ = process_image(img_rgb, [cx, cy], scale, 256, 256)
            norm_t = torch.from_numpy(norm_img).unsqueeze(0).to(DEVICE)

            global_orient, body_pose, betas, pred_cam = \
                self.extractor.model(norm_t, encode=False)

            # ── SMPL forward → vertices in model space ────────────────────
            smpl_out = self.smpl.get_output(
                body_pose=body_pose,
                global_orient=global_orient,
                betas=betas,
                pose2rot=False
            )

            # ── Weak-perspective cam → 3D camera-space translation ────────
            translation = cam_crop2full(
                pred_cam.cpu(),
                torch.tensor([[cx, cy]]).float(),
                torch.tensor([scale]).float(),
                torch.tensor([[self.height, self.width]]).float(),
                torch.tensor([self.focal_length]).float()
            ).to(DEVICE)                                   # (1, 3)

            verts = smpl_out.vertices[0] + translation    # (6890, 3)

            # ── Render mesh onto image ────────────────────────────────────
            try:
                img_rgb = self.renderer.render_mesh(
                    verts.float(), img_rgb, colors=[0.8, 0.8, 0.8]
                )
            except Exception as e:
                logger.warning(f"Render error: {e}")

        return img_rgb

    def run(self):
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {self.camera_id}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.init_renderer(W, H)
        logger.info(f"Camera {W}x{H} @ {fps} fps  |  skip={self.skip}")

        writer = None
        if self.save_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(self.save_path, fourcc, fps, (W, H))

        frame_idx = 0
        logger.info("Running — press 'q' to quit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % self.skip == 0:
                display_rgb  = self.process_frame(frame)
                self.last_rgb = display_rgb
            else:
                # Reuse last result for skipped frames (no stale-mesh lag)
                display_rgb = self.last_rgb if self.last_rgb is not None \
                              else frame[..., ::-1].copy()

            display_bgr = display_rgb[..., ::-1]

            if writer:
                writer.write(display_bgr)

            cv2.imshow('WHAM Real-Time (q to quit)', display_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            frame_idx += 1

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        logger.info("Done.")


def main():
    parser = argparse.ArgumentParser(description='Real-time WHAM webcam demo')
    parser.add_argument('--camera', type=int,   default=0,
                        help='Camera device ID (default: 0)')
    parser.add_argument('--skip',   type=int,   default=1,
                        help='Process every Nth frame (default: 1 = every frame)')
    parser.add_argument('--save',   type=str,   default=None,
                        help='Path to save output video (optional)')
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file('configs/yamls/demo.yaml')

    demo = FastRealtimeWHAM(
        cfg,
        camera_id=args.camera,
        skip=args.skip,
        save_path=args.save,
    )
    demo.run()


if __name__ == '__main__':
    main()
