#!/usr/bin/env python3
"""
Real-time WHAM webcam demo — full pipeline, pipelined.

Architecture:
  Main thread    : capture → numpy-composite cached mesh → imshow  (30 fps, no GPU)
  Inference thread: YOLO → ViTPose → HMR2 → WHAM → render mesh once → cache

The display is never blocked by GPU inference.
The mesh re-renders only when WHAM produces new vertices (~once per second).
Between WHAM calls the cached mesh overlay is stamped onto each new live frame
with a pure-numpy operation (<1 ms).

Usage:
  python wham_realtime.py --camera 0
  python wham_realtime.py --camera 2 --buffer 30 --step 10
  python wham_realtime.py --camera 0 --save output.mp4
"""

import argparse
import os.path as osp
import queue
import threading
from collections import deque

import cv2
import numpy as np
import torch
from loguru import logger
from mmpose.apis import inference_top_down_pose_model

from configs.config import get_cfg_defaults
from lib.data.datasets import CustomDataset
from lib.models import build_network, build_body_model
from lib.models.preproc.detector import DetectionModel
from lib.models.preproc.extractor import FeatureExtractor
from lib.models.preproc.backbone.utils import process_image
from lib.vis.renderer import Renderer

DEVICE  = 'cuda'
VIS_THR = 0.3


class WHAMRealtime:
    def __init__(self, cfg, camera_id=0, buffer_size=30, step=10, save_path=None):
        self.cfg         = cfg
        self.camera_id   = camera_id
        self.buffer_size = buffer_size
        self.step        = step
        self.save_path   = save_path

        logger.info("Loading YOLO + ViTPose ...")
        self.detector = DetectionModel(DEVICE)

        logger.info("Loading HMR2 ...")
        self.extractor = FeatureExtractor(DEVICE, flip_eval=False)

        logger.info("Loading WHAM ...")
        smpl_bs      = cfg.TRAIN.BATCH_SIZE * cfg.DATASET.SEQLEN
        self.smpl    = build_body_model(DEVICE, smpl_bs)
        self.network = build_network(cfg, self.smpl)
        self.network.eval()

        # Renderer — only used from inference thread
        self.renderer     = None
        self.width        = None
        self.height       = None
        self.focal_length = None

        # ── Shared mesh overlay (inference thread writes, main thread reads) ───
        # mesh_rgb  : (H, W, 3) uint8  — mesh pixels rendered on black background
        # mesh_mask : (H, W)    bool   — True where mesh is visible
        self._overlay_lock = threading.Lock()
        self._mesh_rgb  = None
        self._mesh_mask = None

        # Single-slot frame queue: main thread → inference thread
        self._frame_q = queue.Queue(maxsize=1)

        # Sliding-window buffers — only touched by inference thread
        self._kp_buf     = deque(maxlen=buffer_size)
        self._bbox_buf   = deque(maxlen=buffer_size)
        self._feat_buf   = deque(maxlen=buffer_size)
        self._norm_t_buf = deque(maxlen=buffer_size)
        self._detect_count = 0

        logger.info("Ready.")

    # ── Renderer ──────────────────────────────────────────────────────────────
    def _init_renderer(self, width, height):
        self.width        = int(width)
        self.height       = int(height)
        self.focal_length = (width ** 2 + height ** 2) ** 0.5
        self.renderer     = Renderer(
            self.width, self.height, self.focal_length,
            DEVICE, self.smpl.faces,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────
    def _pick_primary(self, pose_results):
        if not pose_results:
            return None
        cx0, cy0 = self.width / 2, self.height / 2
        return min(
            pose_results,
            key=lambda r: ((r['bbox'][0] + r['bbox'][2]) / 2 - cx0) ** 2
                        + ((r['bbox'][1] + r['bbox'][3]) / 2 - cy0) ** 2,
        )

    def _kp_to_bbox(self, kp, s_factor=1.2):
        valid = kp[kp[:, 2] > VIS_THR]
        if len(valid) < 2:
            return None
        x0, y0 = valid[:, 0].min(), valid[:, 1].min()
        x1, y1 = valid[:, 0].max(), valid[:, 1].max()
        return np.array(
            [(x0 + x1) / 2, (y0 + y1) / 2,
             max(x1 - x0, y1 - y0) * s_factor / 200.0],
            dtype=np.float32,
        )

    # ── Render mesh → cache overlay (inference thread only) ───────────────────
    def _cache_mesh_overlay(self, verts):
        """
        Render SMPL mesh onto a black background, then store the mesh pixels
        and their mask so the main thread can composite cheaply.
        """
        black = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        rendered = self.renderer.render_mesh(verts.float(), black, colors=[0.8, 0.8, 0.8])
        # rendered: (H, W, 3), mesh pixels are non-zero, background is 0
        if isinstance(rendered, np.ndarray):
            mesh_rgb = rendered.astype(np.uint8)
        else:
            mesh_rgb = np.array(rendered, dtype=np.uint8)
        mesh_mask = mesh_rgb.any(axis=-1)   # True where the mesh was painted

        with self._overlay_lock:
            self._mesh_rgb  = mesh_rgb
            self._mesh_mask = mesh_mask

    # ── Detection + feature extraction ────────────────────────────────────────
    @torch.no_grad()
    def _detect_and_extract(self, frame_bgr):
        xyxys = self.detector.bbox_model.predict(
            frame_bgr, device=DEVICE, classes=0,
            conf=0.5, save=False, verbose=False,
        )[0].boxes.xyxy.detach().cpu().numpy()

        if len(xyxys) == 0:
            return None

        pose_results, _ = inference_top_down_pose_model(
            self.detector.pose_model,
            frame_bgr,
            person_results=[{'bbox': b} for b in xyxys],
            format='xyxy', return_heatmap=False, outputs=None,
        )

        person = self._pick_primary(pose_results)
        if person is None:
            return None

        kp   = person['keypoints']
        bbox = self._kp_to_bbox(kp)
        if bbox is None:
            return None

        cx, cy, scale = bbox
        img_rgb     = frame_bgr[..., ::-1].copy()
        norm_img, _ = process_image(img_rgb, [cx, cy], scale, 256, 256)
        norm_t      = torch.from_numpy(norm_img).unsqueeze(0).to(DEVICE)
        feature     = self.extractor.model(norm_t, encode=True)
        return kp, bbox, norm_t, feature.cpu()

    # ── WHAM inference ────────────────────────────────────────────────────────
    @torch.no_grad()
    def _run_wham(self):
        T       = len(self._kp_buf)
        first_t = self._norm_t_buf[0]

        go, bp, be, _ = self.extractor.model(first_t, encode=False)

        tracking_results = {
            0: {
                'frame_id':           np.arange(T),
                'keypoints':          np.stack(self._kp_buf),
                'bbox':               np.stack(self._bbox_buf),
                'features':           torch.cat(list(self._feat_buf)),
                'init_global_orient': go.cpu(),
                'init_body_pose':     bp.cpu(),
                'init_betas':         be.cpu(),
            }
        }

        slam_results       = np.zeros((T, 7))
        slam_results[:, 3] = 1.0

        dataset = CustomDataset(
            self.cfg, tracking_results, slam_results,
            self.width, self.height, fps=30,
        )
        _id, x, inits, feats_t, mask, init_root, cam_angvel, frame_id, kwargs = \
            dataset.load_data(0)

        pred = self.network(
            x, inits, feats_t,
            mask=mask, init_root=init_root, cam_angvel=cam_angvel,
            return_y_up=True, **kwargs,
        )

        # verts_cam: (T, 6890, 3),  trans_cam: (T, 3)
        verts = (pred['verts_cam'][-1] + pred['trans_cam'][-1]).to(DEVICE)
        self._cache_mesh_overlay(verts)

    # ── Inference loop (background thread) ────────────────────────────────────
    def _inference_loop(self):
        while True:
            frame = self._frame_q.get()
            if frame is None:
                break

            try:
                result = self._detect_and_extract(frame)
            except Exception as e:
                logger.warning(f"Detection error: {e}")
                continue

            if result is None:
                continue

            kp, bbox, norm_t, feat = result
            self._kp_buf.append(kp)
            self._bbox_buf.append(bbox)
            self._feat_buf.append(feat)
            self._norm_t_buf.append(norm_t)
            self._detect_count += 1

            if (len(self._kp_buf) == self.buffer_size
                    and self._detect_count % self.step == 0):
                try:
                    self._run_wham()
                except Exception as e:
                    logger.warning(f"WHAM error: {e}")

    # ── Main loop (capture + display, no GPU) ─────────────────────────────────
    def run(self):
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {self.camera_id}")
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._init_renderer(W, H)
        logger.info(f"Camera {W}x{H} @ {fps:.0f} fps | buffer={self.buffer_size} step={self.step}")

        writer = None
        if self.save_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(self.save_path, fourcc, fps, (W, H))

        worker = threading.Thread(target=self._inference_loop, daemon=True)
        worker.start()
        logger.info("Running — press 'q' to quit.  Mesh appears after ~30 detected frames.")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Push latest frame (drop stale one if inference is busy)
            if self._frame_q.full():
                try:
                    self._frame_q.get_nowait()
                except queue.Empty:
                    pass
            try:
                self._frame_q.put_nowait(frame)
            except queue.Full:
                pass

            # Fast numpy composite: stamp cached mesh onto live frame
            img_rgb = frame[..., ::-1].copy()
            with self._overlay_lock:
                mesh_rgb  = self._mesh_rgb
                mesh_mask = self._mesh_mask

            if mesh_rgb is not None:
                img_rgb[mesh_mask] = mesh_rgb[mesh_mask]

            display_bgr = img_rgb[..., ::-1]
            if writer:
                writer.write(display_bgr)
            cv2.imshow('WHAM Full Pipeline (q to quit)', display_bgr)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self._frame_q.put(None)
        worker.join(timeout=5)
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
        logger.info("Done.")


def main():
    parser = argparse.ArgumentParser(description='Real-time WHAM demo (full pipeline)')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--buffer', type=int, default=30,
                        help='Sliding window size in frames (default 30)')
    parser.add_argument('--step',   type=int, default=10,
                        help='Run WHAM every N frames (default 10)')
    parser.add_argument('--save',   type=str, default=None)
    args = parser.parse_args()

    cfg = get_cfg_defaults()
    cfg.merge_from_file('configs/yamls/demo.yaml')

    demo = WHAMRealtime(
        cfg,
        camera_id=args.camera,
        buffer_size=args.buffer,
        step=args.step,
        save_path=args.save,
    )
    demo.run()


if __name__ == '__main__':
    main()
