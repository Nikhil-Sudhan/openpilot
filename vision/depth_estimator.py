import cv2
import numpy as np
import torch


class DepthEstimator:
    """MiDaS-based monocular depth estimation for obstacle detection."""

    def __init__(self, model_type="MiDaS_small", device="cpu"):
        self.model_type = model_type
        self.device = torch.device(device)
        self.model = None
        self.transform = None
        self._loaded = False

    def load_model(self):
        """Download and load the MiDaS model from torch hub."""
        print(f"[Depth] Loading MiDaS model: {self.model_type} ...")
        self.model = torch.hub.load(
            "intel-isl/MiDaS", self.model_type, trust_repo=True
        )
        self.model.to(self.device)
        self.model.eval()

        midas_transforms = torch.hub.load(
            "intel-isl/MiDaS", "transforms", trust_repo=True
        )
        if self.model_type in ("DPT_Large", "DPT_Hybrid"):
            self.transform = midas_transforms.dpt_transform
        else:
            self.transform = midas_transforms.small_transform

        self._loaded = True
        print("[Depth] Model loaded successfully.")

    def estimate(self, frame):
        """
        Run depth estimation on a BGR frame.
        Returns:
            depth_map: float32 array (H, W) normalised to [0, 1].
                       Higher values = closer to camera.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        input_batch = self.transform(rgb).to(self.device)

        with torch.no_grad():
            prediction = self.model(input_batch)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()

        depth = prediction.cpu().numpy()

        # Normalise to 0-1, where 1 = closest
        d_min, d_max = depth.min(), depth.max()
        if d_max - d_min > 1e-6:
            depth = (depth - d_min) / (d_max - d_min)
        else:
            depth = np.zeros_like(depth)

        return depth.astype(np.float32)

    def is_loaded(self):
        return self._loaded
