"""
SAM (Segment Anything Model) wrapper for agriculture field segmentation.

This module provides a wrapper around Facebook's SAM2 model for
segmenting agriculture fields from satellite imagery.
"""

import logging
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass

import numpy as np
import torch

from .config import SAMConfig

logger = logging.getLogger(__name__)


@dataclass
class SegmentationResult:
    """Result of a segmentation operation."""

    mask: np.ndarray  # Binary mask (H, W)
    score: float  # Confidence score
    area_pixels: int  # Area in pixels
    bbox: Tuple[int, int, int, int]  # Bounding box (x1, y1, x2, y2)
    stability_score: Optional[float] = None


class SAMSegmenter:
    """
    Wrapper for SAM2 model for image segmentation.

    Supports both point-based prompting and automatic mask generation.
    """

    # Model download URLs
    MODEL_URLS = {
        "sam2.1_hiera_tiny": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
        "sam2.1_hiera_small": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
        "sam2.1_hiera_base_plus": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt",
        "sam2.1_hiera_large": "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt",
    }

    def __init__(self, config: SAMConfig):
        """
        Initialize the SAM segmenter.

        Args:
            config: SAMConfig instance
        """
        self.config = config
        self.device = torch.device(config.device)
        self.predictor = None
        self.mask_generator = None
        self._model_loaded = False

    def _download_model(self, checkpoint_path: Path) -> None:
        """Download model checkpoint if not present."""
        if checkpoint_path.exists():
            logger.info(f"Model checkpoint exists: {checkpoint_path}")
            return

        # Determine which model to download based on config
        model_name = self.config.model_config.replace(".", "_").replace("-", "_")

        # Find matching download URL
        download_url = None
        for key, url in self.MODEL_URLS.items():
            if model_name in key or key in model_name:
                download_url = url
                break

        if not download_url:
            # Default to large model
            download_url = self.MODEL_URLS["sam2.1_hiera_large"]

        logger.info(f"Downloading SAM2 model from {download_url}")

        import requests
        from tqdm import tqdm

        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        response = requests.get(download_url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get("content-length", 0))

        with open(checkpoint_path, "wb") as f:
            with tqdm(total=total_size, unit="B", unit_scale=True, desc="Downloading SAM2") as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

        logger.info(f"Model downloaded to {checkpoint_path}")

    def load_model(self) -> None:
        """Load the SAM2 model."""
        if self._model_loaded:
            return

        checkpoint_path = Path(self.config.model_checkpoint)

        # Download if needed
        self._download_model(checkpoint_path)

        logger.info(f"Loading SAM2 model from {checkpoint_path}")
        logger.info(f"Using device: {self.device}")

        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            # Build model
            sam2_model = build_sam2(
                self.config.model_config,
                str(checkpoint_path),
                device=self.device
            )

            # Create predictor
            self.predictor = SAM2ImagePredictor(sam2_model)

            # Create automatic mask generator if needed
            if self.config.use_automatic_mask_generator:
                from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

                self.mask_generator = SAM2AutomaticMaskGenerator(
                    model=sam2_model,
                    points_per_side=self.config.points_per_side,
                    pred_iou_thresh=self.config.pred_iou_thresh,
                    stability_score_thresh=self.config.stability_score_thresh,
                    min_mask_region_area=self.config.min_mask_region_area,
                )

            self._model_loaded = True
            logger.info("SAM2 model loaded successfully")

        except ImportError as e:
            raise ImportError(
                "SAM2 is not installed. Please install it with: "
                "pip install git+https://github.com/facebookresearch/sam2.git"
            ) from e

    def set_image(self, image: np.ndarray) -> None:
        """
        Set the image for segmentation.

        Args:
            image: RGB image as numpy array (H, W, 3)
        """
        if not self._model_loaded:
            self.load_model()

        logger.debug(f"Setting image with shape {image.shape}")
        self.predictor.set_image(image)

    def segment_point(
        self,
        point: Tuple[int, int],
        label: int = 1,
        multimask_output: bool = True
    ) -> List[SegmentationResult]:
        """
        Segment the field containing the given point.

        Args:
            point: (x, y) pixel coordinates of the point prompt
            label: 1 for foreground, 0 for background
            multimask_output: Whether to return multiple mask predictions

        Returns:
            List of SegmentationResult objects, sorted by score
        """
        if self.predictor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        point_coords = np.array([[point[0], point[1]]])
        point_labels = np.array([label])

        logger.debug(f"Segmenting at point {point} with label {label}")

        with torch.inference_mode():
            masks, scores, logits = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=multimask_output,
            )

        results = []
        for i, (mask, score) in enumerate(zip(masks, scores)):
            # Calculate bounding box
            y_indices, x_indices = np.where(mask)
            if len(y_indices) == 0:
                continue

            bbox = (
                int(x_indices.min()),
                int(y_indices.min()),
                int(x_indices.max()),
                int(y_indices.max())
            )

            results.append(SegmentationResult(
                mask=mask.astype(np.uint8),
                score=float(score),
                area_pixels=int(mask.sum()),
                bbox=bbox
            ))

        # Sort by score descending
        results.sort(key=lambda r: r.score, reverse=True)

        logger.info(f"Generated {len(results)} mask(s), best score: {results[0].score:.3f}" if results else "No masks generated")

        return results

    def segment_box(
        self,
        box: Tuple[int, int, int, int],
        multimask_output: bool = False
    ) -> List[SegmentationResult]:
        """
        Segment the field within the given bounding box.

        Args:
            box: (x1, y1, x2, y2) bounding box coordinates
            multimask_output: Whether to return multiple mask predictions

        Returns:
            List of SegmentationResult objects
        """
        if self.predictor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        box_np = np.array(box)

        logger.debug(f"Segmenting with box {box}")

        with torch.inference_mode():
            masks, scores, logits = self.predictor.predict(
                box=box_np,
                multimask_output=multimask_output,
            )

        results = []
        for mask, score in zip(masks, scores):
            y_indices, x_indices = np.where(mask)
            if len(y_indices) == 0:
                continue

            bbox = (
                int(x_indices.min()),
                int(y_indices.min()),
                int(x_indices.max()),
                int(y_indices.max())
            )

            results.append(SegmentationResult(
                mask=mask.astype(np.uint8),
                score=float(score),
                area_pixels=int(mask.sum()),
                bbox=bbox
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def segment_multiple_points(
        self,
        points: List[Tuple[int, int]],
        labels: Optional[List[int]] = None
    ) -> List[SegmentationResult]:
        """
        Segment using multiple point prompts.

        Args:
            points: List of (x, y) pixel coordinates
            labels: List of labels (1=foreground, 0=background). Defaults to all foreground.

        Returns:
            List of SegmentationResult objects
        """
        if self.predictor is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        if labels is None:
            labels = [1] * len(points)

        point_coords = np.array(points)
        point_labels = np.array(labels)

        logger.debug(f"Segmenting with {len(points)} points")

        with torch.inference_mode():
            masks, scores, logits = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                multimask_output=True,
            )

        results = []
        for mask, score in zip(masks, scores):
            y_indices, x_indices = np.where(mask)
            if len(y_indices) == 0:
                continue

            bbox = (
                int(x_indices.min()),
                int(y_indices.min()),
                int(x_indices.max()),
                int(y_indices.max())
            )

            results.append(SegmentationResult(
                mask=mask.astype(np.uint8),
                score=float(score),
                area_pixels=int(mask.sum()),
                bbox=bbox
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    def generate_all_masks(self, image: np.ndarray) -> List[SegmentationResult]:
        """
        Generate masks for all objects in the image using automatic mask generation.

        Args:
            image: RGB image as numpy array (H, W, 3)

        Returns:
            List of SegmentationResult objects for all detected regions
        """
        if not self.config.use_automatic_mask_generator:
            raise RuntimeError(
                "Automatic mask generator not enabled. "
                "Set use_automatic_mask_generator=True in config."
            )

        if self.mask_generator is None:
            self.load_model()

        logger.info("Generating masks for all objects in image")

        with torch.inference_mode():
            masks_data = self.mask_generator.generate(image)

        results = []
        for mask_data in masks_data:
            mask = mask_data["segmentation"]
            results.append(SegmentationResult(
                mask=mask.astype(np.uint8),
                score=mask_data["predicted_iou"],
                area_pixels=int(mask_data["area"]),
                bbox=tuple(mask_data["bbox"]),
                stability_score=mask_data.get("stability_score")
            ))

        logger.info(f"Generated {len(results)} automatic masks")
        return results

    def segment_at_center(
        self,
        image: np.ndarray,
        offset_pixels: int = 0
    ) -> List[SegmentationResult]:
        """
        Convenience method to segment the field at the center of the image.

        This is the primary method for the use case of segmenting a field
        given a single lat/lon coordinate.

        Args:
            image: RGB image as numpy array
            offset_pixels: Optional offset from center (for sampling multiple points)

        Returns:
            List of SegmentationResult objects
        """
        self.set_image(image)

        h, w = image.shape[:2]
        center_x, center_y = w // 2, h // 2

        if self.config.num_sample_points > 1:
            # Sample multiple points around center
            points = [(center_x, center_y)]

            if offset_pixels > 0:
                offsets = [
                    (offset_pixels, 0),
                    (-offset_pixels, 0),
                    (0, offset_pixels),
                    (0, -offset_pixels),
                ]
                for dx, dy in offsets[:self.config.num_sample_points - 1]:
                    points.append((center_x + dx, center_y + dy))

            return self.segment_multiple_points(points)
        else:
            return self.segment_point((center_x, center_y))


class MockSAMSegmenter(SAMSegmenter):
    """
    Mock SAM segmenter for testing without the actual model.

    Generates synthetic segmentation masks.
    """

    def load_model(self) -> None:
        """Mock load - does nothing."""
        self._model_loaded = True
        logger.info("Mock SAM model loaded")

    def set_image(self, image: np.ndarray) -> None:
        """Store image dimensions for mock segmentation."""
        self._image_shape = image.shape
        self._image = image

    def segment_point(
        self,
        point: Tuple[int, int],
        label: int = 1,
        multimask_output: bool = True
    ) -> List[SegmentationResult]:
        """Generate a mock segmentation mask."""
        h, w = self._image_shape[:2]

        # Create an elliptical mask around the point
        y, x = np.ogrid[:h, :w]
        px, py = point

        # Random ellipse parameters
        np.random.seed(px + py)
        rx = np.random.randint(50, min(150, w // 3))
        ry = np.random.randint(50, min(150, h // 3))

        mask = ((x - px) ** 2 / rx ** 2 + (y - py) ** 2 / ry ** 2) <= 1
        mask = mask.astype(np.uint8)

        y_indices, x_indices = np.where(mask)
        bbox = (
            int(x_indices.min()),
            int(y_indices.min()),
            int(x_indices.max()),
            int(y_indices.max())
        )

        result = SegmentationResult(
            mask=mask,
            score=0.95,
            area_pixels=int(mask.sum()),
            bbox=bbox
        )

        return [result]
