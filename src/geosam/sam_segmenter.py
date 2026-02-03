"""
SAM (Segment Anything Model) wrapper for agriculture field segmentation.

This module provides a Transformers-based wrapper around Facebook's SAM3 model
for segmenting agriculture fields from satellite imagery.
"""

import logging
import os
from typing import List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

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
    Transformers-based wrapper for SAM3 model for image segmentation.

    Supports text prompting via Transformers SAM3.
    """

    def __init__(self, config: SAMConfig):
        """
        Initialize the SAM segmenter.

        Args:
            config: SAMConfig instance
        """
        self.config = config
        self.device = torch.device(config.device)
        self.processor = None
        self.model = None
        self._image: Optional[Image.Image] = None
        self._model_loaded = False

    def load_model(self) -> None:
        """Load the SAM3 model."""
        if self._model_loaded:
            return

        model_id = self.config.model_checkpoint or self.config.hf_repo_id

        if self.config.hf_token:
            os.environ["HUGGINGFACE_HUB_TOKEN"] = self.config.hf_token
        logger.info(f"Loading SAM3 model from {model_id}")
        logger.info(f"Using device: {self.device}")

        try:
            from transformers import Sam3Processor, Sam3Model

            torch_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

            self.model = Sam3Model.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                token=self.config.hf_token
            ).to(self.device)
            self.processor = Sam3Processor.from_pretrained(
                model_id,
                token=self.config.hf_token
            )

            self._model_loaded = True
            logger.info("SAM3 model loaded successfully")

        except ImportError as e:
            raise ImportError(
                "Transformers is not installed. Please install it with: "
                "pip install transformers"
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
        self._image = Image.fromarray(image)

    def _masks_scores_to_results(
        self,
        masks: torch.Tensor,
        scores: torch.Tensor
    ) -> List[SegmentationResult]:
        """Convert SAM3 masks and scores to SegmentationResult list."""
        if masks is None or scores is None:
            return []

        masks_np = masks.detach().cpu().numpy()
        scores_np = scores.detach().cpu().numpy()

        if masks_np.ndim == 4:
            masks_np = masks_np[:, 0, :, :]

        results: List[SegmentationResult] = []
        for mask, score in zip(masks_np, scores_np):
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

    def _segment_with_text_prompt(
        self,
        image: Image.Image,
        text: str
    ) -> List[SegmentationResult]:
        """Run SAM3 text-prompt segmentation using Transformers."""
        if self.processor is None or self.model is None:
            self.load_model()

        inputs = self.processor(
            images=image,
            text=text.strip(),
            return_tensors="pt"
        ).to(self.device)

        for key in inputs:
            if hasattr(inputs[key], "dtype") and inputs[key].dtype == torch.float32:
                inputs[key] = inputs[key].to(self.model.dtype)

        with torch.no_grad():
            outputs = self.model(**inputs)

        results = self.processor.post_process_instance_segmentation(
            outputs,
            threshold=self.config.pred_iou_thresh,
            mask_threshold=self.config.stability_score_thresh,
            target_sizes=inputs.get("original_sizes").tolist()
        )[0]

        return self._masks_scores_to_results(results.get("masks"), results.get("scores"))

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
        raise NotImplementedError(
            "Point prompts are not supported with the Transformers SAM3 interface. "
            "Use text prompts instead (set sam.text_prompt) or enable the mock segmenter."
        )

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
        raise NotImplementedError(
            "Box prompts are not supported with the Transformers SAM3 interface. "
            "Use text prompts instead (set sam.text_prompt) or enable the mock segmenter."
        )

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
        raise NotImplementedError(
            "Point prompts are not supported with the Transformers SAM3 interface. "
            "Use text prompts instead (set sam.text_prompt) or enable the mock segmenter."
        )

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

        logger.info("Generating masks using SAM3 text prompt")

        self.set_image(image)
        prompt = self.config.text_prompt or "field"
        results = self._segment_with_text_prompt(self._image, prompt)
        logger.info(f"Generated {len(results)} masks for prompt '{prompt}'")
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
        prompt = self.config.text_prompt or "field"
        logger.info(f"Segmenting with text prompt '{prompt}'")
        return self._segment_with_text_prompt(self._image, prompt)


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

    def _reset_prompts(self) -> None:
        """Mock reset - does nothing."""
        return

    def _segment_with_text_prompt(
        self,
        image: Image.Image,
        text: str
    ) -> List[SegmentationResult]:
        """Mock text prompt segmentation (not used in tests)."""
        return []
