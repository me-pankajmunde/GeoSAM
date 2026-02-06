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

    Supports text prompting via Sam3Model (PCS) and point prompts via Sam3TrackerModel (PVS).
    """

    def __init__(self, config: SAMConfig):
        """
        Initialize the SAM segmenter.

        Args:
            config: SAMConfig instance
        """
        self.config = config
        self.device = torch.device(config.device)
        # PCS (text prompts) - Sam3Model
        self.processor = None
        self.model = None
        # PVS (point prompts) - Sam3TrackerModel
        self.tracker_processor = None
        self.tracker_model = None
        self._image: Optional[Image.Image] = None
        self._model_loaded = False
        self._tracker_loaded = False

    def load_model(self) -> None:
        """Load the SAM3 PCS model (for text prompts)."""
        if self._model_loaded:
            return

        model_id = self.config.model_checkpoint or self.config.hf_repo_id

        if self.config.hf_token:
            os.environ["HUGGINGFACE_HUB_TOKEN"] = self.config.hf_token
        logger.info(f"Loading SAM3 PCS model from {model_id}")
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
            logger.info("SAM3 PCS model loaded successfully")

        except ImportError as e:
            raise ImportError(
                "Transformers is not installed. Please install it with: "
                "pip install transformers"
            ) from e

    def load_tracker_model(self) -> None:
        """Load the SAM3 Tracker model (for point prompts)."""
        if self._tracker_loaded:
            return

        model_id = self.config.model_checkpoint or self.config.hf_repo_id

        if self.config.hf_token:
            os.environ["HUGGINGFACE_HUB_TOKEN"] = self.config.hf_token
        logger.info(f"Loading SAM3 Tracker model from {model_id}")
        logger.info(f"Using device: {self.device}")

        try:
            from transformers import Sam3TrackerProcessor, Sam3TrackerModel

            torch_dtype = torch.float16 if self.device.type == "cuda" else torch.float32

            self.tracker_model = Sam3TrackerModel.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                token=self.config.hf_token
            ).to(self.device)
            self.tracker_processor = Sam3TrackerProcessor.from_pretrained(
                model_id,
                token=self.config.hf_token
            )

            self._tracker_loaded = True
            logger.info("SAM3 Tracker model loaded successfully")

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
        text: str,
        point: Optional[Tuple[int, int]] = None
    ) -> List[SegmentationResult]:
        """Run SAM3 text-prompt segmentation using Transformers.
        
        Args:
            image: PIL Image to segment
            text: Text prompt describing what to segment
            point: Optional (x, y) pixel coordinates - used for logging/debugging
                   (SAM3 Transformers uses text prompts; point selection is done post-processing)
        """
        if self.processor is None or self.model is None:
            self.load_model()

        if point is not None:
            logger.info(f"Segmenting with text prompt '{text}' (target point: {point})")
        else:
            logger.info(f"Segmenting with text prompt '{text}'")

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

    def _segment_with_point_prompt(
        self,
        image: Image.Image,
        point: Tuple[int, int],
        label: int = 1
    ) -> List[SegmentationResult]:
        """Run SAM3 point-prompt segmentation using Sam3TrackerModel.
        
        Args:
            image: PIL Image to segment
            point: (x, y) pixel coordinates of the point prompt
            label: 1 for foreground, 0 for background
        
        Returns:
            List of SegmentationResult objects
        """
        if self.tracker_processor is None or self.tracker_model is None:
            self.load_tracker_model()

        logger.info(f"Segmenting with point prompt at ({point[0]}, {point[1]})")

        # Format: [batch, num_objects, points_per_object, coordinates]
        # Single point click: [[[[x, y]]]]
        input_points = [[[[point[0], point[1]]]]]
        input_labels = [[[label]]]

        inputs = self.tracker_processor(
            images=image,
            input_points=input_points,
            input_labels=input_labels,
            return_tensors="pt"
        ).to(self.tracker_model.device)

        with torch.no_grad():
            outputs = self.tracker_model(**inputs)

        # Post-process masks
        masks = self.tracker_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"]
        )[0]  # Get first image's masks

        # Get scores from model outputs
        scores = outputs.iou_scores.cpu() if hasattr(outputs, 'iou_scores') else None

        # Convert to results
        results: List[SegmentationResult] = []
        
        # masks shape: [num_objects, num_masks, H, W] - take best mask per object
        if masks.ndim == 4:
            # Multiple mask predictions per point, take the first (best) one
            masks = masks[:, 0, :, :]
        
        for i, mask in enumerate(masks):
            mask_np = mask.numpy().astype(np.uint8)
            y_indices, x_indices = np.where(mask_np > 0)
            if len(y_indices) == 0:
                continue

            bbox = (
                int(x_indices.min()),
                int(y_indices.min()),
                int(x_indices.max()),
                int(y_indices.max())
            )

            score = float(scores[0, i, 0]) if scores is not None else 0.9
            
            results.append(SegmentationResult(
                mask=mask_np,
                score=score,
                area_pixels=int(mask_np.sum()),
                bbox=bbox
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results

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
        offset_pixels: int = 0,
        point: Optional[Tuple[int, int]] = None
    ) -> List[SegmentationResult]:
        """
        Convenience method to segment the field at the center of the image.

        This is the primary method for the use case of segmenting a field
        given a single lat/lon coordinate.

        Args:
            image: RGB image as numpy array
            offset_pixels: Optional offset from center (for sampling multiple points)
            point: Optional (x, y) pixel coordinates. If None, uses image center.

        Returns:
            List of SegmentationResult objects
        """
        self._image = Image.fromarray(image)
        
        # Use provided point or default to image center
        if point is None:
            h, w = image.shape[:2]
            point = (w // 2 + offset_pixels, h // 2 + offset_pixels)
        
        prompt = self.config.text_prompt or "agricultural field"
        
        # Use text-based segmentation to detect individual fields
        # This works better for agricultural field detection as it identifies
        # separate field instances rather than connected vegetation
        logger.info(f"Segmenting with text prompt '{prompt}' at point {point}")
        all_results = self._segment_with_text_prompt(self._image, prompt)
        
        if not all_results:
            # Fallback to point-based segmentation if text prompt returns nothing
            logger.info(f"Text segmentation returned no results, trying point-based segmentation")
            return self._segment_with_point_prompt(self._image, point)
        
        # Filter results to find the mask containing or closest to the clicked point
        logger.info(f"Found {len(all_results)} potential fields, selecting one at point {point}")
        selected = self._select_mask_at_point(all_results, point[0], point[1])
        
        return [selected] if selected else all_results[:1]

    def _select_mask_at_point(
        self,
        results: List[SegmentationResult],
        center_x: int,
        center_y: int
    ) -> Optional[SegmentationResult]:
        """
        Select the mask that contains or is closest to the clicked point.

        Prioritizes:
        1. Masks that contain the clicked point
        2. Among containing masks, prefer smaller areas (more precise boundaries)
        3. If no mask contains the point, find the closest one by edge distance

        Args:
            results: List of segmentation results
            center_x: X coordinate of the clicked point (pixel)
            center_y: Y coordinate of the clicked point (pixel)

        Returns:
            The best matching SegmentationResult, or None if no results
        """
        if not results:
            return None

        # First, try to find masks that contain the clicked point
        containing_masks = []
        for result in results:
            if 0 <= center_y < result.mask.shape[0] and 0 <= center_x < result.mask.shape[1]:
                if result.mask[center_y, center_x] > 0:
                    containing_masks.append(result)

        if containing_masks:
            # Prefer the smallest mask that contains the point (more precise field boundary)
            # This helps when SAM detects nested or overlapping regions
            containing_masks.sort(key=lambda r: r.area_pixels)
            logger.info(
                f"Found {len(containing_masks)} mask(s) containing clicked point, "
                f"selecting smallest (area={containing_masks[0].area_pixels} pixels)"
            )
            return containing_masks[0]

        # If no mask contains the point, find the closest one by minimum edge distance
        logger.info("No mask contains clicked point, finding closest mask by edge distance")
        min_distance = float('inf')
        closest_mask = None

        for result in results:
            # Find all mask pixels and calculate minimum distance to clicked point
            y_indices, x_indices = np.where(result.mask > 0)
            if len(y_indices) == 0:
                continue

            # Calculate distances from clicked point to all mask pixels
            distances = np.sqrt((x_indices - center_x) ** 2 + (y_indices - center_y) ** 2)
            min_dist_to_mask = np.min(distances)

            if min_dist_to_mask < min_distance:
                min_distance = min_dist_to_mask
                closest_mask = result

        if closest_mask:
            logger.info(f"Selected closest mask at distance {min_distance:.1f} pixels")

        return closest_mask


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
