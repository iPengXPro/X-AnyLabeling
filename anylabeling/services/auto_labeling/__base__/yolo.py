import ast
import os
import cv2
import numpy as np
from typing import Union, Tuple, List
from argparse import Namespace

from PyQt6 import QtCore
from PyQt6.QtCore import QCoreApplication

from anylabeling.app_info import __preferred_device__
from anylabeling.views.labeling.shape import Shape
from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.utils.opencv import qt_img_to_rgb_cv_img
from ..model import Model
from ..engines import OnnxBaseModel
from ..types import AutoLabelingResult
from ..trackers import BOTSORT, BYTETracker, TRACKTRACK
from ..utils import (
    letterbox,
    scale_boxes,
    scale_coords,
    point_in_bbox,
    masks2segments,
    xyxy2xywh,
    xywhr2xyxyxyxy,
    non_max_suppression_v5,
    non_max_suppression_v8,
    non_max_suppression_end2end,
    calculate_rotation_theta,
    resolve_end2end,
)
from ..utils.sahi.slicing import get_slice_bboxes


class YOLO(Model):
    class Meta:
        required_config_names = [
            "type",
            "name",
            "display_name",
            "model_path",
        ]
        widgets = [
            "button_run",
            "input_conf",
            "edit_conf",
            "input_iou",
            "edit_iou",
            "toggle_preserve_existing_annotations",
            "button_classes_filter",
            "button_reset_tracker",
        ]
        output_modes = {
            "point": QCoreApplication.translate("Model", "Point"),
            "polygon": QCoreApplication.translate("Model", "Polygon"),
            "rectangle": QCoreApplication.translate("Model", "Rectangle"),
        }
        default_output_mode = "rectangle"

    def __init__(self, model_config, on_message) -> None:
        # Run the parent class's init method
        super().__init__(model_config, on_message)

        model_abs_path = self.get_model_abs_path(self.config, "model_path")
        if not model_abs_path or not os.path.isfile(model_abs_path):
            raise FileNotFoundError(
                QCoreApplication.translate(
                    "Model",
                    f"Could not download or initialize {self.config['type']} model.",
                )
            )

        self.engine = self.config.get("engine", "ort")
        if self.engine.lower() == "dnn":
            from ..engines import DnnBaseModel

            self.net = DnnBaseModel(model_abs_path, __preferred_device__)
            self.input_width = self.config.get("input_width", 640)
            self.input_height = self.config.get("input_height", 640)
        elif self.engine.lower() == "trt":
            from ..engines import TrtBaseModel

            self.net = TrtBaseModel(model_abs_path, __preferred_device__)
            (
                _,
                _,
                self.input_height,
                self.input_width,
            ) = self.net.get_input_shape()
            if not isinstance(self.input_width, int):
                self.input_width = self.config.get("input_width", -1)
            if not isinstance(self.input_height, int):
                self.input_height = self.config.get("input_height", -1)
        else:
            self.net = OnnxBaseModel(model_abs_path, __preferred_device__)
            (
                _,
                _,
                self.input_height,
                self.input_width,
            ) = self.net.get_input_shape()
            if not isinstance(self.input_width, int):
                self.input_width = self.config.get("input_width", -1)
            if not isinstance(self.input_height, int):
                self.input_height = self.config.get("input_height", -1)

        self.replace = True
        self.model_type = self.config["type"]
        self.end2end = (
            resolve_end2end(self.net, self.config.get("end2end"))
            if self.model_type.startswith("yolo26")
            or self.model_type == "yolov10"
            else False
        )
        self.classes = self.config.get("classes", [])
        self.stride = self.config.get("stride", 32)
        self.anchors = self.config.get("anchors", None)
        self.agnostic = self.config.get("agnostic", True)
        self.show_boxes = self.config.get("show_boxes", False)
        self.epsilon_factor = self.config.get("epsilon_factor", 0.005)
        self.iou_thres = self.config.get("iou_threshold", 0.45)
        self.conf_thres = self.config.get("conf_threshold", 0.25)
        self.max_det = self.config.get("max_det", 300)
        self.filter_classes = self.config.get("filter_classes", None)
        self.nc = len(self.classes)
        self.input_shape = (self.input_height, self.input_width)
        if self.anchors:
            self.nl = len(self.anchors)
            self.na = len(self.anchors[0]) // 2
            self.grid = [np.zeros(1)] * self.nl
            self.stride = (
                np.array([self.stride // 4, self.stride // 2, self.stride])
                if not isinstance(self.stride, list)
                else np.array(self.stride)
            )
            self.anchor_grid = np.asarray(
                self.anchors, dtype=np.float32
            ).reshape(self.nl, -1, 2)
        if self.filter_classes:
            self.filter_classes = [
                i
                for i, item in enumerate(self.classes)
                if item in self.filter_classes
            ]

        """Tracker"""
        tracker = self.config.get("tracker", {})
        if tracker:
            tracker_args = Namespace(**tracker)
            if tracker_args.tracker_type == "bytetrack":
                self.tracker = BYTETracker(tracker_args, frame_rate=30)
            elif tracker_args.tracker_type == "botsort":
                self.tracker = BOTSORT(tracker_args, frame_rate=30)
            elif tracker_args.tracker_type == "tracktrack":
                self.tracker = TRACKTRACK(tracker_args, frame_rate=30)
            else:
                self.tracker = None
                logger.error(
                    "Only 'bytetrack', 'botsort' and 'tracktrack' are "
                    "supported for now, "
                    f"but got '{tracker_args.tracker_type}'!"
                )
        else:
            self.tracker = None

        if self.model_type in [
            "yolov5",
            "yolov6",
            "yolov7",
            "yolov8",
            "yolov9",
            "yolov10",
            "doclayout_yolo",
            "yolo11",
            "yolo12",
            "yolo26",
            "gold_yolo",
            "yolow",
            "yolow_ram",
            "yolov5_det_track",
            "yolov8_det_track",
            "yolo11_det_track",
            "yolo26_det_track",
            "u_rtdetr",
        ]:
            self.task = "det"
        elif self.model_type in [
            "yolov5_seg",
            "yolov8_seg",
            "yolov8_seg_track",
            "yolo11_seg",
            "yolo11_seg_track",
            "yolo26_seg",
            "yolo26_seg_track",
        ]:
            self.task = "seg"
        elif self.model_type in [
            "yolov8_obb",
            "yolov8_obb_track",
            "yolo11_obb",
            "yolo11_obb_track",
            "yolo26_obb",
            "yolo26_obb_track",
        ]:
            self.task = "obb"
        elif self.model_type in [
            "yolov6_face",
            "yolov8_pose",
            "yolov8_pose_track",
            "yolo11_pose",
            "yolo11_pose_track",
            "yolo26_pose",
            "yolo26_pose_track",
        ]:
            self.task = "pose"
            self.keypoint_name = {}
            self.show_boxes = True
            self.has_visible = self.config.get("has_visible", True)
            self.kpt_thres = self.config.get("kpt_threshold", 0.1)
            self.classes = self.config.get("classes", {})
            for class_name, keypoints in self.classes.items():
                self.keypoint_name[class_name] = keypoints
            self.classes = list(self.classes.keys())
            kpt_shape_str = self.net.get_metadata_info("kpt_shape")
            if kpt_shape_str is not None:
                try:
                    kpt_shape = ast.literal_eval(kpt_shape_str)
                except (SyntaxError, ValueError, TypeError) as e:
                    raise ValueError(
                        f"Invalid 'kpt_shape' metadata in model "
                        f"'{model_abs_path}': {kpt_shape_str!r}"
                    ) from e
                if (
                    not isinstance(kpt_shape, (list, tuple))
                    or len(kpt_shape) != 2
                    or any(
                        type(value) is not int or value <= 0
                        for value in kpt_shape
                    )
                    or kpt_shape[1] not in (2, 3)
                ):
                    raise ValueError(
                        f"Invalid 'kpt_shape' metadata in model "
                        f"'{model_abs_path}': {kpt_shape_str!r}"
                    )
                self.kpt_shape = kpt_shape
            else:
                self.kpt_shape = None
            if self.kpt_shape is None:
                max_kpts = max(
                    len(num_kpts) for num_kpts in self.keypoint_name.values()
                )
                visible_flag = 3 if self.has_visible else 2
                self.kpt_shape = [max_kpts, visible_flag]

        if isinstance(self.classes, dict):
            self.classes = list(self.classes.values())

        # Sliding window inference parameters
        self.sliding_window_enabled = False
        self.sliding_window_size = 640
        self.sliding_window_overlap = 0.25

    def set_auto_labeling_conf(self, value):
        """set auto labeling confidence threshold"""
        if value > 0:
            self.conf_thres = value

    def set_auto_labeling_iou(self, value):
        """set auto labeling iou threshold"""
        if value > 0:
            self.iou_thres = value

    def set_auto_labeling_preserve_existing_annotations_state(self, state):
        """Toggle the preservation of existing annotations based on the checkbox state."""
        self.replace = not state

    def set_auto_labeling_reset_tracker(self):
        """Resets the tracker to its initial state, clearing all tracked objects and internal states."""
        if self.tracker is not None:
            self.tracker.reset()

    def set_sliding_window_mode(self, enabled: bool):
        """Enable or disable sliding window inference mode"""
        self.sliding_window_enabled = enabled

    def set_sliding_window_size(self, size: int):
        """Set the size of each sliding window tile"""
        self.sliding_window_size = max(128, min(2048, size))

    def set_sliding_window_overlap(self, overlap: float):
        """Set the overlap ratio between adjacent tiles"""
        self.sliding_window_overlap = max(0.0, min(0.9, overlap))

    def set_auto_labeling_filter_classes(self, class_names: List[str]) -> None:
        """
        Updates the active class filter from a list of class names.

        Args:
            class_names (List[str]): Selected class names. An empty list
                or a selection of all classes disables the filter (None).
        """
        if not class_names or len(class_names) == len(self.classes):
            self.filter_classes = None
        else:
            self.filter_classes = [
                i for i, c in enumerate(self.classes) if c in class_names
            ]

    def inference(self, blob):
        if self.engine == "dnn" and self.task in ["det", "seg", "track"]:
            outputs = self.net.get_dnn_inference(blob=blob, extract=False)
            if self.task == "det" and not isinstance(outputs, (tuple, list)):
                outputs = [outputs]
        else:
            outputs = self.net.get_ort_inference(blob=blob, extract=False)
        return outputs

    def preprocess(self, image, upsample_mode="letterbox"):
        self.img_height, self.img_width = image.shape[:2]
        # Upsample
        if upsample_mode == "resize":
            input_img = cv2.resize(
                image, (self.input_width, self.input_height)
            )
        elif upsample_mode == "letterbox":
            input_img = letterbox(image, self.input_shape)[0]
        elif upsample_mode == "centercrop":
            m = min(self.img_height, self.img_width)
            top = (self.img_height - m) // 2
            left = (self.img_width - m) // 2
            cropped_img = image[top : top + m, left : left + m]
            input_img = cv2.resize(
                cropped_img, (self.input_width, self.input_height)
            )
        elif upsample_mode == "scaleresize":
            ratio_width = self.input_shape[1] / self.img_width
            ratio_height = self.input_shape[0] / self.img_height
            input_img = cv2.resize(
                image,
                (0, 0),
                fx=ratio_width,
                fy=ratio_height,
                interpolation=cv2.INTER_LINEAR,
            )
        # Transpose
        input_img = input_img.transpose(2, 0, 1)
        # Expand
        input_img = input_img[np.newaxis, :, :, :].astype(np.float32)
        # Contiguous
        input_img = np.ascontiguousarray(input_img)
        # Norm
        blob = input_img / 255.0
        return blob

    def postprocess(self, preds):
        if self.model_type in [
            "yolov5",
            "yolov5_resnet",
            "yolov5_ram",
            "yolov5_sam",
            "yolov5_seg",
            "yolov5_det_track",
            "yolov6",
            "yolov7",
            "gold_yolo",
        ]:
            # Only support YOLOv5 version 5.0 and earlier versions
            if self.model_type == "yolov5" and self.anchors:
                preds = self.scale_grid(preds)
            p = non_max_suppression_v5(
                preds[0],
                task=self.task,
                conf_thres=self.conf_thres,
                iou_thres=self.iou_thres,
                classes=self.filter_classes,
                agnostic=self.agnostic,
                multi_label=False,
                max_det=self.max_det,
                nc=self.nc,
            )
        elif self.model_type in [
            "yolov8",
            "yolov8_seg",
            "yolov8_obb",
            "yolo11_obb",
            "yolov9",
            "yolow",
            "yolov8_pose",
            "yolov8_sam2",
            "yolow_ram",
            "yolov8_det_track",
            "yolov8_seg_track",
            "yolov8_obb_track",
            "yolov8_pose_track",
            "yolo11",
            "yolo11_seg",
            "yolo11_pose",
            "yolo11_det_track",
            "yolo11_seg_track",
            "yolo11_obb_track",
            "yolo11_pose_track",
            "yolo12",
        ] or (
            (
                self.model_type.startswith("yolo26")
                or self.model_type == "yolov10"
            )
            and not self.end2end
        ):
            p = non_max_suppression_v8(
                preds[0],
                task=self.task,
                conf_thres=self.conf_thres,
                iou_thres=self.iou_thres,
                classes=self.filter_classes,
                agnostic=self.agnostic,
                multi_label=False,
                max_det=self.max_det,
                nc=self.nc,
            )
        elif self.model_type in ["yolov10", "doclayout_yolo"]:
            p = self.postprocess_v10(
                preds[0][0],
                conf_thres=self.conf_thres,
                classes=self.filter_classes,
            )
        elif self.model_type in [
            "yolo26",
            "yolo26_obb",
            "yolo26_seg",
            "yolo26_pose",
            "yolo26_det_track",
            "yolo26_obb_track",
            "yolo26_seg_track",
            "yolo26_pose_track",
        ]:
            # End-to-end models: determine nm for seg task, nkpt/ndim for pose task
            nm = 0
            nkpt = 0
            ndim = 3
            if self.task == "seg":
                proto = preds[1][0] if len(preds[1].shape) == 4 else preds[1]
                nm = proto.shape[0]
                self.mask_height, self.mask_width = proto.shape[1:]
            elif self.task == "pose":
                nkpt = self.kpt_shape[0]
                ndim = self.kpt_shape[1]
            p = non_max_suppression_end2end(
                preds[0],
                task=self.task,
                conf_thres=self.conf_thres,
                classes=self.filter_classes,
                max_det=self.max_det,
                nm=nm,
                nkpt=nkpt,
                ndim=ndim,
            )
        elif self.model_type == "u_rtdetr":
            return self.postprocess_rtdetr(preds)
        masks, keypoints = None, None
        img_shape = (self.img_height, self.img_width)
        is_end2end = self.model_type.startswith("yolo26") and self.end2end
        if self.task == "seg" and not is_end2end:
            proto = preds[1][-1] if len(preds[1]) == 3 else preds[1]
            self.mask_height, self.mask_width = proto.shape[2:]
        for i, pred in enumerate(p):
            if self.task == "seg":
                if np.size(pred) == 0:
                    continue
                if is_end2end:
                    # End-to-end seg: pred format is [x1,y1,x2,y2,score,class,mask_coeffs...]
                    proto = (
                        preds[1][0] if len(preds[1].shape) == 4 else preds[1]
                    )
                    masks = self.process_mask(
                        proto,
                        pred[:, 6:],
                        pred[:, :4],
                        self.input_shape,
                        upsample=True,
                    )
                    pred[:, :4] = scale_boxes(
                        self.input_shape, pred[:, :4], img_shape
                    )
                else:
                    masks = self.process_mask(
                        proto[i],
                        pred[:, 6:],
                        pred[:, :4],
                        self.input_shape,
                        upsample=True,
                    )  # HWC
            elif self.task == "obb":
                pred[:, :4] = scale_boxes(
                    self.input_shape, pred[:, :4], img_shape, xywh=True
                )
            else:
                pred[:, :4] = scale_boxes(
                    self.input_shape, pred[:, :4], img_shape
                )

        if self.task == "obb":
            if is_end2end:
                # End-to-end obb: pred format is [x,y,w,h,score,class,angle]
                # Reformat to [x,y,w,h,angle,score,class]
                pred = np.concatenate(
                    [pred[:, :4], pred[:, 6:7], pred[:, 4:6]], axis=-1
                )
            else:
                pred = np.concatenate(
                    [pred[:, :4], pred[:, -1:], pred[:, 4:6]], axis=-1
                )
            bbox = pred[:, :5]
            conf = pred[:, -2]
            clas = pred[:, -1]

            # Apply additional NMS for end-to-end OBB models
            if is_end2end and len(bbox) > 0:
                keep = self._apply_nms_numpy(bbox, conf, clas, is_obb=True)
                bbox, conf, clas = bbox[keep], conf[keep], clas[keep]
        elif self.task == "pose":
            pred_kpts = pred[:, 6:]
            if pred.shape[0] != 0:
                pred_kpts = pred_kpts.reshape(
                    pred_kpts.shape[0], *self.kpt_shape
                )
            bbox = pred[:, :4]
            conf = pred[:, 4]
            clas = pred[:, 5]
            keypoints = scale_coords(
                self.input_shape, pred_kpts, self.image_shape
            )

            # Apply additional NMS for end-to-end pose models
            if is_end2end and len(bbox) > 0:
                keep = self._apply_nms_numpy(bbox, conf, clas)
                bbox, conf, clas = bbox[keep], conf[keep], clas[keep]
                keypoints = keypoints[keep]
        else:
            bbox = pred[:, :4]
            conf = pred[:, 4]
            clas = pred[:, 5]

            # Apply additional NMS for end-to-end det/seg models
            if is_end2end and len(bbox) > 0:
                keep = self._apply_nms_numpy(bbox, conf, clas)
                bbox, conf, clas = bbox[keep], conf[keep], clas[keep]
                if masks is not None:
                    masks = masks[keep]
        return (bbox, clas, conf, masks, keypoints)

    def predict_shapes_sliding_window(self, image):
        """
        Perform sliding window inference on a large image.
        Only supports det and obb tasks.

        Args:
            image: Input image (numpy array, BGR format)

        Returns:
            List of Shape objects with merged predictions
        """
        image_height, image_width = image.shape[:2]

        # Get slice bounding boxes
        slice_bboxes = get_slice_bboxes(
            image_height=image_height,
            image_width=image_width,
            slice_height=self.sliding_window_size,
            slice_width=self.sliding_window_size,
            auto_slice_resolution=False,
            overlap_height_ratio=self.sliding_window_overlap,
            overlap_width_ratio=self.sliding_window_overlap,
        )

        # Collect all predictions from all slices
        all_object_predictions = []
        all_obb_shapes = []

        for slice_bbox in slice_bboxes:
            x_min, y_min, x_max, y_max = slice_bbox

            # Extract tile from image
            tile = image[y_min:y_max, x_min:x_max]

            # Run inference on tile
            self.image_shape = tile.shape
            tile_height, tile_width = tile.shape[:2]
            if self.model_type == "u_rtdetr":
                blob = self.preprocess_rtdetr(tile)
            else:
                blob = self.preprocess(tile, upsample_mode="letterbox")
            outputs = self.inference(blob)

            # Debug: log model output shapes for first tile
            if slice_bbox == slice_bboxes[0]:
                output_shapes = [
                    f"output[{j}]={o.shape}" for j, o in enumerate(outputs)
                ]
                logger.info(
                    f"Sliding window model outputs: {', '.join(output_shapes)}"
                )

            boxes, class_ids, scores, masks, keypoints = self.postprocess(outputs)

            if len(boxes) == 0:
                continue

            # Debug: log detection info for first tile
            if slice_bbox == slice_bboxes[0] and len(boxes) > 0:
                logger.info(
                    f"Sliding window tile [{x_min},{y_min}]-[{x_max},{y_max}], "
                    f"tile_shape=({tile_height},{tile_width}), "
                    f"num_detections={len(boxes)}, "
                    f"boxes_shape={boxes.shape}, "
                    f"class_ids_shape={class_ids.shape}, "
                    f"first_box={boxes[0][:4]}, "
                    f"first_class_id={class_ids[0]}, "
                    f"first_score={scores[0]}"
                )

            # Process detections
            for i in range(len(boxes)):
                box = boxes[i]
                # Handle both 1D and 2D arrays for class_id and score
                class_id = class_ids[i]
                if hasattr(class_id, '__len__'):
                    class_id = class_id[0]
                class_id = int(class_id)

                score = scores[i]
                if hasattr(score, '__len__'):
                    score = score[0]
                score = float(score)

                # Skip if class_id is out of range
                if class_id < 0 or class_id >= len(self.classes):
                    logger.warning(
                        f"Skipping detection with invalid class_id: {class_id}, "
                        f"classes length: {len(self.classes)}. "
                        f"Please check if the model classes match your config file."
                    )
                    continue

                if self.task == "det":
                    # Shift HBB coordinates to original image
                    x1 = float(box[0]) + x_min
                    y1 = float(box[1]) + y_min
                    x2 = float(box[2]) + x_min
                    y2 = float(box[3]) + y_min

                    all_object_predictions.append({
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "score": score,
                        "class_id": class_id,
                        "label": str(self.classes[class_id]),
                    })

                elif self.task == "obb":
                    # Shift OBB center coordinates
                    cx = float(box[0]) + x_min
                    cy = float(box[1]) + y_min
                    w = float(box[2])
                    h = float(box[3])
                    angle = float(box[4])

                    # Store shifted OBB for later processing
                    all_obb_shapes.append({
                        "box": np.array([cx, cy, w, h, angle]),
                        "class_id": class_id,
                        "score": score,
                    })

        # Merge predictions
        shapes = []

        if self.task == "det" and all_object_predictions:
            # Use simple NMS to merge overlapping HBB predictions
            merged_predictions = self._merge_hbb_predictions(all_object_predictions)

            # Convert back to Shape objects
            for pred in merged_predictions:
                shape = Shape(flags={})
                shape.add_point(QtCore.QPointF(pred["x1"], pred["y1"]))
                shape.add_point(QtCore.QPointF(pred["x2"], pred["y1"]))
                shape.add_point(QtCore.QPointF(pred["x2"], pred["y2"]))
                shape.add_point(QtCore.QPointF(pred["x1"], pred["y2"]))
                shape.shape_type = "rectangle"
                shape.closed = True
                shape.label = pred["label"]
                shape.score = pred["score"]
                shape.selected = False
                shapes.append(shape)

        elif self.task == "obb" and all_obb_shapes:
            # Simple NMS for OBB based on center distance and size
            merged_obb = self._merge_obb_predictions(all_obb_shapes)
            for obb_data in merged_obb:
                shape = self.create_obb_shape(
                    obb_data["box"],
                    obb_data["score"],
                    obb_data["class_id"],
                    track_id=[],
                )
                shapes.append(shape)

        # Log summary
        logger.info(
            f"Sliding window inference complete: "
            f"{len(slice_bboxes)} tiles processed, "
            f"{len(all_object_predictions) + len(all_obb_shapes)} raw detections, "
            f"{len(shapes)} final shapes after NMS"
        )

        return shapes

    def _merge_hbb_predictions(self, predictions):
        """
        Merge overlapping HBB predictions using NMS.

        Args:
            predictions: List of dicts with keys "x1", "y1", "x2", "y2",
                        "score", "class_id", "label"

        Returns:
            List of merged predictions
        """
        if not predictions:
            return []

        # Sort by score descending
        sorted_preds = sorted(
            predictions, key=lambda x: x["score"], reverse=True
        )

        keep = []
        while sorted_preds:
            best = sorted_preds.pop(0)
            keep.append(best)

            # Filter remaining predictions that overlap too much with best
            remaining = []
            for pred in sorted_preds:
                iou = self._calculate_iou(best, pred)
                # Keep if different class or IoU below threshold
                if pred["class_id"] != best["class_id"] or iou < self.iou_thres:
                    remaining.append(pred)
            sorted_preds = remaining

        return keep

    def _calculate_iou(self, box1, box2):
        """Calculate IoU between two boxes."""
        # Calculate intersection
        x1 = max(box1["x1"], box2["x1"])
        y1 = max(box1["y1"], box2["y1"])
        x2 = min(box1["x2"], box2["x2"])
        y2 = min(box1["y2"], box2["y2"])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)

        # Calculate union
        area1 = (box1["x2"] - box1["x1"]) * (box1["y2"] - box1["y1"])
        area2 = (box2["x2"] - box2["x1"]) * (box2["y2"] - box2["y1"])
        union = area1 + area2 - intersection

        if union <= 0:
            return 0.0

        return intersection / union

    def _apply_nms_numpy(self, boxes, scores, classes, iou_threshold=None, is_obb=False):
        """
        Apply NMS to numpy arrays of detections.

        Args:
            boxes: numpy array of shape (n, 4) with [x1, y1, x2, y2] for HBB
                   or (n, 5) with [cx, cy, w, h, angle] for OBB
            scores: numpy array of shape (n,) or (n, 1) with confidence scores
            classes: numpy array of shape (n,) or (n, 1) with class ids
            iou_threshold: IoU threshold for NMS, defaults to self.iou_thres
            is_obb: whether boxes are in OBB format

        Returns:
            numpy array of indices to keep
        """
        if len(boxes) == 0:
            return np.array([], dtype=np.int64)

        if iou_threshold is None:
            iou_threshold = self.iou_thres

        # Flatten scores and classes if needed
        scores_flat = scores.flatten() if len(scores.shape) > 1 else scores
        classes_flat = classes.flatten() if len(classes.shape) > 1 else classes

        # Convert OBB to HBB for IoU calculation
        if is_obb:
            # boxes format: [cx, cy, w, h, angle]
            # Convert to [x1, y1, x2, y2] (axis-aligned bounding box)
            cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
            boxes_for_iou = np.stack([
                cx - w / 2, cy - h / 2,
                cx + w / 2, cy + h / 2
            ], axis=1)
        else:
            boxes_for_iou = boxes

        # Sort by score descending
        indices = np.argsort(scores_flat)[::-1]

        keep = []
        while len(indices) > 0:
            # Keep the highest scoring detection
            i = indices[0]
            keep.append(i)

            if len(indices) == 1:
                break

            # Calculate IoU with remaining boxes
            remaining_indices = indices[1:]
            ious = self._compute_iou_batch(boxes_for_iou[i], boxes_for_iou[remaining_indices])

            # Keep boxes with IoU below threshold OR different class
            mask = (ious < iou_threshold) | (
                classes_flat[remaining_indices] != classes_flat[i]
            )
            indices = remaining_indices[mask]

        return np.array(keep, dtype=np.int64)

    def _compute_iou_batch(self, box, boxes):
        """
        Compute IoU between one box and multiple boxes.

        Args:
            box: numpy array of shape (4,) with [x1, y1, x2, y2]
            boxes: numpy array of shape (n, 4) with [x1, y1, x2, y2]

        Returns:
            numpy array of shape (n,) with IoU values
        """
        # Calculate intersection
        x1 = np.maximum(box[0], boxes[:, 0])
        y1 = np.maximum(box[1], boxes[:, 1])
        x2 = np.minimum(box[2], boxes[:, 2])
        y2 = np.minimum(box[3], boxes[:, 3])

        intersection = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)

        # Calculate areas
        box_area = (box[2] - box[0]) * (box[3] - box[1])
        boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

        # Calculate union
        union = box_area + boxes_area - intersection

        # Avoid division by zero
        iou = np.where(union > 0, intersection / union, 0)
        return iou

    def _merge_obb_predictions(self, obb_predictions):
        """
        Merge overlapping OBB predictions using simple NMS based on center distance.

        Args:
            obb_predictions: List of dicts with keys "box", "class_id", "score"

        Returns:
            List of merged OBB predictions
        """
        if not obb_predictions:
            return []

        # Sort by score descending
        sorted_preds = sorted(
            obb_predictions, key=lambda x: x["score"], reverse=True
        )

        keep = []
        while sorted_preds:
            best = sorted_preds.pop(0)
            keep.append(best)

            # Filter remaining predictions that overlap too much with best
            remaining = []
            for pred in sorted_preds:
                if not self._obb_overlaps(best, pred):
                    remaining.append(pred)
            sorted_preds = remaining

        return keep

    def _obb_overlaps(self, pred1, pred2, threshold=0.5):
        """
        Check if two OBB predictions overlap significantly.
        Uses center distance relative to average size as approximation.

        Args:
            pred1: First OBB prediction dict
            pred2: Second OBB prediction dict
            threshold: Overlap threshold (default 0.5)

        Returns:
            True if predictions overlap significantly
        """
        # Get centers and sizes
        cx1, cy1, w1, h1, _ = pred1["box"]
        cx2, cy2, w2, h2, _ = pred2["box"]

        # Center distance threshold proportional to box sizes
        avg_size = np.sqrt(w1 * h1) + np.sqrt(w2 * h2)
        distance = np.hypot(cx1 - cx2, cy1 - cy2)

        return distance < threshold * avg_size

    def predict_shapes(self, image, image_path=None):
        """
        Predict shapes from image
        """

        if image is None:
            return []

        try:
            image = qt_img_to_rgb_cv_img(image, image_path)
        except Exception as e:  # noqa
            logger.warning("Could not inference model")
            logger.warning(e)
            return []

        # Dispatch to sliding window if enabled
        if self.sliding_window_enabled and self.task in ["det", "obb"]:
            shapes = self.predict_shapes_sliding_window(image)
            return AutoLabelingResult(shapes, replace=self.replace)

        self.image_shape = image.shape
        if self.model_type == "u_rtdetr":
            blob = self.preprocess_rtdetr(image)
        else:
            blob = self.preprocess(image, upsample_mode="letterbox")
        outputs = self.inference(blob)
        boxes, class_ids, scores, masks, keypoints = self.postprocess(outputs)

        points = [[] for _ in range(len(boxes))]
        if self.task == "seg" and masks is not None:
            points = [
                scale_coords(self.input_shape, x, image.shape, normalize=False)
                for x in masks2segments(masks, self.epsilon_factor)
            ]
        track_ids = [[] for _ in range(len(boxes))]
        if self.tracker is not None and (len(boxes) > 0):
            if self.task == "obb":
                tracks = self.tracker.update(
                    scores.flatten(), boxes, class_ids.flatten(), image
                )
            else:
                tracks = self.tracker.update(
                    scores.flatten(),
                    xyxy2xywh(boxes),
                    class_ids.flatten(),
                    image,
                )
            if len(tracks) > 0:
                boxes = tracks[:, :5] if self.task == "obb" else tracks[:, :4]
                track_ids = (
                    tracks[:, 5] if self.task == "obb" else tracks[:, 4]
                )
                scores = tracks[:, 6] if self.task == "obb" else tracks[:, 5]
                class_ids = (
                    tracks[:, 7] if self.task == "obb" else tracks[:, 6]
                )
        if keypoints is None:
            keypoints = [[] for _ in range(len(boxes))]

        shapes = []
        for i, (box, class_id, score, point, keypoint, track_id) in enumerate(
            zip(boxes, class_ids, scores, points, keypoints, track_ids)
        ):
            if self.task == "det" or self.show_boxes:
                shape = self.create_rectangle_shape(
                    box, score, i, class_id, track_id
                )
                shapes.append(shape)
            if self.task == "seg":
                if len(point) < 3:
                    continue
                shape = self.create_polygon_shape(
                    point, score, class_id, track_id
                )
                shapes.append(shape)
            if self.task == "pose":
                label = str(self.classes[int(class_id)])
                keypoint_name = self.keypoint_name[label]
                for j, kpt in enumerate(keypoint):
                    if len(kpt) == 2:
                        x, y, s = *kpt, 1.0
                    else:
                        x, y, s = kpt
                    inside_flag = point_in_bbox((x, y), box)
                    if (
                        (x == 0 and y == 0)
                        or not inside_flag
                        or s < self.kpt_thres
                    ):
                        continue
                    shape = self.create_keypoint_shape(
                        (x, y), keypoint_name, s, j, i, track_id
                    )
                    shapes.append(shape)
            if self.task == "obb":
                shape = self.create_obb_shape(box, score, class_id, track_id)
                shapes.append(shape)
        result = AutoLabelingResult(shapes, replace=self.replace)

        return result

    def create_rectangle_shape(
        self,
        box: np.ndarray,
        score: Union[float, str],
        pose_id: Union[int, str],
        class_id: Union[int, str],
        track_id: Union[int, str],
    ) -> Shape:
        """
        Create a rectangle shape from a bounding box.

        Args:
            box (np.ndarray): A numpy array of shape (4,) representing the bounding box.
                The format of the bounding box is [x1, y1, x2, y2].
            score (Union[float, str]): The confidence score of the bounding box.
            pose_id (Union[int, str]): The pose ID of the bounding box.
            class_id (Union[int, str]): The class ID of the bounding box.
            track_id (Union[int, str]): The track ID of the bounding box.

        Returns:
            (Shape): A Shape object representing the rectangle.
        """
        x1, y1, x2, y2 = box.astype(float)
        shape = Shape(flags={})
        shape.add_point(QtCore.QPointF(x1, y1))
        shape.add_point(QtCore.QPointF(x2, y1))
        shape.add_point(QtCore.QPointF(x2, y2))
        shape.add_point(QtCore.QPointF(x1, y2))
        shape.shape_type = "rectangle"
        shape.closed = True
        shape.label = str(self.classes[int(class_id)])
        shape.score = float(score)
        shape.selected = False
        if self.task == "pose":
            shape.group_id = int(pose_id)
        if self.tracker and track_id:
            shape.group_id = int(track_id)
        return shape

    def create_polygon_shape(
        self,
        point: np.ndarray,
        score: Union[float, str],
        class_id: Union[int, str],
        track_id: Union[int, str],
    ) -> Shape:
        """
        Create a polygon shape from a list of points.

        Args:
            point (np.ndarray): A numpy array of shape (n, 2) representing the points of the polygon.
            score (Union[float, str]): The confidence score of the polygon.
            class_id (Union[int, str]): The class ID of the polygon.
            track_id (Union[int, str]): The track ID of the polygon.

        Returns:
            shape (Shape): A Shape object representing the polygon.
        """
        shape = Shape(flags={})
        for p in point:
            shape.add_point(QtCore.QPointF(int(p[0]), int(p[1])))
        shape.shape_type = "polygon"
        shape.closed = True
        shape.label = str(self.classes[int(class_id)])
        shape.score = float(score)
        shape.selected = False
        if self.tracker and track_id:
            shape.group_id = int(track_id)
        return shape

    def create_keypoint_shape(
        self,
        keypoint: Tuple[Union[int, float], Union[int, float]],
        keypoint_name: List[str],
        score: Union[float, str],
        pose_id: Union[int, str],
        class_id: Union[int, str],
        track_id: Union[int, str],
    ) -> Shape:
        """
        Create a keypoint shape from a keypoint.

        Args:
            keypoint (Tuple[Union[int, float], Union[int, float]]):
                A tuple of two integers or floats representing the keypoint.
            keypoint_name (List[str]): A list of strings representing the keypoint name.
            score (Union[float, str]): The confidence score of the keypoint.
            pose_id (Union[int, str]): The pose ID of the keypoint.
            class_id (Union[int, str]): The class ID of the keypoint.
            track_id (Union[int, str]): The track ID of the keypoint.

        Returns:
            (Shape): A Shape object representing the keypoint.
        """
        x, y = keypoint
        shape = Shape(flags={})
        shape.add_point(QtCore.QPointF(int(x), int(y)))
        shape.shape_type = "point"
        shape.difficult = False
        if self.tracker and track_id:
            shape.group_id = int(track_id)
        else:
            shape.group_id = int(class_id)
        shape.closed = True
        shape.label = keypoint_name[int(pose_id)]
        shape.score = float(score)
        shape.selected = False
        return shape

    def create_obb_shape(
        self,
        box: np.ndarray,
        score: Union[float, str],
        class_id: Union[int, str],
        track_id: Union[int, str],
    ) -> Shape:
        """
        Create an oriented bounding box shape from a bounding box.

        Args:
            box (np.ndarray): A numpy array of shape (5,) representing the bounding box.
                The format of the bounding box is [x1, y1, x2, y2, theta].
            score (Union[float, str]): The confidence score of the bounding box.
            class_id (Union[int, str]): The class ID of the bounding box.
            track_id (Union[int, str]): The track ID of the bounding box.

        Returns:
            (Shape): A Shape object representing the oriented bounding box.
        """
        poly = xywhr2xyxyxyxy(box)
        x0, y0 = poly[0]
        x1, y1 = poly[1]
        x2, y2 = poly[2]
        x3, y3 = poly[3]
        direction = calculate_rotation_theta(poly)
        shape = Shape(flags={})
        shape.add_point(QtCore.QPointF(x0, y0))
        shape.add_point(QtCore.QPointF(x1, y1))
        shape.add_point(QtCore.QPointF(x2, y2))
        shape.add_point(QtCore.QPointF(x3, y3))
        shape.shape_type = "rotation"
        shape.closed = True
        shape.direction = direction
        shape.label = str(self.classes[int(class_id)])
        shape.score = float(score)
        shape.selected = False
        if self.tracker and track_id:
            shape.group_id = int(track_id)
        return shape

    @staticmethod
    def make_grid(nx=20, ny=20):
        """
        Create a grid of points.

        Args:
            nx (int): The number of points in the x-direction.
            ny (int): The number of points in the y-direction.

        Returns:
            (np.ndarray): A numpy array of shape (nx * ny, 2) representing the grid of points.
        """
        xv, yv = np.meshgrid(np.arange(ny), np.arange(nx))
        return np.stack((xv, yv), 2).reshape((-1, 2)).astype(np.float32)

    def scale_grid(self, outs):
        """Scale the grid of points."""
        outs = outs[0]
        row_ind = 0
        for i in range(self.nl):
            h = int(self.input_shape[0] / self.stride[i])
            w = int(self.input_shape[1] / self.stride[i])
            length = int(self.na * h * w)
            if self.grid[i].shape[2:4] != (h, w):
                self.grid[i] = self.make_grid(w, h)
            outs[row_ind : row_ind + length, 0:2] = (
                outs[row_ind : row_ind + length, 0:2] * 2.0
                - 0.5
                + np.tile(self.grid[i], (self.na, 1))
            ) * int(self.stride[i])
            outs[row_ind : row_ind + length, 2:4] = (
                outs[row_ind : row_ind + length, 2:4] * 2
            ) ** 2 * np.repeat(self.anchor_grid[i], h * w, axis=0)
            row_ind += length
        return outs[np.newaxis, :]

    def process_mask(self, protos, masks_in, bboxes, shape, upsample=False):
        """
        Apply masks to bounding boxes using the output of the mask head.

        Args:
            protos (np.ndarray): A tensor of shape [mask_dim, mask_h, mask_w].
            masks_in (np.ndarray): A tensor of shape [n, mask_dim], where n is the number of masks after NMS.
            bboxes (np.ndarray): A tensor of shape [n, 4], where n is the number of masks after NMS.
            shape (tuple): A tuple of integers representing the size of the input image in the format (h, w).
            upsample (bool): A flag to indicate whether to upsample the mask to the original image size. Default is False.

        Returns:
            (np.ndarray): A binary mask tensor of shape [n, h, w],
            where n is the number of masks after NMS, and h and w
            are the height and width of the input image.
            The mask is applied to the bounding boxes.
        """
        c, mh, mw = protos.shape
        ih, iw = shape
        masks = 1 / (
            1
            + np.exp(
                -np.dot(masks_in, protos.reshape(c, -1).astype(float)).astype(
                    float
                )
            )
        )
        masks = masks.reshape(-1, mh, mw)

        downsampled_bboxes = bboxes.copy()
        downsampled_bboxes[:, 0] *= mw / iw
        downsampled_bboxes[:, 2] *= mw / iw
        downsampled_bboxes[:, 3] *= mh / ih
        downsampled_bboxes[:, 1] *= mh / ih
        masks = self.crop_mask_np(masks, downsampled_bboxes)  # CHW
        if upsample:
            if masks.shape[0] == 1:
                masks_np = np.squeeze(masks, axis=0)
                masks_resized = cv2.resize(
                    masks_np,
                    (shape[1], shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
                masks = np.expand_dims(masks_resized, axis=0)
            else:
                masks_np = np.transpose(masks, (1, 2, 0))
                masks_resized = cv2.resize(
                    masks_np,
                    (shape[1], shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
                masks = np.transpose(masks_resized, (2, 0, 1))
        masks[masks > 0.5] = 1
        masks[masks <= 0.5] = 0

        return masks

    def preprocess_rtdetr(self, image):
        """Preprocess the input image for RTDETR model."""
        # Get original image dimensions
        self.img_height, self.img_width = image.shape[:2]

        # Compute rescale ratio
        ratio_height = self.input_shape[0] / self.img_height
        ratio_width = self.input_shape[1] / self.img_width

        # Resize the image
        resized_image = cv2.resize(
            image,
            (0, 0),
            fx=ratio_width,
            fy=ratio_height,
            interpolation=cv2.INTER_LINEAR,
        )

        # Normalize image to [0, 1]
        resized_image_norm = resized_image.astype(np.float32) / 255.0

        # Convert HWC to CHW (height, width, channels) -> (channels, height, width)
        blob = resized_image_norm.transpose(2, 0, 1)

        # Add batch dimension: NCHW
        blob = np.expand_dims(blob, axis=0)

        # Make sure it's contiguous in memory
        blob = np.ascontiguousarray(blob)

        return blob

    def postprocess_rtdetr(self, prediction):
        """
        Postprocess the prediction of the RT-DETR model.
        """

        def _rescale_boxes(boxes, image_shape):
            """Rescale boxes from model input shape to original image shape."""
            image_height, image_width = image_shape

            # Extract boxes
            x1 = np.array([box[0] for box in boxes])
            y1 = np.array([box[1] for box in boxes])
            x2 = np.array([box[2] for box in boxes])
            y2 = np.array([box[3] for box in boxes])

            # Rescale from normalized coordinates to pixel coordinates
            x1 = np.floor(np.clip(x1 * image_width, 0, image_width - 1))
            y1 = np.floor(np.clip(y1 * image_height, 0, image_height - 1))
            x2 = np.ceil(np.clip(x2 * image_width, 0, image_width - 1))
            y2 = np.ceil(np.clip(y2 * image_height, 0, image_height - 1))

            # Create new boxes
            new_boxes = []
            for i in range(len(boxes)):
                new_boxes.append([x1[i], y1[i], x2[i], y2[i]])

            return new_boxes

        def _bbox_cxcywh_to_xyxy(boxes):
            """Convert bounding boxes from [cx, cy, w, h] to [x1, y1, x2, y2] format."""
            xyxy_boxes = []
            for box in boxes:
                x1 = box[0] - box[2] / 2.0
                y1 = box[1] - box[3] / 2.0
                x2 = box[0] + box[2] / 2.0
                y2 = box[1] + box[3] / 2.0
                xyxy_boxes.append([x1, y1, x2, y2])
            return xyxy_boxes

        outputs = prediction[0][0]

        # Extract boxes and scores
        num_boxes = outputs.shape[0]
        num_classes = len(self.classes)

        # Parse boxes and scores
        boxes = []
        scores = []
        for i in range(num_boxes):
            box = outputs[i, :4]
            score = outputs[i, 4 : 4 + num_classes]
            boxes.append(box)
            scores.append(score)

        boxes = np.array(boxes)
        scores = np.array(scores)

        xyxy_boxes = _bbox_cxcywh_to_xyxy(boxes)

        # Get max scores and corresponding class indices
        max_scores = np.max(scores, axis=1)
        class_indices = np.argmax(scores, axis=1)

        # Filter detections based on confidence threshold
        mask = max_scores > self.conf_thres
        filtered_boxes = [
            xyxy_boxes[i] for i in range(len(xyxy_boxes)) if mask[i]
        ]
        filtered_scores = [
            max_scores[i] for i in range(len(max_scores)) if mask[i]
        ]
        filtered_class_indices = [
            class_indices[i] for i in range(len(class_indices)) if mask[i]
        ]

        # Rescale boxes to original image size
        filtered_boxes = _rescale_boxes(
            filtered_boxes, (self.img_height, self.img_width)
        )

        boxes, class_ids, scores, masks, keypoints = [], [], [], None, None
        for box, score, class_idx in zip(
            filtered_boxes, filtered_scores, filtered_class_indices
        ):
            if self.filter_classes and class_idx not in self.filter_classes:
                continue
            boxes.append(box)
            class_ids.append([class_idx])
            scores.append([score])

        return (
            np.array(boxes),
            np.array(class_ids),
            np.array(scores),
            masks,
            keypoints,
        )

    def postprocess_v10(
        self, prediction, task="det", conf_thres=0.25, classes=None
    ):
        x = prediction[prediction[:, 4] >= conf_thres]
        x[:, -1] = x[:, -1].astype(int)
        if classes is not None:
            x = x[np.isin(x[:, -1], classes)]
        return [x]

    @staticmethod
    def crop_mask_np(masks, boxes):
        """
        It takes a mask and a bounding box, and returns a mask that is cropped to the bounding box.

        Args:
            masks (np.ndarray): [n, h, w] array of masks.
            boxes (np.ndarray): [n, 4] array of bbox coordinates in relative point form.

        Returns:
            (np.ndarray): The masks are being cropped to the bounding box.
        """
        n, h, w = masks.shape
        x1, y1, x2, y2 = np.hsplit(boxes[:, :, None], 4)
        r = np.arange(w, dtype=x1.dtype)[None, None, :]  # rows shape(1,1,w)
        c = np.arange(h, dtype=x1.dtype)[None, :, None]  # cols shape(1,h,1)

        return masks * ((r >= x1) & (r < x2) & (c >= y1) & (c < y2))

    @staticmethod
    def rescale_coords_v10(boxes, image_shape, input_shape):
        """
        Rescale the coordinates of the bounding boxes.

        Args:
            boxes (np.ndarray): [n, 4] array of bbox coordinates in relative point form.
            image_shape (tuple): A tuple of integers representing
                the size of the input image in the format (h, w).
            input_shape (tuple): A tuple of integers representing
                the size of the input image in the format (h, w).

        Returns:
            boxes (np.ndarray): [n, 4] array of bbox coordinates in relative point form.
        """
        image_height, image_width = image_shape
        input_height, input_width = input_shape

        scale = min(input_width / image_width, input_height / image_height)

        pad_w = (input_width - image_width * scale) / 2
        pad_h = (input_height - image_height * scale) / 2

        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_w) / scale
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_h) / scale

        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, image_width)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, image_height)

        return boxes

    def unload(self):
        del self.net
