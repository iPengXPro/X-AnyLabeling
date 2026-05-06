import cv2
import logging

logger = logging.getLogger(__name__)


def _is_opencv_cuda_available():
    """Check if OpenCV CUDA backend is available."""
    try:
        return cv2.cuda.getCudaEnabledDeviceCount() > 0
    except Exception:
        return False


class DnnBaseModel:
    def __init__(self, model_path, device_type: str = "cpu") -> None:
        self.net = cv2.dnn.readNet(model_path)
        if device_type.lower() == "gpu" and _is_opencv_cuda_available():
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        else:
            if device_type.lower() == "gpu" and not _is_opencv_cuda_available():
                logger.warning(
                    "OpenCV CUDA not available. Falling back to CPU for DNN model."
                )
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def get_dnn_inference(self, blob, extract=True, squeeze=False):
        self.net.setInput(blob)
        outs = self.net.forward(self.net.getUnconnectedOutLayersNames())
        if extract:
            outs = outs[0]
        if squeeze:
            outs = outs.squeeze(axis=0)
        return outs
