import cv2
import os
import os.path as osp
import shutil
import tempfile
import time
import subprocess
import datetime
import sys

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QFileDialog,
    QMessageBox,
    QProgressDialog,
    QDialog,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QCheckBox,
    QGroupBox,
    QApplication,
)

from anylabeling.views.labeling.chatbot.style import ChatbotDialogStyle
from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.utils.qt import new_icon_path
from anylabeling.views.labeling.utils.style import (
    get_msg_box_style,
    get_progress_dialog_style,
    get_ok_btn_style,
    get_cancel_btn_style,
)
from anylabeling.views.labeling.widgets import Popup
from anylabeling.config import get_config, save_config

#获取时间戳转字符串
def get_timestr():
    tmstr = datetime.datetime.now().strftime("%Y%m%d%H%M%S-")
    return tmstr


def find_ffmpeg_executable():
    """Find ffmpeg in PATH and common Python/Conda locations."""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return ffmpeg_path

    candidates = []
    env_prefixes = [
        os.environ.get("CONDA_PREFIX"),
        os.environ.get("VIRTUAL_ENV"),
        sys.prefix,
        sys.base_prefix,
        r"D:\PYTHON\Anaconda3",
    ]
    for prefix in env_prefixes:
        if not prefix:
            continue
        candidates.extend(
            [
                osp.join(prefix, "Library", "bin", "ffmpeg.exe"),
                osp.join(prefix, "Scripts", "ffmpeg.exe"),
                osp.join(prefix, "bin", "ffmpeg.exe"),
            ]
        )

    for candidate in candidates:
        if candidate and osp.isfile(candidate):
            return candidate

    return None

class FrameExtractionDialog(QDialog):
    def __init__(self, parent=None, total_frames=0, fps=0, video_width=0, video_height=0, saved_crop_config=None, default_prefix=None):
        super().__init__(parent)
        self.total_frames = total_frames
        self.fps = fps
        self.video_width = video_width
        self.video_height = video_height
        self.saved_crop_config = saved_crop_config or {}
        self.default_prefix = default_prefix
        self.setup_ui()

    def setup_ui(self):
        self.setWindowTitle(self.tr("Frame Extraction Settings"))
        self.setStyleSheet(get_msg_box_style())
        layout = QVBoxLayout()
        layout.setSpacing(8)
        layout.setContentsMargins(12, 8, 12, 12)

        # Interval input
        interval_layout = QHBoxLayout()
        template = self.tr("Frame interval (fps: %.2f):")
        interval_label = QLabel(template % self.fps)
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, max(1, self.total_frames))
        self.interval_spin.setValue(1)
        self.interval_spin.setStyleSheet(
            ChatbotDialogStyle.get_spinbox_style(
                up_arrow_url=new_icon_path("caret-up", "svg"),
                down_arrow_url=new_icon_path("caret-down", "svg"),
            )
        )
        self.interval_spin.setMinimumWidth(100)
        interval_layout.addWidget(interval_label)
        interval_layout.addWidget(self.interval_spin)

        # Prefix input
        prefix_layout = QHBoxLayout()
        prefix_label = QLabel(self.tr("Filename prefix:"))
        self.prefix_edit = QLineEdit()
        base_style = ChatbotDialogStyle.get_settings_edit_style()
        self.prefix_edit.setStyleSheet(
            base_style
            + """
            QLineEdit {
                padding-top: 6px;
                padding-right: 8px;
                padding-bottom: 0px;
                padding-left: 8px;
                min-height: 28px;
            }
            """
        )
        self.prefix_edit.setText(self.default_prefix if self.default_prefix else get_timestr())
        prefix_layout.addWidget(prefix_label)
        prefix_layout.addWidget(self.prefix_edit)
        prefix_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)

        # Sequence length input
        seq_layout = QHBoxLayout()
        seq_label = QLabel(self.tr("Number sequence length:"))
        self.seq_spin = QSpinBox()
        self.seq_spin.setRange(3, 10)
        self.seq_spin.setValue(5)
        self.seq_spin.setMinimumWidth(100)
        self.seq_spin.setStyleSheet(
            ChatbotDialogStyle.get_spinbox_style(
                up_arrow_url=new_icon_path("caret-up", "svg"),
                down_arrow_url=new_icon_path("caret-down", "svg"),
            )
        )
        seq_layout.addWidget(seq_label)
        seq_layout.addWidget(self.seq_spin)

        layout.addLayout(prefix_layout)
        layout.addLayout(seq_layout)
        layout.addLayout(interval_layout)

        # Example output
        self.example_label = QLabel()
        self.update_example()
        layout.addWidget(self.example_label)

        # === Crop Region Settings ===
        crop_group = QGroupBox(self.tr("Crop Region (Optional)"))
        crop_group.setStyleSheet(
            """
            QGroupBox {
                font-weight: bold;
                border: 1px solid #555;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            """
        )
        crop_layout = QVBoxLayout()
        crop_layout.setSpacing(6)

        # Enable crop checkbox - load saved value
        self.enable_crop_checkbox = QCheckBox(self.tr("Enable crop"))
        saved_enable = self.saved_crop_config.get("enable", False)
        self.enable_crop_checkbox.setChecked(saved_enable)
        self.enable_crop_checkbox.setStyleSheet(
            """
            QCheckBox {
                spacing: 5px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
            }
            """
        )
        crop_layout.addWidget(self.enable_crop_checkbox)

        # Video size info
        if self.video_width > 0 and self.video_height > 0:
            size_info_label = QLabel(
                self.tr(f"Video size: {self.video_width} x {self.video_height}")
            )
            size_info_label.setStyleSheet("color: #888; font-size: 11px;")
            crop_layout.addWidget(size_info_label)

        # Crop coordinates input - load saved values (use QLineEdit instead of QSpinBox)
        coords_layout = QHBoxLayout()
        coords_layout.addWidget(QLabel(self.tr("X1:")))
        self.crop_x1_edit = QLineEdit()
        saved_x1 = self.saved_crop_config.get("x1", 0)
        self.crop_x1_edit.setText(str(saved_x1))
        self.crop_x1_edit.setMinimumWidth(60)
        self.crop_x1_edit.setStyleSheet(
            base_style
            + """
            QLineEdit {
                padding-top: 4px;
                padding-right: 6px;
                padding-bottom: 4px;
                padding-left: 6px;
                min-height: 24px;
            }
            """
        )
        coords_layout.addWidget(self.crop_x1_edit)

        coords_layout.addWidget(QLabel(self.tr("Y1:")))
        self.crop_y1_edit = QLineEdit()
        saved_y1 = self.saved_crop_config.get("y1", 0)
        self.crop_y1_edit.setText(str(saved_y1))
        self.crop_y1_edit.setMinimumWidth(60)
        self.crop_y1_edit.setStyleSheet(
            base_style
            + """
            QLineEdit {
                padding-top: 4px;
                padding-right: 6px;
                padding-bottom: 4px;
                padding-left: 6px;
                min-height: 24px;
            }
            """
        )
        coords_layout.addWidget(self.crop_y1_edit)

        coords_layout.addWidget(QLabel(self.tr("X2:")))
        self.crop_x2_edit = QLineEdit()
        saved_x2 = self.saved_crop_config.get("x2", self.video_width if self.video_width > 0 else 0)
        self.crop_x2_edit.setText(str(saved_x2))
        self.crop_x2_edit.setMinimumWidth(60)
        self.crop_x2_edit.setStyleSheet(
            base_style
            + """
            QLineEdit {
                padding-top: 4px;
                padding-right: 6px;
                padding-bottom: 4px;
                padding-left: 6px;
                min-height: 24px;
            }
            """
        )
        coords_layout.addWidget(self.crop_x2_edit)

        coords_layout.addWidget(QLabel(self.tr("Y2:")))
        self.crop_y2_edit = QLineEdit()
        saved_y2 = self.saved_crop_config.get("y2", self.video_height if self.video_height > 0 else 0)
        self.crop_y2_edit.setText(str(saved_y2))
        self.crop_y2_edit.setMinimumWidth(60)
        self.crop_y2_edit.setStyleSheet(
            base_style
            + """
            QLineEdit {
                padding-top: 4px;
                padding-right: 6px;
                padding-bottom: 4px;
                padding-left: 6px;
                min-height: 24px;
            }
            """
        )
        coords_layout.addWidget(self.crop_y2_edit)

        crop_layout.addLayout(coords_layout)

        # Crop size preview
        self.crop_size_label = QLabel()
        self.update_crop_size()
        crop_layout.addWidget(self.crop_size_label)

        crop_group.setLayout(crop_layout)
        layout.addWidget(crop_group)

        # Connect crop signals
        self.enable_crop_checkbox.stateChanged.connect(self.update_crop_size)
        self.crop_x1_edit.textChanged.connect(self.update_crop_size)
        self.crop_y1_edit.textChanged.connect(self.update_crop_size)
        self.crop_x2_edit.textChanged.connect(self.update_crop_size)
        self.crop_y2_edit.textChanged.connect(self.update_crop_size)

        # Buttons
        button_layout = QHBoxLayout()
        ok_button = QPushButton(self.tr("OK"))
        ok_button.setStyleSheet(get_ok_btn_style())
        cancel_button = QPushButton(self.tr("Cancel"))
        cancel_button.setStyleSheet(get_cancel_btn_style())

        ok_button.clicked.connect(self.accept)
        cancel_button.clicked.connect(self.reject)

        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        # Connect signals
        self.prefix_edit.textChanged.connect(self.update_example)
        self.seq_spin.valueChanged.connect(self.update_example)

        self.setLayout(layout)
        self.resize(480, 320)

    def update_example(self):
        example = f"{self.prefix_edit.text()}{str(1).zfill(self.seq_spin.value())}.jpg"
        template = self.tr("Example output: {example}")
        self.example_label.setText(template.format(example=example))

    def update_crop_size(self):
        if self.enable_crop_checkbox.isChecked():
            try:
                x1 = int(self.crop_x1_edit.text() or 0)
                y1 = int(self.crop_y1_edit.text() or 0)
                x2 = int(self.crop_x2_edit.text() or 0)
                y2 = int(self.crop_y2_edit.text() or 0)
                width = max(0, x2 - x1)
                height = max(0, y2 - y1)
                self.crop_size_label.setText(
                    self.tr(f"Crop size: {width} x {height}")
                )
                self.crop_size_label.setStyleSheet("color: #4CAF50; font-size: 11px;")
            except ValueError:
                self.crop_size_label.setText(self.tr("Invalid coordinates"))
                self.crop_size_label.setStyleSheet("color: #f44336; font-size: 11px;")
        else:
            self.crop_size_label.setText(self.tr("Crop disabled - full frame will be extracted"))
            self.crop_size_label.setStyleSheet("color: #888; font-size: 11px;")

    def get_values(self):
        crop_enabled = self.enable_crop_checkbox.isChecked()
        crop_box = None
        if crop_enabled:
            try:
                crop_box = [
                    int(self.crop_x1_edit.text() or 0),
                    int(self.crop_y1_edit.text() or 0),
                    int(self.crop_x2_edit.text() or 0),
                    int(self.crop_y2_edit.text() or 0),
                ]
            except ValueError:
                crop_box = [0, 0, 0, 0]
        return (
            self.interval_spin.value(),
            self.prefix_edit.text(),
            self.seq_spin.value(),
            crop_box,
        )

    def get_crop_config(self):
        """Return crop config for saving"""
        try:
            x1 = int(self.crop_x1_edit.text() or 0)
            y1 = int(self.crop_y1_edit.text() or 0)
            x2 = int(self.crop_x2_edit.text() or 0)
            y2 = int(self.crop_y2_edit.text() or 0)
        except ValueError:
            x1, y1, x2, y2 = 0, 0, 0, 0
        return {
            "enable": self.enable_crop_checkbox.isChecked(),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
        }


def extract_frames_from_video(self, input_file, out_dir, default_prefix=None,
        extract_interval=None, extract_prefix=None, extract_seq_len=None, extract_crop_box=None):
    temp_video_path = None
    video_capture = None
    opened_successfully = False
    ffmpeg_path = None
    show_dialog = (extract_interval is None)

    try:
        input_file_str = str(input_file)

        # Load video directly
        video_capture = cv2.VideoCapture(input_file_str)
        if video_capture.isOpened():
            opened_successfully = True
        else:
            video_capture.release()
            logger.warning(
                f"Loading video failed. Trying temporary file workaround."
            )

            try:
                with open(input_file, "rb") as f:
                    video_data = f.read()
                _, ext = osp.splitext(input_file)
                suffix = ext if ext else ".mp4"
                temp_file = tempfile.NamedTemporaryFile(
                    suffix=suffix, delete=False
                )
                temp_video_path = temp_file.name
                temp_file.write(video_data)
                temp_file.close()
                logger.debug(
                    f"Writing video data to temporary file: {temp_video_path}"
                )

                video_capture = cv2.VideoCapture(temp_video_path)
                if video_capture.isOpened():
                    opened_successfully = True
                else:
                    video_capture.release()
                    logger.error(
                        f"Failed to open video via temporary file: {temp_video_path}"
                    )
            except Exception as e:
                logger.error(f"Error during temporary file workaround: {e}")
                if video_capture:
                    video_capture.release()

        if not opened_successfully:
            popup = Popup(
                f"Failed to open video file: {osp.basename(input_file)}",
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return None

        # --- Proceed with frame extraction settings ---
        total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = video_capture.get(cv2.CAP_PROP_FPS)
        video_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        video_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Handle cases where fps might be 0 or invalid
        if not fps or fps <= 0:
            logger.warning(
                f"Invalid or zero FPS ({fps}) detected for video. Defaulting FPS to 30 for calculations."
            )
            fps = 30.0  # Assign a default FPS
        logger.info(
            f"Video opened: Total Frames ~{total_frames}, FPS ~{fps:.2f}, Size: {video_width}x{video_height}"
        )

        # --- Load or use provided extraction settings ---
        if show_dialog:
            config = get_config()
            saved_crop_config = config.get("video_crop", {})

            dialog = FrameExtractionDialog(self, total_frames, fps, video_width, video_height, saved_crop_config, default_prefix)
            if not dialog.exec():
                logger.info(
                    "Frame extraction cancelled by user in settings dialog."
                )
                return None

            new_crop_config = dialog.get_crop_config()
            config["video_crop"] = new_crop_config
            save_config(config)

            interval, prefix, seq_len, crop_box = dialog.get_values()
        else:
            interval = extract_interval
            prefix = extract_prefix
            seq_len = extract_seq_len
            crop_box = extract_crop_box

        os.makedirs(out_dir, exist_ok=True)

        # --- Check for ffmpeg ---
        ffmpeg_path = find_ffmpeg_executable()

        # Inner try: Handle the actual extraction (ffmpeg or OpenCV)
        try:
            if ffmpeg_path:
                logger.info(f"Detected ffmpeg for extraction: {ffmpeg_path}")
                # --- FFMPEG Path ---
                # VideoCapture is no longer needed once ffmpeg takes over
                if video_capture and video_capture.isOpened():
                    video_capture.release()

                progress_dialog = QProgressDialog(
                    self.tr("Extracting frames using ffmpeg..."),
                    self.tr("Cancel"),
                    0,
                    0,
                    self,  # Range (0,0) makes it indeterminate
                )
                progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
                progress_dialog.setWindowTitle(self.tr("Progress"))
                progress_dialog.setMinimumWidth(400)
                progress_dialog.setMinimumHeight(150)
                progress_dialog.setStyleSheet(
                    get_progress_dialog_style(color="#1d1d1f", height=20)
                )
                progress_dialog.show()
                QApplication.processEvents()  # Ensure dialog is displayed

                video_source_path = (
                    temp_video_path if temp_video_path else input_file_str
                )
                output_pattern = osp.join(out_dir, f"{prefix}%0{seq_len}d.jpg")
                output_fps = (
                    fps / interval if interval > 0 else fps
                )  # Avoid division by zero
                vf_filters = [f"fps={output_fps}"]
                if crop_box:
                    crop_x1, crop_y1, crop_x2, crop_y2 = crop_box
                    crop_x1 = max(0, min(crop_x1, video_width))
                    crop_y1 = max(0, min(crop_y1, video_height))
                    crop_x2 = max(0, min(crop_x2, video_width))
                    crop_y2 = max(0, min(crop_y2, video_height))
                    crop_width = crop_x2 - crop_x1
                    crop_height = crop_y2 - crop_y1
                    if crop_width > 0 and crop_height > 0:
                        vf_filters.append(
                            f"crop={crop_width}:{crop_height}:{crop_x1}:{crop_y1}"
                        )
                        logger.info(
                            f"Applied ffmpeg crop region: ({crop_x1},{crop_y1}) -> ({crop_x2},{crop_y2})"
                        )
                    else:
                        logger.warning(
                            f"Invalid crop region for ffmpeg extraction: {crop_box}. Skipping crop."
                        )

                cmd = [
                    ffmpeg_path,
                    "-y",
                    "-i",
                    video_source_path,
                    "-vf",
                    ",".join(vf_filters),
                    "-qscale:v",
                    "2",  # High quality JPEG
                    "-start_number",
                    "0",
                    output_pattern,
                ]
                logger.info(f"Running ffmpeg command: {' '.join(cmd)}")

                ffmpeg_failed = False
                ffmpeg_log_path = None
                try:
                    ffmpeg_log = tempfile.NamedTemporaryFile(
                        mode="w+",
                        suffix=".log",
                        prefix="xanylabeling_ffmpeg_",
                        encoding="utf-8",
                        errors="replace",
                        delete=False,
                    )
                    ffmpeg_log_path = ffmpeg_log.name
                    # Write ffmpeg output to a file instead of PIPE. Some HEVC
                    # files emit enough decoder warnings to fill PIPE and block.
                    process = subprocess.Popen(
                        cmd,
                        stdout=ffmpeg_log,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    while process.poll() is None:  # While process is running
                        QApplication.processEvents()  # Keep UI responsive
                        if progress_dialog.wasCanceled():
                            logger.warning(
                                "Cancellation requested for ffmpeg process."
                            )
                            try:
                                process.terminate()  # Ask nicely first
                                process.wait(timeout=2)  # Wait a bit
                            except subprocess.TimeoutExpired:
                                logger.warning(
                                    "ffmpeg did not terminate gracefully, killing."
                                )
                                process.kill()  # Force kill
                            logger.warning(
                                "ffmpeg process terminated due to cancellation."
                            )
                            ffmpeg_failed = (
                                True  # Treat cancellation as failure for now
                            )
                            break

                    ffmpeg_log.close()
                    if not ffmpeg_failed:
                        progress_dialog.setLabelText(
                            self.tr("Verifying extracted frames...")
                        )
                        QApplication.processEvents()
                        time.sleep(0.5)

                        if process.returncode != 0:
                            ffmpeg_log_text = ""
                            if ffmpeg_log_path and osp.exists(ffmpeg_log_path):
                                try:
                                    with open(
                                        ffmpeg_log_path,
                                        "r",
                                        encoding="utf-8",
                                        errors="replace",
                                    ) as log_file:
                                        ffmpeg_log_text = log_file.read()[-4000:]
                                except OSError as log_e:
                                    ffmpeg_log_text = f"Could not read ffmpeg log: {log_e}"
                            logger.error(
                                f"ffmpeg failed with exit code {process.returncode}"
                            )
                            logger.error(f"ffmpeg output: {ffmpeg_log_text}")
                            progress_dialog.setLabelText(
                                self.tr("ffmpeg failed. Check logs.")
                            )
                            QApplication.processEvents()
                            time.sleep(0.3)
                            progress_dialog.close()
                            popup = Popup(
                                self.tr("ffmpeg failed. Check logs."),
                                self,
                                icon=new_icon_path("warning", "svg"),
                            )
                            popup.show_popup(self, position="center")
                            ffmpeg_failed = True
                        else:
                            logger.info(
                                "ffmpeg command completed successfully."
                            )
                            saved_frame_count = len(
                                [
                                    name
                                    for name in os.listdir(out_dir)
                                    if name.startswith(prefix)
                                    and name.endswith(".jpg")
                                ]
                            )
                            logger.info(
                                f"ffmpeg extracted approximately {saved_frame_count} frames to {out_dir}"
                            )
                            if saved_frame_count <= 0:
                                progress_dialog.setLabelText(
                                    self.tr("ffmpeg extracted 0 frames. Check logs.")
                                )
                                QApplication.processEvents()
                                time.sleep(0.3)
                                progress_dialog.close()
                                popup = Popup(
                                    self.tr("ffmpeg extracted 0 frames. Check logs."),
                                    self,
                                    icon=new_icon_path("warning", "svg"),
                                )
                                popup.show_popup(self, position="center")
                                ffmpeg_failed = True
                            else:
                                progress_dialog.setLabelText(
                                    self.tr(
                                        f"Completed! Extracted {saved_frame_count} frames."
                                    )
                                )
                                QApplication.processEvents()
                                time.sleep(0.3)

                    if progress_dialog.isVisible():
                        progress_dialog.close()
                    if not ffmpeg_failed and ffmpeg_log_path and osp.exists(ffmpeg_log_path):
                        try:
                            os.remove(ffmpeg_log_path)
                        except OSError as log_e:
                            logger.warning(
                                f"Could not remove ffmpeg log file {ffmpeg_log_path}: {log_e}"
                            )

                except FileNotFoundError:
                    logger.error(
                        f"ffmpeg command failed: {ffmpeg_path} not found or not executable."
                    )
                    if progress_dialog.isVisible():
                        progress_dialog.close()
                    popup = Popup(
                        self.tr("ffmpeg not found."),
                        self,
                        icon=new_icon_path("error", "svg"),
                    )
                    popup.show_popup(self, position="center")
                    ffmpeg_failed = True
                except Exception as e:
                    logger.exception(
                        f"An error occurred while running ffmpeg: {e}"
                    )
                    if progress_dialog.isVisible():
                        progress_dialog.close()
                    popup = Popup(
                        f"{self.tr('Error running ffmpeg')}: {e}",
                        self,
                        icon=new_icon_path("error", "svg"),
                    )
                    popup.show_popup(self, position="center")
                    ffmpeg_failed = True

                if ffmpeg_failed:
                    return None  # Indicate failure if ffmpeg path failed

            else:
                # Use OpenCV only when ffmpeg is not available.
                if crop_box:
                    logger.info(f"ffmpeg not found. Crop enabled: {crop_box}. Using OpenCV for extraction with crop.")
                else:
                    logger.info("ffmpeg not found. Using OpenCV for extraction.")

                # --- OpenCV Path ---
                estimated_frames = (
                    (total_frames + interval - 1) // interval
                    if total_frames > 0 and interval > 0
                    else 0
                )

                progress_msg = self.tr("Extracting frames (OpenCV)... Please wait...")
                if crop_box:
                    progress_msg = self.tr(f"Extracting and cropping frames... Crop: {crop_box[2]-crop_box[0]}x{crop_box[3]-crop_box[1]}")

                progress_dialog = QProgressDialog(
                    progress_msg,
                    self.tr("Cancel"),
                    0,
                    estimated_frames,
                    self,
                )
                progress_dialog.setWindowModality(Qt.WindowModality.WindowModal)
                progress_dialog.setWindowTitle(self.tr("Progress"))
                progress_dialog.setMinimumWidth(400)
                progress_dialog.setMinimumHeight(150)
                progress_dialog.setStyleSheet(
                    get_progress_dialog_style(color="#1d1d1f", height=20)
                )
                progress_dialog.setValue(0)
                progress_dialog.show()

                frame_count = 0
                saved_frame_count = 0
                extraction_cancelled = False

                # Prepare crop coordinates
                if crop_box:
                    crop_x1, crop_y1, crop_x2, crop_y2 = crop_box
                    # Ensure crop coordinates are within frame bounds
                    crop_x1 = max(0, min(crop_x1, video_width))
                    crop_y1 = max(0, min(crop_y1, video_height))
                    crop_x2 = max(0, min(crop_x2, video_width))
                    crop_y2 = max(0, min(crop_y2, video_height))
                    logger.info(f"Applied crop region: ({crop_x1},{crop_y1}) -> ({crop_x2},{crop_y2})")

                while True:
                    if progress_dialog.wasCanceled():
                        logger.info(
                            "Frame extraction cancelled by user (OpenCV)."
                        )
                        extraction_cancelled = True
                        break

                    if not video_capture.isOpened():
                        logger.warning(
                            "Video capture became unopened during OpenCV processing."
                        )
                        break

                    ret, frame = video_capture.read()
                    if not ret:
                        break

                    if frame_count % interval == 0:
                        # Apply crop if enabled
                        if crop_box:
                            frame_height, frame_width = frame.shape[:2]
                            # Recalculate crop bounds for current frame
                            actual_x1 = max(0, min(crop_x1, frame_width))
                            actual_y1 = max(0, min(crop_y1, frame_height))
                            actual_x2 = max(0, min(crop_x2, frame_width))
                            actual_y2 = max(0, min(crop_y2, frame_height))

                            if actual_x2 > actual_x1 and actual_y2 > actual_y1:
                                frame = frame[actual_y1:actual_y2, actual_x1:actual_x2]
                            else:
                                logger.warning(f"Invalid crop region for frame {frame_count}, skipping crop")

                        frame_filename = osp.join(
                            out_dir,
                            f"{prefix}{str(saved_frame_count).zfill(seq_len)}.jpg",
                        )
                        try:
                            # opencv 保存中文路径的方式
                            cv2.imencode(".jpg", frame)[1].tofile(frame_filename)
                        except Exception as e:
                            logger.error(
                                f"Error writing frame {frame_filename}: {e}"
                            )

                        saved_frame_count += 1
                        progress_dialog.setValue(saved_frame_count)

                    frame_count += 1
                    QApplication.processEvents()  # Keep UI responsive

                progress_dialog.close()

                if extraction_cancelled:
                    logger.warning(
                        f"Extraction cancelled. Frames saved so far (OpenCV): {saved_frame_count}"
                    )
                else:
                    logger.info(
                        f"OpenCV extraction finished. Saved frames: {saved_frame_count}"
                    )
                    if saved_frame_count <= 0:
                        popup = Popup(
                            self.tr("OpenCV extracted 0 frames. Please install ffmpeg or check the video codec."),
                            self,
                            icon=new_icon_path("warning", "svg"),
                        )
                        popup.show_popup(self, position="center")
                        return None

            # --- Common success return (after ffmpeg or OpenCV) ---
            return out_dir

        # Except block for the *inner* try (extraction phase: ffmpeg or OpenCV)
        except Exception as extraction_e:
            logger.exception(
                f"An unexpected error occurred during frame extraction logic: {extraction_e}"
            )
            popup = Popup(
                f"An unexpected error occurred during extraction: {extraction_e}",
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return None  # Indicate failure of extraction phase

    # Except block for the *outer* try (opening/setup phase)
    except Exception as opening_e:
        logger.exception(
            f"An unexpected error occurred during video opening/setup: {opening_e}"
        )
        # Use Popup instead of QMessageBox
        popup = Popup(
            f"An error occurred during setup: {opening_e}",
            self,
            icon=new_icon_path("error", "svg"),
        )
        popup.show_popup(self, position="center")
        return None  # Indicate failure

    # Finally block for the *outer* try (always runs)
    finally:
        # Release capture if it exists and is opened (mainly for OpenCV path or if ffmpeg failed early)
        if video_capture is not None and video_capture.isOpened():
            logger.info("Releasing video capture resource.")
            video_capture.release()
        # Clean up the temporary file if created
        if temp_video_path and osp.exists(temp_video_path):
            try:
                logger.debug(
                    f"Removing temporary video file: {temp_video_path}"
                )
                os.remove(temp_video_path)
            except OSError as e:
                logger.error(
                    f"Error removing temporary file {temp_video_path}: {e}"
                )


def open_video_file(self):
    if not self.may_continue():
        return

    filter = "Video Files (*.asf *.avi *.m4v *.mkv *.mov *.mp4 *.mpeg *.mpg *.ts *.wmv);;All Files (*)"
    input_files, _ = QFileDialog.getOpenFileNames(
        self,
        self.tr("Open Video file(s)"),
        "",
        filter,
    )

    if not input_files:
        logger.warning("No video files selected.")
        return

    # Single output directory based on first video's name and timestamp
    first_video = input_files[0]
    base_dir = osp.dirname(first_video)
    ts = get_timestr()
    out_dir = osp.join(base_dir, f"video_frames_{ts}")

    if osp.exists(out_dir):
        response = QMessageBox()
        response.setIcon(QMessageBox.Warning)
        response.setWindowTitle(self.tr("Warning"))
        response.setText(self.tr("Directory Already Exists"))
        response.setInformativeText(
            self.tr(f"Directory '{osp.basename(out_dir)}' already exists. Overwrite?")
        )
        response.setStandardButtons(QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok)
        response.setDefaultButton(QMessageBox.StandardButton.Ok)
        response.setStyleSheet(get_msg_box_style())

        if response.exec() != QMessageBox.StandardButton.Ok:
            return
        try:
            shutil.rmtree(out_dir)
        except OSError as e:
            logger.error(f"Failed to remove directory {out_dir}: {e}")
            popup = Popup(
                f"Failed to remove existing directory: {e}",
                self,
                icon=new_icon_path("error", "svg"),
            )
            popup.show_popup(self, position="center")
            return

    os.makedirs(out_dir, exist_ok=True)

    # Show settings dialog once using first video's info
    first_video_path = input_files[0]
    video_capture = cv2.VideoCapture(str(first_video_path))
    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    video_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_capture.release()
    if not fps or fps <= 0:
        fps = 30.0

    config = get_config()
    saved_crop_config = config.get("video_crop", {})
    dialog = FrameExtractionDialog(self, total_frames, fps, video_width, video_height, saved_crop_config)
    if not dialog.exec():
        return
    new_crop_config = dialog.get_crop_config()
    config["video_crop"] = new_crop_config
    save_config(config)
    interval, user_prefix, seq_len, crop_box = dialog.get_values()

    result_dir = None
    for input_file in input_files:
        if not osp.exists(input_file):
            logger.warning(f"Video file does not exist: {input_file}")
            continue

        # Prefix combined: user_prefix + video name
        video_name = osp.splitext(osp.basename(input_file))[0]
        combined_prefix = f"{user_prefix}_{video_name}_" if user_prefix else f"{video_name}_"
        logger.info(f"Starting frame extraction: {input_file} -> {out_dir}")
        result_dir = extract_frames_from_video(
            self, input_file, out_dir,
            default_prefix=combined_prefix,
            extract_interval=interval,
            extract_prefix=combined_prefix,
            extract_seq_len=seq_len,
            extract_crop_box=crop_box,
        )
        if result_dir:
            logger.info(f"Frames extracted for: {video_name}")

    # Import the output folder
    if result_dir:
        self.import_image_folder(result_dir)
    else:
        logger.warning(
            f"Frame extraction failed or was cancelled for: {input_file}"
        )
        # Optional: Clean up empty output directory if extraction failed completely before starting
        if osp.exists(out_dir) and not os.listdir(out_dir):
            try:
                os.rmdir(out_dir)
                logger.info(f"Removed empty output directory: {out_dir}")
            except OSError as e:
                logger.error(
                    f"Failed to remove empty output directory {out_dir}: {e}"
                )
        elif osp.exists(out_dir):
            logger.info(
                f"Output directory {out_dir} may contain partial results from cancellation or failure."
            )
