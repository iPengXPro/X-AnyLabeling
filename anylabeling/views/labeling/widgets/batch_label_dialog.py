import copy
import json
import os

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressDialog,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from anylabeling.views.labeling.logger import logger
from anylabeling.views.labeling.utils.qt import new_icon_path
from anylabeling.views.labeling.utils.style import (
    get_cancel_btn_style,
    get_msg_box_style,
    get_ok_btn_style,
    get_spinbox_style,
)


class BatchReplaceLabelsDialog(QDialog):
    """Dialog for batch replacing labels in JSON annotation files."""

    def __init__(self, parent=None, folder_path="", prefix="", suffix=".json"):
        super().__init__(parent)
        self.folder_path = folder_path
        self.default_prefix = prefix
        self.default_suffix = suffix
        self.setup_ui()

    def setup_ui(self):
        self.setWindowTitle(self.tr("Batch Replace Labels"))
        self.setStyleSheet(get_msg_box_style())
        self.setMinimumWidth(520)
        layout = QVBoxLayout()
        layout.setSpacing(8)
        layout.setContentsMargins(12, 8, 12, 12)

        # Folder path
        folder_layout = QHBoxLayout()
        folder_layout.addWidget(QLabel(self.tr("Folder:")))
        self.folder_edit = QLineEdit()
        self.folder_edit.setText(self.folder_path)
        self.folder_edit.setPlaceholderText(self.tr("Path to JSON files..."))
        self.folder_edit.setMinimumWidth(300)
        folder_layout.addWidget(self.folder_edit)
        layout.addLayout(folder_layout)

        # File range
        range_group = QGroupBox(self.tr("File Range"))
        range_group.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px;
                        margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            """
        )
        range_layout = QVBoxLayout()

        # Mode: All files or range
        mode_layout = QHBoxLayout()
        self.all_files_check = QCheckBox(self.tr("Process all files in folder"))
        self.all_files_check.setChecked(True)
        mode_layout.addWidget(self.all_files_check)
        range_layout.addLayout(mode_layout)

        range_input_layout = QHBoxLayout()
        range_input_layout.addWidget(QLabel(self.tr("Start:")))
        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, 99999)
        self.start_spin.setValue(1)
        self.start_spin.setEnabled(False)
        range_input_layout.addWidget(self.start_spin)

        range_input_layout.addWidget(QLabel(self.tr("End:")))
        self.end_spin = QSpinBox()
        self.end_spin.setRange(0, 99999)
        self.end_spin.setValue(20)
        self.end_spin.setEnabled(False)
        range_input_layout.addWidget(self.end_spin)

        range_input_layout.addWidget(QLabel(self.tr("Prefix:")))
        self.prefix_edit = QLineEdit()
        self.prefix_edit.setText(self.default_prefix)
        self.prefix_edit.setEnabled(False)
        self.prefix_edit.setMinimumWidth(120)
        range_input_layout.addWidget(self.prefix_edit)

        range_input_layout.addWidget(QLabel(self.tr("Suffix:")))
        self.suffix_edit = QLineEdit()
        self.suffix_edit.setText(self.default_suffix)
        self.suffix_edit.setEnabled(False)
        self.suffix_edit.setMaximumWidth(80)
        range_input_layout.addWidget(self.suffix_edit)

        range_layout.addLayout(range_input_layout)

        # Connect toggle
        self.all_files_check.stateChanged.connect(self._toggle_range_mode)

        range_group.setLayout(range_layout)
        layout.addWidget(range_group)

        # Label mapping table
        mapping_group = QGroupBox(self.tr("Label Mapping (Old → New)"))
        mapping_group.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px;
                        margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            """
        )
        mapping_layout = QVBoxLayout()

        self.mapping_table = QTableWidget(0, 2)
        self.mapping_table.setHorizontalHeaderLabels([
            self.tr("Old Label"), self.tr("New Label")
        ])
        self.mapping_table.horizontalHeader().setStretchLastSection(True)
        self.mapping_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch
        )
        self.mapping_table.setMinimumHeight(120)

        # Add default empty row
        self._add_mapping_row()
        self._add_mapping_row()

        mapping_layout.addWidget(self.mapping_table)

        btn_row = QHBoxLayout()
        add_btn = QPushButton(self.tr("+ Add Row"))
        add_btn.clicked.connect(lambda: self._add_mapping_row())
        btn_row.addWidget(add_btn)
        remove_btn = QPushButton(self.tr("- Remove Last"))
        remove_btn.clicked.connect(self._remove_last_row)
        btn_row.addWidget(remove_btn)
        btn_row.addStretch()
        mapping_layout.addLayout(btn_row)

        mapping_group.setLayout(mapping_layout)
        layout.addWidget(mapping_group)

        # Buttons
        button_layout = QHBoxLayout()
        ok_button = QPushButton(self.tr("OK"))
        ok_button.setStyleSheet(get_ok_btn_style())
        cancel_button = QPushButton(self.tr("Cancel"))
        cancel_button.setStyleSheet(get_cancel_btn_style())
        ok_button.clicked.connect(self._on_ok)
        cancel_button.clicked.connect(self.reject)
        button_layout.addStretch()
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        self.setLayout(layout)

    def _toggle_range_mode(self, state):
        is_checked = (state == Qt.CheckState.Checked)
        self.start_spin.setEnabled(not is_checked)
        self.end_spin.setEnabled(not is_checked)
        self.prefix_edit.setEnabled(not is_checked)
        self.suffix_edit.setEnabled(not is_checked)

    def _add_mapping_row(self):
        row = self.mapping_table.rowCount()
        self.mapping_table.insertRow(row)
        self.mapping_table.setItem(row, 0, QTableWidgetItem(""))
        self.mapping_table.setItem(row, 1, QTableWidgetItem(""))

    def _remove_last_row(self):
        if self.mapping_table.rowCount() > 0:
            self.mapping_table.removeRow(self.mapping_table.rowCount() - 1)

    def _get_label_mapping(self):
        mapping = {}
        for row in range(self.mapping_table.rowCount()):
            old_item = self.mapping_table.item(row, 0)
            new_item = self.mapping_table.item(row, 1)
            old_label = old_item.text().strip() if old_item else ""
            new_label = new_item.text().strip() if new_item else ""
            if old_label and new_label:
                mapping[old_label] = new_label
        return mapping

    def _on_ok(self):
        mapping = self._get_label_mapping()
        if not mapping:
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Please add at least one label mapping!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        folder = self.folder_edit.text().strip()
        if not folder or not os.path.isdir(folder):
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Invalid folder path!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        self.accept()

    def get_config(self):
        """Return dialog configuration."""
        folder = self.folder_edit.text().strip()
        use_all = self.all_files_check.isChecked()
        return {
            "_op_type": "replace",
            "folder_path": folder,
            "use_all_files": use_all,
            "start_num": self.start_spin.value(),
            "end_num": self.end_spin.value(),
            "prefix": self.prefix_edit.text(),
            "suffix": self.suffix_edit.text(),
            "label_mapping": self._get_label_mapping(),
        }


class BatchCopyLabelsDialog(QDialog):
    """Dialog for copying specific shape instances from the first image to subsequent images."""

    def __init__(self, parent=None, folder_path="", prefix="", suffix=".json"):
        super().__init__(parent)
        self.folder_path = folder_path
        self.default_prefix = prefix
        self.default_suffix = suffix
        self.available_labels = []
        self.first_file_data = None  # store loaded JSON data
        self.shapes_for_label = []   # shapes (with index) for selected label
        self.setup_ui()

    def setup_ui(self):
        self.setWindowTitle(self.tr("Batch Copy Labels from First Image"))
        self.setStyleSheet(get_msg_box_style())
        self.setMinimumWidth(600)
        layout = QVBoxLayout()
        layout.setSpacing(8)
        layout.setContentsMargins(12, 8, 12, 12)

        # Folder path
        folder_layout = QHBoxLayout()
        folder_layout.addWidget(QLabel(self.tr("Folder:")))
        self.folder_edit = QLineEdit()
        self.folder_edit.setText(self.folder_path)
        self.folder_edit.setPlaceholderText(self.tr("Path to JSON files..."))
        self.folder_edit.setMinimumWidth(300)
        folder_layout.addWidget(self.folder_edit)
        layout.addLayout(folder_layout)

        # File range
        range_group = QGroupBox(self.tr("File Range"))
        range_group.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px;
                        margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            """
        )
        range_layout = QVBoxLayout()

        mode_layout = QHBoxLayout()
        self.all_files_check = QCheckBox(self.tr("Process all files in folder"))
        self.all_files_check.setChecked(True)
        mode_layout.addWidget(self.all_files_check)
        range_layout.addLayout(mode_layout)

        range_input_layout = QHBoxLayout()
        range_input_layout.addWidget(QLabel(self.tr("Start:")))
        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, 99999)
        self.start_spin.setValue(1)
        self.start_spin.setEnabled(False)
        range_input_layout.addWidget(self.start_spin)

        range_input_layout.addWidget(QLabel(self.tr("End:")))
        self.end_spin = QSpinBox()
        self.end_spin.setRange(0, 99999)
        self.end_spin.setValue(20)
        self.end_spin.setEnabled(False)
        range_input_layout.addWidget(self.end_spin)

        range_input_layout.addWidget(QLabel(self.tr("Prefix:")))
        self.prefix_edit = QLineEdit()
        self.prefix_edit.setText(self.default_prefix)
        self.prefix_edit.setEnabled(False)
        self.prefix_edit.setMinimumWidth(120)
        range_input_layout.addWidget(self.prefix_edit)

        range_input_layout.addWidget(QLabel(self.tr("Suffix:")))
        self.suffix_edit = QLineEdit()
        self.suffix_edit.setText(self.default_suffix)
        self.suffix_edit.setEnabled(False)
        self.suffix_edit.setMaximumWidth(80)
        range_input_layout.addWidget(self.suffix_edit)

        range_layout.addLayout(range_input_layout)
        self.all_files_check.stateChanged.connect(self._toggle_range_mode)
        range_group.setLayout(range_layout)
        layout.addWidget(range_group)

        # Label and Shape selection (combined)
        self._init_label_group(layout)

        # Options
        options_group = QGroupBox(self.tr("Options"))
        options_group.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px;
                        margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            """
        )
        options_layout = QVBoxLayout()
        self.skip_first_check = QCheckBox(self.tr("Skip first file (already has labels)"))
        self.skip_first_check.setChecked(True)
        options_layout.addWidget(self.skip_first_check)
        self.skip_existing_check = QCheckBox(self.tr("Skip files that already have this label"))
        self.skip_existing_check.setChecked(True)
        options_layout.addWidget(self.skip_existing_check)
        options_group.setLayout(options_layout)
        layout.addWidget(options_group)

        # Buttons
        button_layout = QHBoxLayout()
        ok_button = QPushButton(self.tr("OK"))
        ok_button.setStyleSheet(get_ok_btn_style())
        cancel_button = QPushButton(self.tr("Cancel"))
        cancel_button.setStyleSheet(get_cancel_btn_style())
        ok_button.clicked.connect(self._on_ok)
        cancel_button.clicked.connect(self.reject)
        button_layout.addStretch()
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        self.setLayout(layout)

    def _toggle_range_mode(self, state):
        is_checked = (state == Qt.CheckState.Checked)
        self.start_spin.setEnabled(not is_checked)
        self.end_spin.setEnabled(not is_checked)
        self.prefix_edit.setEnabled(not is_checked)
        self.suffix_edit.setEnabled(not is_checked)

    def _init_label_group(self, layout):
        """Create the combined label/shape selection area with load button."""
        # Source file info + load button
        source_layout = QHBoxLayout()
        self.source_label = QLabel(self.tr("Source: not loaded"))
        self.source_label.setStyleSheet("color: #888; font-size: 11px;")
        source_layout.addWidget(self.source_label)
        source_layout.addStretch()
        self.load_btn = QPushButton(self.tr("Load from First File"))
        self.load_btn.clicked.connect(self._load_labels)
        source_layout.addWidget(self.load_btn)
        layout.addLayout(source_layout)

        # Label combo
        label_row = QHBoxLayout()
        label_row.addWidget(QLabel(self.tr("Label:")))
        self.label_combo = QComboBox()
        self.label_combo.setMinimumHeight(30)
        self.label_combo.setPlaceholderText(self.tr("(click Load first)"))
        self.label_combo.setEnabled(False)
        self.label_combo.currentTextChanged.connect(self._on_label_changed)
        label_row.addWidget(self.label_combo)
        layout.addLayout(label_row)

        # Shape list
        self.shape_list = QListWidget()
        self.shape_list.setMinimumHeight(120)
        self.shape_list.setMaximumHeight(200)
        self.shape_list.setEnabled(False)
        layout.addWidget(self.shape_list)

        # Shape buttons
        shape_btn_layout = QHBoxLayout()
        self.select_all_btn = QPushButton(self.tr("Select All"))
        self.select_all_btn.clicked.connect(lambda: self._set_all_shapes(True))
        self.select_all_btn.setEnabled(False)
        shape_btn_layout.addWidget(self.select_all_btn)
        self.deselect_all_btn = QPushButton(self.tr("Deselect All"))
        self.deselect_all_btn.clicked.connect(lambda: self._set_all_shapes(False))
        self.deselect_all_btn.setEnabled(False)
        shape_btn_layout.addWidget(self.deselect_all_btn)
        shape_btn_layout.addStretch()
        self.shape_info = QLabel(self.tr("No shapes loaded"))
        self.shape_info.setStyleSheet("color: #888; font-size: 11px;")
        shape_btn_layout.addWidget(self.shape_info)
        layout.addLayout(shape_btn_layout)

    def _format_points_summary(self, points, shape_type):
        """Create a short summary of shape points for display."""
        if not points:
            return ""
        if shape_type == "rectangle" and len(points) >= 1:
            return f"({points[0][0]:.0f}, {points[0][1]:.0f})"
        elif shape_type == "circle" and len(points) >= 1:
            return f"center=({points[0][0]:.0f}, {points[0][1]:.0f})"
        elif shape_type == "point" and len(points) >= 1:
            return f"({points[0][0]:.0f}, {points[0][1]:.0f})"
        elif len(points) >= 1:
            return f"({points[0][0]:.0f}, {points[0][1]:.0f})"
        return ""

    def _load_labels(self):
        """Load labels from the first file in the folder."""
        folder = self.folder_edit.text().strip()
        if not folder or not os.path.isdir(folder):
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Invalid folder path!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        use_all = self.all_files_check.isChecked()
        suffix = self.suffix_edit.text() if not use_all else ".json"
        prefix = self.prefix_edit.text() if not use_all else ""

        first_file = None
        if use_all:
            json_files = sorted([
                f for f in os.listdir(folder)
                if f.endswith(".json")
            ])
            if json_files:
                first_file = os.path.join(folder, json_files[0])
        else:
            if prefix:
                for i in range(self.start_spin.value(), self.end_spin.value() + 1):
                    filename = f"{prefix}{i:05d}{suffix}"
                    path = os.path.join(folder, filename)
                    if os.path.exists(path):
                        first_file = path
                        break
            else:
                # No prefix: scan json files sorted and take first in range
                import re
                all_json = sorted([
                    os.path.join(folder, f)
                    for f in os.listdir(folder)
                    if f.endswith(".json")
                ])
                for f in all_json:
                    name_no_ext = os.path.splitext(os.path.basename(f))[0]
                    parts = re.split(r'[_\-]', name_no_ext)
                    last_part = parts[-1]
                    if last_part.isdigit():
                        num = int(last_part)
                        if self.start_spin.value() <= num <= self.end_spin.value():
                            first_file = f
                            break
                # if no match by number, fallback to file index
                if not first_file and all_json:
                    start_idx = max(0, self.start_spin.value() - 1)
                    if start_idx < len(all_json):
                        first_file = all_json[start_idx]

        if not first_file or not os.path.exists(first_file):
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("No JSON files found!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        try:
            with open(first_file, "r", encoding="utf-8") as f:
                self.first_file_data = json.load(f)

            labels = set()
            for shape in self.first_file_data.get("shapes", []):
                label = shape.get("label", "")
                if label:
                    labels.add(label)

            if not labels:
                from anylabeling.views.labeling.widgets.popup import Popup
                popup = Popup(
                    self.tr("No labels found in the first file!"),
                    self,
                    icon=new_icon_path("warning", "svg"),
                )
                popup.show_popup(self, position="center")
                return

            self.available_labels = sorted(labels)
            self.label_combo.clear()
            self.label_combo.addItems(self.available_labels)
            self.label_combo.setEnabled(True)
            self.source_label.setText(
                self.tr(f"Source: {os.path.basename(first_file)}")
            )
            self.source_label.setStyleSheet("color: #4CAF50; font-size: 11px;")

        except Exception as e:
            logger.error(f"Failed to read JSON file: {e}")
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr(f"Failed to read file: {e}"),
                self,
                icon=new_icon_path("error", "svg"),
            )
            popup.show_popup(self, position="center")

    def _on_label_changed(self, label):
        """When label selection changes, show individual shapes."""
        self.shape_list.clear()
        self.shapes_for_label = []

        if not self.first_file_data or not label:
            self.select_all_btn.setEnabled(False)
            self.deselect_all_btn.setEnabled(False)
            self.shape_info.setText(self.tr("No shapes loaded"))
            self.shape_info.setStyleSheet("color: #888; font-size: 11px;")
            return

        shapes = self.first_file_data.get("shapes", [])
        for idx, shape in enumerate(shapes):
            if shape.get("label") == label:
                self.shapes_for_label.append((idx, shape))

        if not self.shapes_for_label:
            self.shape_info.setText(self.tr("No shapes found for this label"))
            self.shape_info.setStyleSheet("color: #888; font-size: 11px;")
            self.select_all_btn.setEnabled(False)
            self.deselect_all_btn.setEnabled(False)
            return

        for orig_idx, shape in self.shapes_for_label:
            shape_type = shape.get("shape_type", "unknown")
            summary = self._format_points_summary(shape.get("points", []), shape_type)
            display_text = f"#{orig_idx} [{shape_type}] {summary}"
            item = QListWidgetItem(display_text)
            item.setCheckState(Qt.CheckState.Checked)
            item.setData(Qt.ItemDataRole.UserRole, orig_idx)  # store original index
            self.shape_list.addItem(item)

        self.shape_list.setEnabled(True)
        self.select_all_btn.setEnabled(True)
        self.deselect_all_btn.setEnabled(True)
        self.shape_info.setText(
            self.tr(f"Found {len(self.shapes_for_label)} shapes for '{label}'")
        )
        self.shape_info.setStyleSheet("color: #4CAF50; font-size: 11px;")

    def _set_all_shapes(self, checked):
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for i in range(self.shape_list.count()):
            self.shape_list.item(i).setCheckState(state)

    def _on_ok(self):
        folder = self.folder_edit.text().strip()
        if not folder or not os.path.isdir(folder):
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Invalid folder path!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        if not self.available_labels:
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Please load labels from first file first!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        if self.label_combo.currentText() not in self.available_labels:
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Please select a label to copy!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        # Check that at least one shape is selected
        has_selected = any(
            self.shape_list.item(i).checkState() == Qt.CheckState.Checked
            for i in range(self.shape_list.count())
        )
        if not has_selected:
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Please select at least one shape to copy!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        self.accept()

    def get_config(self):
        """Return dialog configuration with selected shape indices."""
        folder = self.folder_edit.text().strip()
        use_all = self.all_files_check.isChecked()
        selected_indices = []
        selected_shapes = []
        for i in range(self.shape_list.count()):
            if self.shape_list.item(i).checkState() == Qt.CheckState.Checked:
                orig_idx = self.shape_list.item(i).data(Qt.ItemDataRole.UserRole)
                selected_indices.append(orig_idx)
                # Find the shape data
                for idx, shape in self.shapes_for_label:
                    if idx == orig_idx:
                        selected_shapes.append(shape)
                        break

        return {
            "_op_type": "copy",
            "folder_path": folder,
            "use_all_files": use_all,
            "start_num": self.start_spin.value(),
            "end_num": self.end_spin.value(),
            "prefix": self.prefix_edit.text(),
            "suffix": self.suffix_edit.text(),
            "target_label": self.label_combo.currentText(),
            "selected_indices": selected_indices,
            "selected_shapes": selected_shapes,
            "skip_first": self.skip_first_check.isChecked(),
            "skip_existing": self.skip_existing_check.isChecked(),
        }


class BatchDeleteLabelsDialog(QDialog):
    """Dialog for batch deleting labels from annotation files."""

    def __init__(self, parent=None, folder_path="", prefix="", suffix=".json"):
        super().__init__(parent)
        self.folder_path = folder_path
        self.default_prefix = prefix
        self.default_suffix = suffix
        self.all_labels = []
        self.setup_ui()

    def setup_ui(self):
        self.setWindowTitle(self.tr("Batch Delete Labels"))
        self.setStyleSheet(get_msg_box_style())
        self.setMinimumWidth(520)
        layout = QVBoxLayout()
        layout.setSpacing(8)
        layout.setContentsMargins(12, 8, 12, 12)

        # Folder path
        folder_layout = QHBoxLayout()
        folder_layout.addWidget(QLabel(self.tr("Folder:")))
        self.folder_edit = QLineEdit()
        self.folder_edit.setText(self.folder_path)
        self.folder_edit.setPlaceholderText(self.tr("Path to JSON files..."))
        self.folder_edit.setMinimumWidth(300)
        folder_layout.addWidget(self.folder_edit)
        layout.addLayout(folder_layout)

        # File range
        range_group = QGroupBox(self.tr("File Range"))
        range_group.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px;
                        margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            """
        )
        range_layout = QVBoxLayout()

        mode_layout = QHBoxLayout()
        self.all_files_check = QCheckBox(self.tr("Process all files in folder"))
        self.all_files_check.setChecked(True)
        mode_layout.addWidget(self.all_files_check)
        range_layout.addLayout(mode_layout)

        range_input_layout = QHBoxLayout()
        range_input_layout.addWidget(QLabel(self.tr("Start:")))
        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, 99999)
        self.start_spin.setValue(1)
        self.start_spin.setEnabled(False)
        range_input_layout.addWidget(self.start_spin)

        range_input_layout.addWidget(QLabel(self.tr("End:")))
        self.end_spin = QSpinBox()
        self.end_spin.setRange(0, 99999)
        self.end_spin.setValue(20)
        self.end_spin.setEnabled(False)
        range_input_layout.addWidget(self.end_spin)

        range_input_layout.addWidget(QLabel(self.tr("Prefix:")))
        self.prefix_edit = QLineEdit()
        self.prefix_edit.setText(self.default_prefix)
        self.prefix_edit.setEnabled(False)
        self.prefix_edit.setMinimumWidth(120)
        range_input_layout.addWidget(self.prefix_edit)

        range_input_layout.addWidget(QLabel(self.tr("Suffix:")))
        self.suffix_edit = QLineEdit()
        self.suffix_edit.setText(self.default_suffix)
        self.suffix_edit.setEnabled(False)
        self.suffix_edit.setMaximumWidth(80)
        range_input_layout.addWidget(self.suffix_edit)

        range_layout.addLayout(range_input_layout)
        self.all_files_check.stateChanged.connect(self._toggle_range_mode)
        range_group.setLayout(range_layout)
        layout.addWidget(range_group)

        # Scan labels button
        scan_layout = QHBoxLayout()
        self.scan_btn = QPushButton(self.tr("Scan All Labels"))
        self.scan_btn.clicked.connect(self._scan_labels)
        scan_layout.addWidget(self.scan_btn)

        self.select_all_btn = QPushButton(self.tr("Select All"))
        self.select_all_btn.clicked.connect(self._select_all)
        self.select_all_btn.setEnabled(False)
        scan_layout.addWidget(self.select_all_btn)

        self.deselect_all_btn = QPushButton(self.tr("Deselect All"))
        self.deselect_all_btn.clicked.connect(self._deselect_all)
        self.deselect_all_btn.setEnabled(False)
        scan_layout.addWidget(self.deselect_all_btn)

        scan_layout.addStretch()
        layout.addLayout(scan_layout)

        # Label list
        list_group = QGroupBox(self.tr("Select Labels to Delete"))
        list_group.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px;
                        margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            """
        )
        list_layout = QVBoxLayout()

        self.label_list = QListWidget()
        self.label_list.setMinimumHeight(150)
        list_layout.addWidget(self.label_list)

        self.scan_info = QLabel(self.tr("Click 'Scan All Labels' to find labels in JSON files"))
        self.scan_info.setStyleSheet("color: #888; font-size: 11px;")
        list_layout.addWidget(self.scan_info)

        list_group.setLayout(list_layout)
        layout.addWidget(list_group)

        # Buttons
        button_layout = QHBoxLayout()
        ok_button = QPushButton(self.tr("OK"))
        ok_button.setStyleSheet(get_ok_btn_style())
        cancel_button = QPushButton(self.tr("Cancel"))
        cancel_button.setStyleSheet(get_cancel_btn_style())
        ok_button.clicked.connect(self._on_ok)
        cancel_button.clicked.connect(self.reject)
        button_layout.addStretch()
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        self.setLayout(layout)

    def _toggle_range_mode(self, state):
        is_checked = (state == Qt.CheckState.Checked)
        self.start_spin.setEnabled(not is_checked)
        self.end_spin.setEnabled(not is_checked)
        self.prefix_edit.setEnabled(not is_checked)
        self.suffix_edit.setEnabled(not is_checked)

    def _scan_labels(self):
        """Scan all JSON files in the folder to collect all unique labels."""
        folder = self.folder_edit.text().strip()
        if not folder or not os.path.isdir(folder):
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Invalid folder path!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        # Collect files to scan
        use_all = self.all_files_check.isChecked()
        target_files = []
        if use_all:
            target_files = sorted([
                os.path.join(folder, f)
                for f in os.listdir(folder)
                if f.endswith(".json")
            ])
        else:
            prefix = self.prefix_edit.text()
            suffix = self.suffix_edit.text()
            for i in range(self.start_spin.value(), self.end_spin.value() + 1):
                filename = f"{prefix}{i:05d}{suffix}"
                filepath = os.path.join(folder, filename)
                if os.path.exists(filepath):
                    target_files.append(filepath)

        if not target_files:
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("No JSON files found!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        # Show scanning progress
        progress = QProgressDialog(
            self.tr("Scanning labels..."),
            None,  # No cancel
            0,
            len(target_files),
            self,
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setWindowTitle(self.tr("Scanning"))
        progress.show()
        QApplication.processEvents()

        # Collect all unique labels
        labels = set()
        for idx, filepath in enumerate(target_files):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for shape in data.get("shapes", []):
                    label = shape.get("label", "")
                    if label:
                        labels.add(label)
            except Exception:
                pass
            progress.setValue(idx + 1)

        progress.close()

        self.all_labels = sorted(labels)
        self.label_list.clear()

        if not self.all_labels:
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("No labels found in the scanned files!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        for label in self.all_labels:
            item = QListWidgetItem(label)
            item.setCheckState(Qt.CheckState.Unchecked)
            self.label_list.addItem(item)

        self.select_all_btn.setEnabled(True)
        self.deselect_all_btn.setEnabled(True)
        self.scan_info.setText(
            self.tr(f"Found {len(self.all_labels)} unique labels across {len(target_files)} files. Check labels to delete.")
        )
        self.scan_info.setStyleSheet("color: #4CAF50; font-size: 11px;")

    def _select_all(self):
        for i in range(self.label_list.count()):
            self.label_list.item(i).setCheckState(Qt.CheckState.Checked)

    def _deselect_all(self):
        for i in range(self.label_list.count()):
            self.label_list.item(i).setCheckState(Qt.CheckState.Unchecked)

    def _on_ok(self):
        folder = self.folder_edit.text().strip()
        if not folder or not os.path.isdir(folder):
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Invalid folder path!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        selected = [self.label_list.item(i).text()
                    for i in range(self.label_list.count())
                    if self.label_list.item(i).checkState() == Qt.CheckState.Checked]
        if not selected:
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Please select at least one label to delete!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return

        self.accept()

    def get_config(self):
        """Return dialog configuration."""
        folder = self.folder_edit.text().strip()
        use_all = self.all_files_check.isChecked()
        selected = [self.label_list.item(i).text()
                    for i in range(self.label_list.count())
                    if self.label_list.item(i).checkState() == Qt.CheckState.Checked]
        return {
            "_op_type": "delete",
            "folder_path": folder,
            "use_all_files": use_all,
            "start_num": self.start_spin.value(),
            "end_num": self.end_spin.value(),
            "prefix": self.prefix_edit.text(),
            "suffix": self.suffix_edit.text(),
            "target_labels": selected,
        }


class BatchInferenceDialog(QDialog):
    """Dialog for batch model inference with class filtering."""

    def __init__(self, parent=None, folder_path="", prefix="", suffix=".json",
                 model_classes=None):
        super().__init__(parent)
        self.folder_path = folder_path
        self.default_prefix = prefix
        self.default_suffix = suffix
        self.model_classes = model_classes or []
        self.setup_ui()

    def setup_ui(self):
        self.setWindowTitle(self.tr("Batch Inference"))
        self.setStyleSheet(get_msg_box_style())
        self.setMinimumWidth(520)
        layout = QVBoxLayout()
        layout.setSpacing(8)
        layout.setContentsMargins(12, 8, 12, 12)

        # Folder path
        folder_layout = QHBoxLayout()
        folder_layout.addWidget(QLabel(self.tr("Folder:")))
        self.folder_edit = QLineEdit()
        self.folder_edit.setText(self.folder_path)
        self.folder_edit.setPlaceholderText(self.tr("Path to image/JSON files..."))
        self.folder_edit.setMinimumWidth(300)
        folder_layout.addWidget(self.folder_edit)
        layout.addLayout(folder_layout)

        # File range
        range_group = QGroupBox(self.tr("File Range"))
        range_group.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px;
                        margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            """
        )
        range_layout = QVBoxLayout()

        mode_layout = QHBoxLayout()
        self.all_files_check = QCheckBox(self.tr("Process all images in folder"))
        self.all_files_check.setChecked(True)
        mode_layout.addWidget(self.all_files_check)
        range_layout.addLayout(mode_layout)

        range_input_layout = QHBoxLayout()
        range_input_layout.addWidget(QLabel(self.tr("Start:")))
        self.start_spin = QSpinBox()
        self.start_spin.setRange(0, 99999)
        self.start_spin.setValue(1)
        self.start_spin.setEnabled(False)
        range_input_layout.addWidget(self.start_spin)

        range_input_layout.addWidget(QLabel(self.tr("End:")))
        self.end_spin = QSpinBox()
        self.end_spin.setRange(0, 99999)
        self.end_spin.setValue(20)
        self.end_spin.setEnabled(False)
        range_input_layout.addWidget(self.end_spin)

        range_input_layout.addWidget(QLabel(self.tr("Prefix:")))
        self.prefix_edit = QLineEdit()
        self.prefix_edit.setText(self.default_prefix)
        self.prefix_edit.setEnabled(False)
        self.prefix_edit.setMinimumWidth(120)
        range_input_layout.addWidget(self.prefix_edit)

        range_input_layout.addWidget(QLabel(self.tr("Suffix:")))
        self.suffix_edit = QLineEdit()
        self.suffix_edit.setText(self.default_suffix)
        self.suffix_edit.setEnabled(False)
        self.suffix_edit.setMaximumWidth(80)
        range_input_layout.addWidget(self.suffix_edit)

        range_layout.addLayout(range_input_layout)
        self.all_files_check.stateChanged.connect(self._toggle_range_mode)
        range_group.setLayout(range_layout)
        layout.addWidget(range_group)

        # Class filter
        class_group = QGroupBox(self.tr("Class Filter"))
        class_group.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px;
                        margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            """
        )
        class_layout = QVBoxLayout()

        self.show_all_check = QCheckBox(
            self.tr("Include all classes") if not self.model_classes
            else self.tr(f"Include all classes ({len(self.model_classes)} classes)")
        )
        self.show_all_check.setChecked(True)
        self.show_all_check.stateChanged.connect(self._toggle_class_filter)
        class_layout.addWidget(self.show_all_check)

        self.class_list = QListWidget()
        self.class_list.setMinimumHeight(120)
        self.class_list.setMaximumHeight(200)
        self.class_list.setEnabled(False)
        if self.model_classes:
            for cls_name in self.model_classes:
                item = QListWidgetItem(cls_name)
                item.setCheckState(Qt.CheckState.Checked)
                self.class_list.addItem(item)
        class_layout.addWidget(self.class_list)

        cls_btn_layout = QHBoxLayout()
        cls_select_all = QPushButton(self.tr("Select All"))
        cls_select_all.clicked.connect(lambda: self._set_classes_state(Qt.CheckState.Checked))
        cls_btn_layout.addWidget(cls_select_all)
        cls_deselect_all = QPushButton(self.tr("Deselect All"))
        cls_deselect_all.clicked.connect(lambda: self._set_classes_state(Qt.CheckState.Unchecked))
        cls_btn_layout.addWidget(cls_deselect_all)
        cls_btn_layout.addStretch()
        class_layout.addLayout(cls_btn_layout)

        class_group.setLayout(class_layout)
        layout.addWidget(class_group)

        # Info
        self.info_label = QLabel(
            self.tr(f"Model: {len(self.model_classes)} classes")
            if self.model_classes
            else self.tr("No model loaded or no class info available")
        )
        self.info_label.setStyleSheet("color: #4CAF50; font-size: 11px;")
        layout.addWidget(self.info_label)

        # Options
        options_group = QGroupBox(self.tr("Options"))
        options_group.setStyleSheet(
            """
            QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 5px;
                        margin-top: 8px; padding-top: 8px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            """
        )
        options_layout = QVBoxLayout()
        self.append_check = QCheckBox(
            self.tr("Append to existing annotations (keep original labels)")
        )
        self.append_check.setChecked(True)
        options_layout.addWidget(self.append_check)
        self.only_no_label_check = QCheckBox(
            self.tr("Only process images without existing annotations")
        )
        self.only_no_label_check.setChecked(False)
        options_layout.addWidget(self.only_no_label_check)
        options_group.setLayout(options_layout)
        layout.addWidget(options_group)

        # Buttons
        button_layout = QHBoxLayout()
        ok_button = QPushButton(self.tr("OK"))
        ok_button.setStyleSheet(get_ok_btn_style())
        cancel_button = QPushButton(self.tr("Cancel"))
        cancel_button.setStyleSheet(get_cancel_btn_style())
        ok_button.clicked.connect(self._on_ok)
        cancel_button.clicked.connect(self.reject)
        button_layout.addStretch()
        button_layout.addWidget(ok_button)
        button_layout.addWidget(cancel_button)
        layout.addLayout(button_layout)

        self.setLayout(layout)

    def _toggle_range_mode(self, state):
        is_checked = (state == Qt.CheckState.Checked)
        self.start_spin.setEnabled(not is_checked)
        self.end_spin.setEnabled(not is_checked)
        self.prefix_edit.setEnabled(not is_checked)
        self.suffix_edit.setEnabled(not is_checked)

    def _toggle_class_filter(self, state):
        is_all = (state == Qt.CheckState.Checked)
        self.class_list.setEnabled(not is_all)

    def _set_classes_state(self, state):
        for i in range(self.class_list.count()):
            self.class_list.item(i).setCheckState(state)

    def _on_ok(self):
        folder = self.folder_edit.text().strip()
        if not folder or not os.path.isdir(folder):
            from anylabeling.views.labeling.widgets.popup import Popup
            popup = Popup(
                self.tr("Invalid folder path!"),
                self,
                icon=new_icon_path("warning", "svg"),
            )
            popup.show_popup(self, position="center")
            return
        self.accept()

    def get_config(self):
        """Return dialog configuration."""
        folder = self.folder_edit.text().strip()
        use_all = self.all_files_check.isChecked()
        include_all = self.show_all_check.isChecked()
        selected_classes = None
        if not include_all and self.model_classes:
            selected_classes = [
                self.class_list.item(i).text()
                for i in range(self.class_list.count())
                if self.class_list.item(i).checkState() == Qt.CheckState.Checked
            ]
        return {
            "folder_path": folder,
            "use_all_files": use_all,
            "start_num": self.start_spin.value(),
            "end_num": self.end_spin.value(),
            "prefix": self.prefix_edit.text(),
            "suffix": self.suffix_edit.text(),
            "include_all_classes": include_all,
            "selected_classes": selected_classes,
            "append_mode": self.append_check.isChecked(),
            "only_no_label": self.only_no_label_check.isChecked(),
        }
