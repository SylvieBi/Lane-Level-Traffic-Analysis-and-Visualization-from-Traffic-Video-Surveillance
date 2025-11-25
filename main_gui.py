#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PyQt5 GUI for YOLOv5 + DeepSORT
Provides video selection, detector control, lane visualization (polygons first),
trajectory overlays, and data export. Designed for intersection analysis.
"""

import sys
import os
import json
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QProgressBar,
                             QFileDialog, QTextEdit, QComboBox, QSlider, QGroupBox,
                             QSpinBox, QDoubleSpinBox, QCheckBox, QMessageBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont, QFontInfo
import threading
import time
from datetime import datetime

# import detector
from AIDetector_pytorch import Detector
from traffic_analyzer import VehicleTrajectoryAnalyzer, LaneVisualization, trajectory_analyzer


class DetectionThread(QThread):
    """Background detection thread
    Runs YOLOv5 + DeepSORT on video frames, draws lane/trajectory overlays
    via the main window's visualizer, emits progress/frame/status signals,
    and writes an annotated output video file.
    """
    progress_update = pyqtSignal(int)
    frame_update = pyqtSignal(np.ndarray)
    status_update = pyqtSignal(str)
    detection_complete = pyqtSignal()
    
    def __init__(self, detector, video_path, output_path, conf_threshold=0.5):
        super().__init__()
        self.detector = detector
        self.video_path = video_path
        self.output_path = output_path
        self.conf_threshold = conf_threshold
        self.is_running = True
        
    def run(self):
        """Main processing loop: read frames, run detector, overlay lanes/trajectories,
        emit GUI signals, and write the output video."""
        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                self.status_update.emit("Cannot open video file")
                return
                
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            self.status_update.emit(f"Video info: {width}x{height}, {fps}fps, {total_frames} frames")
            try:
                from PyQt5.QtWidgets import QApplication
                for widget in QApplication.instance().allWidgets():
                    if hasattr(widget, 'lane_visualizer') and widget.lane_visualizer and hasattr(widget.lane_visualizer, 'analyzer'):
                        widget.lane_visualizer.analyzer.video_width = width
                        widget.lane_visualizer.analyzer.video_height = height
                        if fps > 0:
                            widget.lane_visualizer.analyzer.frame_rate = fps
                        break
            except Exception:
                pass
            
            if fps <= 0:
                fps = 25
            output_path = self.output_path
            ext = os.path.splitext(output_path)[1].lower()
            codecs = [('mp4v', '.mp4'), ('avc1', '.mp4'), ('XVID', '.avi'), ('MJPG', '.avi')]
            out = None
            for codec, new_ext in codecs:
                candidate_path = output_path
                if ext != new_ext:
                    candidate_path = os.path.splitext(output_path)[0] + new_ext
                fourcc = cv2.VideoWriter_fourcc(*codec)
                tmp = cv2.VideoWriter(candidate_path, fourcc, fps, (width, height))
                if tmp.isOpened():
                    out = tmp
                    output_path = candidate_path
                    break
            if out is None:
                self.status_update.emit("cannot create file")
                cap.release()
                return
            self.output_path = output_path
            try:
                from PyQt5.QtWidgets import QApplication
                for widget in QApplication.instance().allWidgets():
                    if hasattr(widget, 'output_video_path'):
                        setattr(widget, 'output_video_path', output_path)
                        break
            except Exception:
                pass
            self.status_update.emit(f"output: {os.path.abspath(output_path)}")
            
            frame_count = 0
            
            while self.is_running and frame_count < total_frames:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # update confidence threshold
                self.detector.threshold = self.conf_threshold
                
                # detect
                result = self.detector.feedCap(frame)
                result_frame = result['frame']
                
                # get main window instance to access lane visualizer
                from PyQt5.QtWidgets import QApplication
                main_window = None
                for widget in QApplication.instance().allWidgets():
                    if hasattr(widget, 'lane_visualizer'):
                        main_window = widget
                        break
                
                if main_window and main_window.lane_visualizer and hasattr(main_window.lane_visualizer, 'analyzer'):
                    analyzer = main_window.lane_visualizer.analyzer
                    result_frame = main_window.lane_visualizer.draw_lane_boundaries(result_frame.copy())
                    if hasattr(main_window, 'show_track_check') and main_window.show_track_check.isChecked():
                        result_frame = main_window.lane_visualizer.draw_vehicle_trajectories(result_frame)
                
                # write in output video
                out.write(result_frame)
                
                # send frame update signal
                self.frame_update.emit(result_frame)
                
                # update 
                progress = int((frame_count / total_frames) * 100)
                self.progress_update.emit(progress)
                
                frame_count += 1
                
                # control processing speed
                time.sleep(0.001)
            
            cap.release()
            out.release()
            
            if self.is_running:
                self.progress_update.emit(100)
                self.status_update.emit(f"successfully detected! output file: {os.path.abspath(self.output_path)}")
                self.detection_complete.emit()
            else:
                self.status_update.emit("detection stopped")
                
        except Exception as e:
            self.status_update.emit(f"wrong detection {str(e)}")
    
    def stop(self):
        """Request the thread to stop gracefully."""
        self.is_running = False


class YOLOv5DeepSORTGUI(QMainWindow):
    """Main application window
    Hosts controls for detection, visualization, analysis, and export.
    Integrates a shared `VehicleTrajectoryAnalyzer` for consistent data.
    """
    def __init__(self):
        super().__init__()
        self.detector = None
        self.detection_thread = None
        self.current_video_path = ""
        self.output_video_path = ""
        self.analysis_results = {}
        self.init_ui()
        self.init_detector()
        # use shared analyzer
        if self.detector and hasattr(self.detector, 'trajectory_analyzer'):
            self.trajectory_analyzer = self.detector.trajectory_analyzer
            self.lane_visualizer = LaneVisualization(self.trajectory_analyzer)
        else:
            self.trajectory_analyzer = None
            self.lane_visualizer = None
        
    def init_ui(self):
        """Initialize UI layout: control panel, display area, and stylesheet."""
        self.setWindowTitle('YOLOv5 + DeepSORT 目标检测与跟踪系统')
        self.setGeometry(100, 100, 1200, 800)
        
        
        font = QFont()

        font.setFamily('Microsoft YaHei')
        font.setPointSize(10)
        
        if QFontInfo(font).family() != 'Microsoft YaHei':
            font_families = ['SimSun', 'SimHei', 'NSimSun', 'Arial Unicode MS', 'Segoe UI']
            for family in font_families:
                test_font = QFont(family)
                if QFontInfo(test_font).family() == family:
                    font = test_font
                    font.setPointSize(10)
                    break
        
        self.setFont(font)

        QApplication.instance().setFont(font)
        
        # create central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # main layout
        main_layout = QHBoxLayout(central_widget)
        
        # lefte panel
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel, 1)
        
        # right display area
        display_area = self.create_display_area()
        main_layout.addWidget(display_area, 2)
        
        # set format
        self.setStyleSheet(self.get_stylesheet())
        
    def create_control_panel(self):
        """Build the left-side control panel with file/model selection,
        detection parameters, visualization toggles, and actions."""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # select file
        file_group = QGroupBox("select file")
        file_layout = QVBoxLayout(file_group)
        
        self.video_path_label = QLabel("video file: have not chosen")
        self.video_path_label.setWordWrap(True)
        file_layout.addWidget(self.video_path_label)
        
        select_video_btn = QPushButton("select video file")
        select_video_btn.clicked.connect(self.select_video)
        file_layout.addWidget(select_video_btn)
        
        layout.addWidget(file_group)
        
        # model selection
        model_group = QGroupBox("model selection")
        model_layout = QVBoxLayout(model_group)
        
        self.model_combo = QComboBox()
        self.model_combo.addItems(['yolov5s', 'yolov5m', 'yolov5l', 'yolov5x'])
        model_layout.addWidget(self.model_combo)
        
        layout.addWidget(model_group)
        
        # parameter settings
        param_group = QGroupBox("parameters")
        param_layout = QVBoxLayout(param_group)
        
        # threshold setting
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("threshold: "))
        self.conf_spinbox = QDoubleSpinBox()
        self.conf_spinbox.setRange(0.1, 0.9)
        self.conf_spinbox.setSingleStep(0.1)
        self.conf_spinbox.setValue(0.5)
        conf_layout.addWidget(self.conf_spinbox)
        param_layout.addLayout(conf_layout)
        
        # display options
        self.show_bbox_check = QCheckBox("display bounding box")
        self.show_bbox_check.setChecked(True)
        param_layout.addWidget(self.show_bbox_check)
        
        self.show_label_check = QCheckBox("display labels")
        self.show_label_check.setChecked(True)
        param_layout.addWidget(self.show_label_check)
        
        self.show_track_check = QCheckBox("display trajectories")
        self.show_track_check.setChecked(True)
        param_layout.addWidget(self.show_track_check)
        
        # laneID
        self.show_lane_number_check = QCheckBox("display lane id")
        self.show_lane_number_check.setChecked(True)
        param_layout.addWidget(self.show_lane_number_check)
        
        layout.addWidget(param_group)
        
        # Control options
        control_group = QGroupBox("Control")
        control_layout = QVBoxLayout(control_group)
        
        self.start_btn = QPushButton("Start detection")
        self.start_btn.clicked.connect(self.start_detection)
        control_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("Stop detection")
        self.stop_btn.clicked.connect(self.stop_detection)
        self.stop_btn.setEnabled(False)
        control_layout.addWidget(self.stop_btn)
        
        self.preview_btn = QPushButton("Preview Raw Video")
        self.preview_btn.clicked.connect(self.preview_video)
        control_layout.addWidget(self.preview_btn)
        
        # Analyze function button
        self.analysis_btn = QPushButton("Trajectory Analysis")
        self.analysis_btn.clicked.connect(self.show_trajectory_analysis)
        control_layout.addWidget(self.analysis_btn)
        
        # lane boundary tool
        self.lane_boundary_btn = QPushButton("draw lane boundaries")
        self.lane_boundary_btn.clicked.connect(self.open_lane_boundary_tool)
        self.lane_boundary_btn.setToolTip("open lane boundaries marking tools, set lane markings by hand")
        control_layout.addWidget(self.lane_boundary_btn)
        
        self.export_btn = QPushButton("export data")
        self.export_btn.clicked.connect(self.export_analysis_data)
        control_layout.addWidget(self.export_btn)
        
        layout.addWidget(control_group)
        
        # process
        self.progress_bar = QProgressBar()
        layout.addWidget(self.progress_bar)
        
        layout.addStretch()
        return panel
        
    def create_display_area(self):
        """Build the right-side display area: video view, status log,
        and analysis summary panel."""
        area = QWidget()
        layout = QVBoxLayout(area)
        
        # display labels in video
        self.video_label = QLabel()
        self.video_label.setMinimumSize(800, 600)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("""
            QLabel {
                border: 2px dashed #ccc;
                background-color: #f5f5f5;
                color: #666;
                font-size: 16px;
            }
        """)
        self.video_label.setText("Select video to detect")
        
        layout.addWidget(self.video_label)
        
        # setting info sections
        self.status_text = QTextEdit()
        self.status_text.setMaximumHeight(150)
        self.status_text.setReadOnly(True)
        layout.addWidget(self.status_text)
        
        # analysis results displaying sections
        self.analysis_text = QTextEdit()
        self.analysis_text.setMaximumHeight(200)
        self.analysis_text.setReadOnly(True)
        self.analysis_text.setPlaceholderText("trajectory analysis and lane statistics will display here")
        layout.addWidget(self.analysis_text)
        
        return area
        
    def get_stylesheet(self):
        """Return application stylesheet for consistent UI appearance."""
        return """
        QMainWindow {
            background-color: #f0f0f0;
        }
        
        QGroupBox {
            font-weight: bold;
            border: 2px solid #ccc;
            border-radius: 5px;
            margin-top: 10px;
            padding-top: 10px;
        }
        
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 10px;
            padding: 0 5px 0 5px;
        }
        
        QPushButton {
            background-color: #4CAF50;
            color: white;
            border: none;
            padding: 8px 16px;
            border-radius: 4px;
            font-weight: bold;
        }
        
        QPushButton:hover {
            background-color: #45a049;
        }
        
        QPushButton:pressed {
            background-color: #3d8b40;
        }
        
        QPushButton:disabled {
            background-color: #cccccc;
            color: #666666;
        }
        
        QProgressBar {
            border: 2px solid #ccc;
            border-radius: 5px;
            text-align: center;
            height: 25px;
        }
        
        QProgressBar::chunk {
            background-color: #4CAF50;
            border-radius: 3px;
        }
        
        QTextEdit {
            border: 1px solid #ccc;
            border-radius: 4px;
            background-color: white;
        }
        """
    
    def init_detector(self):
        """Initialize the YOLOv5 detector and report status."""
        try:
            self.detector = Detector()
            self.log_message("initial setting complete")
        except Exception as e:
            self.log_message(f"fialed initial setting: {str(e)}")
            QMessageBox.critical(self, "wrong", f"fial to initialte detector: {str(e)}")
    
    def select_video(self):
        """Open a file dialog to select a video and set default output path."""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "select video file", "", 
            "video file(*.mp4 *.avi *.mov *.mkv);;all files (*.*)"
        )
        
        if file_path:
            self.current_video_path = file_path
            self.video_path_label.setText(f"video file: {os.path.basename(file_path)}")
            self.log_message(f"video file selected: {file_path}")
            base_name = os.path.splitext(os.path.basename(file_path))[0]
            input_dir = os.path.dirname(file_path)
            self.output_video_path = os.path.join(input_dir, f"output_{base_name}.mp4")
    
    def start_detection(self):
        """Start the detection thread with current settings and auto-load lane config."""
        if not self.current_video_path:
            QMessageBox.warning(self, "warning", "Please select a video file first")
            return
        
        if not self.detector:
            QMessageBox.critical(self, "wrong", "have not initiate detector")
            return
        
        # update button states
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        
        # get parameters
        conf_threshold = self.conf_spinbox.value()
        
        if self.trajectory_analyzer:
            self.trajectory_analyzer.show_lane_numbers = self.show_lane_number_check.isChecked()
        # automaticlly import lane configuration
        self.auto_import_lane_config()
        
        # create detection line
        self.detection_thread = DetectionThread(
            self.detector, 
            self.current_video_path,
            self.output_video_path,
            conf_threshold
        )
        
        # connect signals
        self.detection_thread.progress_update.connect(self.update_progress)
        self.detection_thread.frame_update.connect(self.update_frame)
        self.detection_thread.status_update.connect(self.log_message)
        self.detection_thread.detection_complete.connect(self.detection_finished)
        
        # start detection
        self.detection_thread.start()
        self.log_message("start to detect...")
    
    def stop_detection(self):
        """Stop the detection thread and re-enable controls."""
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.detection_thread.wait()
        
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.log_message("检测已停止detection has stopped")
    
    def preview_video(self):
        """Open the original input video using the system player."""
        if not self.current_video_path:
            QMessageBox.warning(self, "warning", "please select a video file first")
            return

        try:
            os.startfile(self.current_video_path)
        except Exception as e:
            self.log_message(f"cannot preview raw video: {str(e)}")
    
    def update_progress(self, value):
        """Update the progress bar value."""
        self.progress_bar.setValue(value)
    
    def update_frame(self, frame):
        """Render lane boundaries, trajectories, and lane statistics on the frame
        (based on toggles) and display it on the QLabel."""
        # add trajectory visualization
        if hasattr(self, 'show_track_check') and self.show_track_check.isChecked() and self.lane_visualizer:
            # draw lane boundaries
            show_lane_numbers = hasattr(self, 'show_lane_number_check') and self.show_lane_number_check.isChecked()
            frame = self.lane_visualizer.draw_lane_boundaries(frame, show_lane_numbers=show_lane_numbers)
            
            # draw vehicle trajectories
            frame = self.lane_visualizer.draw_vehicle_trajectories(frame)
            
            # draw lane statistics
            if self.trajectory_analyzer:
                lane_stats = self.trajectory_analyzer.get_lane_statistics()
                frame = self.lane_visualizer.draw_lane_statistics(frame, lane_stats)
        
        # turn OpenCV image to QImage
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        # resizing to fit the label size
        scaled_image = qt_image.scaled(
            self.video_label.size(), 
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )
        
        self.video_label.setPixmap(QPixmap.fromImage(scaled_image))
    
    def detection_finished(self):
        """Handle completion: reset controls and optionally open the result file."""
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.log_message("completed detection")
        
        # ask to open output video
        reply = QMessageBox.question(
            self, "complete", "complete detection! whether to open result file?",
            QMessageBox.Yes | QMessageBox.No
        )
        
        if reply == QMessageBox.Yes:
            try:
                os.startfile(self.output_video_path)
            except Exception as e:
                self.log_message(f"cannot open result file: {str(e)}")
    
    def log_message(self, message):
        """Append a timestamped status message to the log panel."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.status_text.append(f"[{timestamp}] {message}")
    
    def show_trajectory_analysis(self):
        """Compute lane-level statistics and render a human-readable summary."""
        try:
            if not self.trajectory_analyzer:
                self.analysis_text.setText("have not initialize analyzer")
                return
                
            # get lane statistics
            lane_stats = self.trajectory_analyzer.get_lane_statistics()
            
            if not lane_stats:
                self.analysis_text.setText("no trajectory data, please run detection first")
                return
            
            # results
            analysis_text = "=== lane analysis and lane statistics ===\n\n"
            
            total_vehicles = len(self.trajectory_analyzer.trajectories)
            # total lanes based on lane boundaries, n boundaries => n-1 lanes
            total_lanes = max(0, len(self.trajectory_analyzer.lane_boundaries) - 1) if self.trajectory_analyzer.lane_boundaries else 0
            # calculate active lanes (with vehicles)
            active_lanes = sum(1 for stats in lane_stats.values() if stats.get('vehicle_count', 0) > 0)
            analysis_text += f"total vihicles: {total_vehicles}\n"
            analysis_text += f"total lanes: {total_lanes}\n"
            analysis_text += f"active lanes: {active_lanes}\n\n"
            
            for lane_id, stats in lane_stats.items():
                analysis_text += f"lane {lane_id}:\n"
                analysis_text += f"  total vehichles: {stats['vehicle_count']}\n"
                analysis_text += f"  average speed: {stats['avg_speed']:.1f} km/h\n"
                analysis_text += f"  traffic density: {stats['density']:.1f} 辆/km\n"
                analysis_text += f"  avg spacing: {stats['avg_spacing']:.1f} 米\n\n"
            
            self.analysis_text.setText(analysis_text)
            self.log_message("complete trajectory analysis")
            
        except Exception as e:
            self.log_message(f"wrong trajectory analysis: {str(e)}")
            QMessageBox.critical(self, "wrong", f"fail to analyze trajectory: {str(e)}")
    
    def export_analysis_data(self):
        """Export vehicle trajectories (CSV) and lane statistics (JSON),
        and show a short export report with basic counts."""
        try:
            if not self.trajectory_analyzer:
                QMessageBox.warning(self, "warning", "have not initialize analyzer")
                return
                
            if not self.trajectory_analyzer.trajectories:
                QMessageBox.warning(self, "warning", "no data to export")
                return
            
            # export directory
            export_dir = QFileDialog.getExistingDirectory(self, "select directory to export")
            if not export_dir:
                return
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # export trajectory data
            trajectory_file = os.path.join(export_dir, f"vehicle_trajectories_{timestamp}.csv")
            df_trajectories = self.trajectory_analyzer.export_trajectory_data(trajectory_file)
            summary_file = os.path.join(export_dir, f"vehicle_summary_{timestamp}.csv")
            df_summary = self.trajectory_analyzer.export_vehicle_summary_data(summary_file)
            
            # export lane statistics
            stats_file = os.path.join(export_dir, f"lane_statistics_{timestamp}.json")
            lane_stats = self.trajectory_analyzer.export_lane_statistics(stats_file)
            stats_csv = os.path.join(export_dir, f"lane_statistics_{timestamp}.csv")
            df_lane_stats = self.trajectory_analyzer.export_lane_statistics_csv(stats_csv)
            stats_txt = os.path.join(export_dir, f"lane_statistics_{timestamp}.txt")
            lines_lane_stats = self.trajectory_analyzer.export_lane_statistics_text(stats_txt)
            
            # generate export report
            report_text = f"=== report to export data ===\n"
            report_text += f"time : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            report_text += f"trajectory data file: {trajectory_file}\n"
            report_text += f"vehicle summary file: {summary_file}\n"
            report_text += f"statistic info file: {stats_file}\n"
            report_text += f"lane statistic table: {stats_csv}\n"
            report_text += f"lane statistic text: {stats_txt}\n"
            report_text += f"total vehicles: {len(self.trajectory_analyzer.trajectories)}\n"# 总车道数应基于配置的车道边界线数量计算，n条边界线形成n-1个车道
            total_lanes = max(0, len(self.trajectory_analyzer.lane_boundaries) - 1) if self.trajectory_analyzer.lane_boundaries else 0
            report_text += f"total vehicles: {total_lanes}\n"
            report_text += f"total trajectory points: {len(df_trajectories)}\n"
            report_text += f"vehicle summary items: {len(df_summary)}\n"
            report_text += f"lane statistics items: {len(df_lane_stats)}\n"
            report_text += f"lane stats text number: {len(lines_lane_stats)}\n"
            active_lanes = sum(1 for stats in lane_stats.values() if stats.get('vehicle_count', 0) > 0)
            report_text += f"active lanes: {active_lanes}\n"
            
            self.analysis_text.setText(report_text)
            self.log_message(f"finished data exporting: {export_dir}")
            
            # ask to open export directory
            reply = QMessageBox.question(self, "finished", "successfully export data! whether to open export directory?",
                                       QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.Yes:
                os.startfile(export_dir)
                
        except Exception as e:
            self.log_message(f"wrong in data exporting: {str(e)}")
            QMessageBox.critical(self, "wrong", f"fail to export data: {str(e)}")
    
    def open_lane_boundary_tool(self):
        """Open the interactive lane boundary/polygon drawing tool for the video."""
        try:
            from lane_boundary_tool import LaneBoundaryTool
            
            if not self.current_video_path:
                QMessageBox.warning(self, "warning", "please select a video file first")
                return
            
            # create lane boundaries tool window
            self.lane_tool = LaneBoundaryTool(self.current_video_path)
            self.lane_tool.show()
            
            # connect the save signal (if supported by the tool)
            # self.lane_tool.lane_config_saved.connect(self.on_lane_config_saved)
            
            self.log_message("opened lane boundaries marking tool")
            
        except ImportError as e:
            QMessageBox.critical(self, "wrong", f"cannot import lane boundaries marking tools: {str(e)}")
        except Exception as e:
            QMessageBox.critical(self, "wrong", f"fail to open tools: {str(e)}")
    
    def auto_import_lane_config(self):
        """Auto-import `<video_name>_lane_config.json` into the analyzer if present."""
        try:
            if not self.current_video_path:
                return
                
            video_name = os.path.splitext(os.path.basename(self.current_video_path))[0]
            config_file = f"{video_name}_lane_config.json"
            video_dir = os.path.dirname(self.current_video_path)
            config_path = os.path.join(video_dir, config_file)
            if not os.path.exists(config_path):
                config_path = config_file
            if os.path.exists(config_path):
                with open(config_path, 'r', encoding='utf-8') as f:
                    config = json.load(f)
                
                lane_boundaries = config.get("lane_boundaries", [])
                lane_polygons = config.get("lane_polygons", [])
                video_info = config.get("video_info", {})
                
                if self.lane_visualizer and hasattr(self.lane_visualizer, 'analyzer'):
                    # update analyzer video size and frame rate to avoid lane misalignment, default 1920x1080
                    if video_info:
                        w = int(video_info.get("width", 0) or 0)
                        h = int(video_info.get("height", 0) or 0)
                        fps = int(video_info.get("fps", 0) or 0)
                        if w > 0:
                            self.lane_visualizer.analyzer.video_width = w
                        if h > 0:
                            self.lane_visualizer.analyzer.video_height = h
                        if fps > 0:
                            self.lane_visualizer.analyzer.frame_rate = fps
                    if lane_polygons:
                        self.lane_visualizer.analyzer.set_lane_polygons(lane_polygons)
                        self.log_message(f"succeed to automatically import lane poly - {len(lane_polygons)}lanes")
                    elif lane_boundaries:
                        self.lane_visualizer.analyzer.set_lane_boundaries(lane_boundaries)
                        self.log_message(f"succeed to automatically import lane widgets - {len(lane_boundaries)} lines")
                    else:
                        self.log_message("config file contains no lane boundaries or polygons")
                else:
                    self.log_message("not initialize lane visualizer, cannot import config")
                    
            else:
                self.log_message(f"cannot find lane config file: {config_file}")
                
        except Exception as e:
            self.log_message(f"fail to automatically import lane settings: {str(e)}")
    
    def closeEvent(self, event):
        """Ensure background threads are stopped when closing the window."""
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.detection_thread.wait()
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    
    # set app style
    app.setStyle('Fusion')
    
    # create and display the main window
    window = YOLOv5DeepSORTGUI()
    window.show()
    
    sys.exit(app.exec_())
