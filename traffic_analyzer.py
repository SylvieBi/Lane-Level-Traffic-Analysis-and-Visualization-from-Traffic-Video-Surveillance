#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Vehicle trajectory and lane analysis module
Processes per-vehicle trajectories, assigns lanes with a polygons-first strategy,
and computes lane-level metrics (vehicle count, avg speed, density, spacing).
Includes visualization helpers for polygons, trajectories, and statistics overlays.
"""

import numpy as np
import pandas as pd
import cv2
from collections import defaultdict
import json
import os
from datetime import datetime


class VehicleTrajectoryAnalyzer:
    """Vehicle trajectory analyzer
    Aggregates per-vehicle trajectories, assigns lane IDs using a polygons-first
    strategy, and computes lane-level statistics (avg speed, density, spacing)."""
    
    def __init__(self, video_width=1920, video_height=1080):
        self.video_width = video_width
        self.video_height = video_height
        self.trajectories = defaultdict(list)
        self.lane_assignments = {}
        self.lane_boundaries = []
        self.vehicle_speeds = defaultdict(list)
        self.frame_rate = 30
        self.pixel_to_meter_ratio = 0.05
        self.lane_polygons = []
        self.auto_detect_lanes = False
        self.detect_interval = 15
        self.last_detect_frame = 0
        self.lane_history = defaultdict(list)
        self.lane_smooth_window = 8
        self.lane_switch_threshold = 0.7
        self.lane_switch_min_consecutive = 3
        self.pending_lane = defaultdict(lambda: None)
        self.pending_lane_counter = defaultdict(int)
        self.lane_switch_margin_px = 20
        
    def set_lane_boundaries(self, boundaries):
        """Set lane boundary lines.
        boundaries: list of (x1, y1, x2, y2) lane divider segments in image pixels.
        Builds lane polygons from boundaries for downstream point-in-polygon assignment."""
        self.lane_boundaries = boundaries
        self._build_lane_polygons()
    
    def set_lane_polygons(self, polygons):
        """Set lane polygons manually.
        polygons: list of polygons, each polygon is a list of points [(x,y), ...] in image pixels.
        When polygons are present, boundary lines are cleared and polygons are used for lane assignment."""
        self.lane_polygons = [
            [(int(x), int(y)) for (x, y) in poly]
            for poly in polygons if poly and len(poly) >= 3
        ]
        if self.lane_polygons:
            self.lane_boundaries = []
        
    def assign_lane_id(self, vehicle_id, bbox):
        """Assign lane ID for a vehicle based on its bounding box center.
        Priority: lane_polygons (point-in-polygon) → lane_boundaries fallback → screen split fallback.
        Returns the lane_id (1-based)."""
        x_center = (bbox[0] + bbox[2]) / 2
        y_bottom = bbox[3]
        point = (int(x_center), int(y_bottom))

        # 1) Prefer manual lane polygons
        if self.lane_polygons:
            for i, poly in enumerate(self.lane_polygons, start=1):
                cnt = np.array(poly, dtype=np.int32)
                inside = cv2.pointPolygonTest(cnt, point, False)
                if inside >= 0:
                    self.lane_assignments[vehicle_id] = i
                    return i
            last_lane = self.lane_assignments.get(vehicle_id)
            if last_lane is not None:
                return last_lane
            return 0

        # 2) Fallback to boundaries (build polygons or left/right split)
        if self.lane_boundaries:
            if not self.lane_polygons:
                self._build_lane_polygons()
                # Try point-in-polygon again after building from boundaries
                for i, poly in enumerate(self.lane_polygons, start=1):
                    cnt = np.array(poly, dtype=np.int32)
                    inside = cv2.pointPolygonTest(cnt, point, False)
                    if inside >= 0:
                        self.lane_assignments[vehicle_id] = i
                        return i
            # Boundary fallback: segment by x-order at current y
            sorted_boundaries = self._sort_boundaries_by_x_at_y(self.lane_boundaries, y_bottom)
            lane_id = min(max(1, sum(1 for b in sorted_boundaries if x_center > self._x_at_y(b, y_bottom))), max(1, len(sorted_boundaries) - 1))
            self.lane_assignments[vehicle_id] = lane_id
            return lane_id

        # 3) Final fallback: prefer last known lane; otherwise split screen evenly
        last_lane = self.lane_assignments.get(vehicle_id)
        if last_lane:
            return last_lane
        lane_width = max(1, self.video_width / 4)
        lane_id = int(x_center / lane_width) + 1
        lane_id = max(1, min(lane_id, 4))
        self.lane_assignments[vehicle_id] = lane_id
        return lane_id
    
    def update_trajectory(self, vehicle_id, bbox, frame_num):
        """Update per-vehicle trajectory with a new observation.
        vehicle_id: unique ID
        bbox: (x1, y1, x2, y2) bounding box in pixels
        frame_num: frame index
        Assigns lane_id and appends to trajectories; computes instantaneous speed."""
        x_center = (bbox[0] + bbox[2]) / 2
        y_center = (bbox[1] + bbox[3]) / 2
        
        if self.auto_detect_lanes and (frame_num - self.last_detect_frame >= self.detect_interval):
            self.last_detect_frame = frame_num
        
        
        # Assign lane ID
        lane_id_candidate = self.assign_lane_id(vehicle_id, bbox)
        current_lane = self.lane_assignments.get(vehicle_id)
        if lane_id_candidate == 0:
            lane_id = current_lane if current_lane is not None else 0
            trajectory_point = {
                'frame': frame_num,
                'x': x_center,
                'y': y_center,
                'bbox': bbox,
                'lane_id': lane_id,
                'timestamp': frame_num / self.frame_rate
            }
            self.trajectories[vehicle_id].append(trajectory_point)
            self.calculate_vehicle_speed(vehicle_id)
            return
        history = self.lane_history[vehicle_id]
        history.append(lane_id_candidate)
        if len(history) > self.lane_smooth_window:
            history[:] = history[-self.lane_smooth_window:]
        counts = {}
        for v in history:
            counts[v] = counts.get(v, 0) + 1
        stable_lane = max(counts.items(), key=lambda x: x[1])[0]
        if self.lane_assignments.get(vehicle_id) not in (None, stable_lane):
            total = len(history)
            if counts.get(stable_lane, 0) / total < self.lane_switch_threshold:
                stable_lane = self.lane_assignments.get(vehicle_id)
        current_lane = self.lane_assignments.get(vehicle_id)
        lane_id = current_lane if current_lane is not None else stable_lane
        if current_lane is None:
            lane_id = stable_lane
        else:
            if stable_lane != current_lane:
                if self.pending_lane[vehicle_id] == stable_lane:
                    self.pending_lane_counter[vehicle_id] += 1
                else:
                    self.pending_lane[vehicle_id] = stable_lane
                    self.pending_lane_counter[vehicle_id] = 1
                if self.pending_lane_counter[vehicle_id] >= self.lane_switch_min_consecutive:
                    allow_switch = True
                    yb = bbox[3]
                    bounds = self._lane_bounds_at_y(stable_lane, yb)
                    if bounds is not None:
                        x_left, x_right = bounds
                        xc = (bbox[0] + bbox[2]) / 2
                        if not (xc >= x_left + self.lane_switch_margin_px and xc <= x_right - self.lane_switch_margin_px):
                            allow_switch = False
                    if allow_switch:
                        lane_id = stable_lane
                        self.pending_lane_counter[vehicle_id] = 0
                        self.pending_lane[vehicle_id] = None
            else:
                self.pending_lane_counter[vehicle_id] = 0
                self.pending_lane[vehicle_id] = None
        self.lane_assignments[vehicle_id] = lane_id
        
        # Record trajectory point
        trajectory_point = {
            'frame': frame_num,
            'x': x_center,
            'y': y_center,
            'bbox': bbox,
            'lane_id': lane_id,
            'timestamp': frame_num / self.frame_rate
        }
        
        self.trajectories[vehicle_id].append(trajectory_point)
        
        # Compute speed
        self.calculate_vehicle_speed(vehicle_id)

    def _line_params(self, boundary):
        x1, y1, x2, y2 = boundary
        a = y1 - y2
        b = x2 - x1
        c = x1 * y2 - x2 * y1
        return a, b, c

    def _x_at_y(self, boundary, y):
        x1, y1, x2, y2 = boundary
        if y2 == y1:
            return (x1 + x2) / 2
        t = (y - y1) / (y2 - y1)
        return x1 + t * (x2 - x1)

    def _sort_boundaries_by_x_at_y(self, boundaries, y):
        return sorted(boundaries, key=lambda b: self._x_at_y(b, y))

    def _lane_bounds_at_y(self, lane_id, y):
        if not self.lane_boundaries or lane_id < 1:
            return None
        sorted_b = self._sort_boundaries_by_x_at_y(self.lane_boundaries, y)
        if lane_id >= len(sorted_b):
            return None
        left_b = sorted_b[lane_id - 1]
        right_b = sorted_b[lane_id]
        x_left = self._x_at_y(left_b, y)
        x_right = self._x_at_y(right_b, y)
        if x_left > x_right:
            x_left, x_right = x_right, x_left
        return (x_left, x_right)

    def _build_lane_polygons(self):
        if not self.lane_boundaries or len(self.lane_boundaries) < 2:
            self.lane_polygons = []
            return
        y_top = 0
        y_bottom = self.video_height
        sorted_b = self._sort_boundaries_by_x_at_y(self.lane_boundaries, (y_top + y_bottom) / 2)
        polys = []
        for i in range(len(sorted_b) - 1):
            b1 = sorted_b[i]
            b2 = sorted_b[i + 1]
            x1_top = self._x_at_y(b1, y_top)
            x2_top = self._x_at_y(b2, y_top)
            x1_bottom = self._x_at_y(b1, y_bottom)
            x2_bottom = self._x_at_y(b2, y_bottom)
            poly = [(int(x1_top), int(y_top)), (int(x2_top), int(y_top)), (int(x2_bottom), int(y_bottom)), (int(x1_bottom), int(y_bottom))]
            polys.append(poly)
        self.lane_polygons = polys

    def detect_lane_boundaries(self, frame):
        return self.lane_boundaries
    
    def calculate_vehicle_speed(self, vehicle_id):
        """Compute instantaneous vehicle speed from the last two trajectory points (m/s → km/h)."""
        trajectory = self.trajectories[vehicle_id]
        if len(trajectory) < 2:
            return 0
        
        # Use last two frames to compute instantaneous speed
        current = trajectory[-1]
        previous = trajectory[-2]
        
        # Pixel distance
        dx = current['x'] - previous['x']
        dy = current['y'] - previous['y']
        pixel_distance = np.sqrt(dx**2 + dy**2)
        
        # Convert pixel distance to meters
        real_distance = pixel_distance * self.pixel_to_meter_ratio
        
        # Time delta
        time_diff = (current['frame'] - previous['frame']) / self.frame_rate
        if time_diff > 0:
            speed = real_distance / time_diff  # m/s
            speed_kmh = speed * 3.6  # convert to km/h
            self.vehicle_speeds[vehicle_id].append(speed_kmh)
    
    def get_vehicle_info(self, vehicle_id):
        """Get summary info for a vehicle: lane_id, current position, avg_speed, trajectory length, first/last frames."""
        if vehicle_id not in self.trajectories:
            return None
        
        trajectory = self.trajectories[vehicle_id]
        if not trajectory:
            return None
        
        # Compute average speed
        if vehicle_id in self.vehicle_speeds and self.vehicle_speeds[vehicle_id]:
            avg_speed = np.mean(self.vehicle_speeds[vehicle_id])
        else:
            avg_speed = 0
        
        latest_point = trajectory[-1]
        
        return {
            'vehicle_id': vehicle_id,
            'lane_id': self.lane_assignments.get(vehicle_id, 0),
            'current_position': (latest_point['x'], latest_point['y']),
            'avg_speed': avg_speed,
            'trajectory_length': len(trajectory),
            'first_frame': trajectory[0]['frame'],
            'last_frame': trajectory[-1]['frame']
        }
    
    def get_lane_statistics(self):
        """Aggregate lane-level statistics: vehicle_count, avg_speed (km/h), density (veh/km), avg_spacing (m)."""
        lane_stats = defaultdict(lambda: {
            'vehicle_count': 0,
            'avg_speed': 0,
            'density': 0,
            'avg_spacing': 0,
            'vehicles': []
        })
        
        # Group vehicles by lane
        for vehicle_id, lane_id in self.lane_assignments.items():
            vehicle_info = self.get_vehicle_info(vehicle_id)
            if vehicle_info:
                lane_stats[lane_id]['vehicles'].append(vehicle_info)
        
        # Compute statistics for each lane
        for lane_id, stats in lane_stats.items():
            vehicles = stats['vehicles']
            if not vehicles:
                continue
            
            # Vehicle count
            stats['vehicle_count'] = len(vehicles)
            
            # Average speed
            speeds = [v['avg_speed'] for v in vehicles if v['avg_speed'] > 0]
            stats['avg_speed'] = np.mean(speeds) if speeds else 0
            
            # Density (vehicles per km)
            lane_length_pixels = self.video_height  # 假设车道长度等于视频高度
            lane_length_km = (lane_length_pixels * self.pixel_to_meter_ratio) / 1000
            stats['density'] = len(vehicles) / lane_length_km if lane_length_km > 0 else 0
            
            # Average spacing (meters)
            if len(vehicles) > 1:
                # Sort by y coordinate (assumed forward axis)
                sorted_vehicles = sorted(vehicles, key=lambda v: v['current_position'][1])
                distances = []
                for i in range(len(sorted_vehicles) - 1):
                    v1_pos = sorted_vehicles[i]['current_position']
                    v2_pos = sorted_vehicles[i + 1]['current_position']
                    distance_pixels = abs(v2_pos[1] - v1_pos[1])
                    distance_meters = distance_pixels * self.pixel_to_meter_ratio
                    distances.append(distance_meters)
                stats['avg_spacing'] = np.mean(distances) if distances else 0
        
        return dict(lane_stats)
    
    def export_trajectory_data(self, output_path):
        """Export trajectory points to CSV including per-frame speeds."""
        trajectory_data = []
        
        for vehicle_id, trajectory in self.trajectories.items():
            for point in trajectory:
                idx = trajectory.index(point)
                if idx > 0:
                    prev = trajectory[idx - 1]
                    dx = float(point['x'] - prev['x'])
                    dy = float(point['y'] - prev['y'])
                    pixel_distance = float(np.sqrt(dx**2 + dy**2))
                    time_diff = float((point['frame'] - prev['frame']) / self.frame_rate) if self.frame_rate > 0 else 0.0
                    pxps = (pixel_distance / time_diff) if time_diff > 0 else 0.0
                    mps = (pixel_distance * self.pixel_to_meter_ratio / time_diff) if time_diff > 0 else 0.0
                    kmh = mps * 3.6
                else:
                    pxps = 0.0
                    mps = 0.0
                    kmh = 0.0
                trajectory_data.append({
                    'vehicle_id': vehicle_id,
                    'frame': point['frame'],
                    'x': point['x'],
                    'y': point['y'],
                    'x1': point['bbox'][0],
                    'y1': point['bbox'][1],
                    'x2': point['bbox'][2],
                    'y2': point['bbox'][3],
                    'lane_id': point['lane_id'],
                    'timestamp': point['timestamp'],
                    'pixel_speed_pxps': pxps,
                    'speed_mps': mps,
                    'speed_kmh': kmh
                })
        
        df = pd.DataFrame(trajectory_data)
        df.to_csv(output_path, index=False, encoding='utf-8')
        return df
    
    def export_vehicle_summary_data(self, output_path):
        """Export per-vehicle summary CSV with avg_speed, trajectory length, first/last frames."""
        rows = []
        for vehicle_id in self.trajectories.keys():
            info = self.get_vehicle_info(vehicle_id)
            if info:
                rows.append({
                    'vehicle_id': info['vehicle_id'],
                    'lane_id': info['lane_id'],
                    'avg_speed_kmh': info['avg_speed'],
                    'trajectory_length': info['trajectory_length'],
                    'first_frame': info['first_frame'],
                    'last_frame': info['last_frame']
                })
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False, encoding='utf-8')
        return df
    def export_lane_statistics(self, output_path):
        """Export lane-level statistics to JSON (counts, avg_speed_kmh, density_vehicles_per_km, avg_spacing_meters)."""
        lane_stats = self.get_lane_statistics()
        
        # Make JSON-serializable structure
        serializable_stats = {}
        for lane_id, stats in lane_stats.items():
            serializable_stats[f'lane_{lane_id}'] = {
                'vehicle_count': stats['vehicle_count'],
                'avg_speed_kmh': round(stats['avg_speed'], 2),
                'density_vehicles_per_km': round(stats['density'], 2),
                'avg_spacing_meters': round(stats['avg_spacing'], 2),
                'vehicles': [
                    {
                        'vehicle_id': v['vehicle_id'],
                        'avg_speed': round(v['avg_speed'], 2),
                        'trajectory_length': v['trajectory_length']
                    } for v in stats['vehicles']
                ]
            }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_stats, f, ensure_ascii=False, indent=2)
        
        return serializable_stats

    def export_lane_statistics_csv(self, output_path):
        rows = []
        lane_stats = self.get_lane_statistics()
        for lane_id, stats in lane_stats.items():
            rows.append({
                'lane_id': lane_id,
                'vehicle_count': stats['vehicle_count'],
                'avg_speed_kmh': round(stats['avg_speed'], 2),
                'density_vehicles_per_km': round(stats['density'], 2),
                'avg_spacing_meters': round(stats['avg_spacing'], 2)
            })
        df = pd.DataFrame(rows)
        df.to_csv(output_path, index=False, encoding='utf-8')
        return df

    def export_lane_statistics_text(self, output_path):
        lane_stats = self.get_lane_statistics()
        lines = []
        for lane_id, stats in lane_stats.items():
            line = (
                f"Lane {lane_id}.  "
                f"Vehicles:{stats['vehicle_count']}"
                f"Avg Speed: {round(stats['avg_speed'], 1)} km/h"
                f"Density:{round(stats['density'], 1)} veh/km"
                f"Avg Spacing:{round(stats['avg_spacing'], 1)} m"
            )
            lines.append(line)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        return lines


class LaneVisualization:
    """Lane visualization utilities: draw lane polygons/lines, trajectories, and lane statistics overlays."""
    
    def __init__(self, analyzer):
        self.analyzer = analyzer
        
    def draw_lane_boundaries(self, frame, boundaries=None, show_lane_numbers=None):
        """Draw lane polygons if available; otherwise draw boundary lines. Optionally annotate lane numbers."""
        if boundaries is None:
            boundaries = self.analyzer.lane_boundaries
        
        # Determine whether to show lane numbers
        if show_lane_numbers is None:
            show_lane_numbers = getattr(self.analyzer, 'show_lane_numbers', True)
        
        # Attempt to import Chinese text renderer
        try:
            from chinese_text_renderer import draw_chinese_text_with_background
            use_chinese_renderer = True
        except ImportError:
            use_chinese_renderer = False
        
        if hasattr(self.analyzer, 'lane_polygons') and self.analyzer.lane_polygons:
            overlay = frame.copy()
            for i, poly in enumerate(self.analyzer.lane_polygons):
                pts = np.array(poly, dtype=np.int32)
                color = (0, 255, 255)
                cv2.polylines(frame, [pts], True, (0, 200, 255), 2)
                cv2.fillPoly(overlay, [pts], (0, 200, 255))
                if show_lane_numbers:
                    cx = int(sum(p[0] for p in poly) / len(poly))
                    cy = int(sum(p[1] for p in poly) / len(poly))
                    label_text = f"Lane {i+1}"
                    if use_chinese_renderer:
                        frame = draw_chinese_text_with_background(frame, label_text, (cx - 20, cy - 10), font_size=18, text_color=(255, 255, 255), bg_color=(0, 0, 0), padding=4)
                    else:
                        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                        cv2.rectangle(frame, (cx - tw//2 - 8, cy - th - 8), (cx + tw//2 + 8, cy + 8), (0, 0, 0), -1)
                        cv2.putText(frame, label_text, (cx - tw//2, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        else:
            for i, boundary in enumerate(boundaries):
                x1, y1, x2, y2 = boundary
                cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 0), 2)
                if show_lane_numbers and i < len(boundaries) - 1:
                    nb = boundaries[i + 1]
                    cx1 = int((x1 + nb[0]) / 2)
                    cy1 = int((y1 + nb[1]) / 2)
                    cx2 = int((x2 + nb[2]) / 2)
                    cy2 = int((y2 + nb[3]) / 2)
                    cx = int((cx1 + cx2) / 2)
                    cy = int((cy1 + cy2) / 2)
                    label_text = f"Lane {i+1}"
                    if use_chinese_renderer:
                        frame = draw_chinese_text_with_background(frame, label_text, (cx - 20, cy - 10), font_size=18, text_color=(255, 255, 255), bg_color=(0, 0, 0), padding=4)
                    else:
                        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                        cv2.rectangle(frame, (cx - tw//2 - 8, cy - th - 8), (cx + tw//2 + 8, cy + 8), (0, 0, 0), -1)
                        cv2.putText(frame, label_text, (cx - tw//2, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return frame
    
    def draw_vehicle_trajectories(self, frame, vehicle_ids=None, max_points=50):
        """Draw per-vehicle trajectories with fading lines and annotate current position with speed labels."""
        if vehicle_ids is None:
            vehicle_ids = list(self.analyzer.trajectories.keys())
        
        for vehicle_id in vehicle_ids:
            trajectory = self.analyzer.trajectories[vehicle_id]
            if len(trajectory) < 2:
                continue
            
            # Get the nearest max trajectory points
            recent_trajectory = trajectory[-max_points:]
            
            # Draw trajectory polylines
            points = [(int(point['x']), int(point['y'])) for point in recent_trajectory]
            
            # Draw with a unique color per vehicle
            color = self.get_vehicle_color(vehicle_id)
            
            # Draw trajectory lines 
            for i in range(len(points) - 1):
                alpha = i / len(points)  # 透明度渐变
                thickness = int(1 + alpha * 2)
                cv2.line(frame, points[i], points[i + 1], color, thickness)
            
            # Draw current position and speed labels
            if points:
                current_pos = points[-1]
                cv2.circle(frame, current_pos, 8, color, -1)
                cv2.circle(frame, current_pos, 12, (255, 255, 255), 2)
                try:
                    from chinese_text_renderer import draw_chinese_text_with_background
                    use_chinese_renderer = True
                except ImportError:
                    use_chinese_renderer = False
                c = trajectory[-1]
                p = trajectory[-2]
                dx = c['x'] - p['x']
                dy = c['y'] - p['y']
                pixel_distance = float(np.sqrt(dx**2 + dy**2))
                time_diff = (c['frame'] - p['frame']) / self.analyzer.frame_rate if self.analyzer.frame_rate > 0 else 0
                pxps = (pixel_distance / time_diff) if time_diff > 0 else 0.0
                kmh = (pxps * self.analyzer.pixel_to_meter_ratio) * 3.6
                label_text = f"V:{kmh:.1f} km/h ({pxps:.1f} px/s)"
                tx = current_pos[0] + 10
                ty = current_pos[1] - 15
                if use_chinese_renderer:
                    frame = draw_chinese_text_with_background(frame, label_text, (tx, ty), font_size=14, text_color=(255, 255, 255), bg_color=(0, 0, 0), padding=3)
                else:
                    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(frame, (tx - 4, ty - th - 6), (tx + tw + 4, ty + 4), (0, 0, 0), -1)
                    cv2.putText(frame, label_text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return frame
    
    def get_vehicle_color(self, vehicle_id):
        """Derive a pseudo-random color from vehicle_id for consistent trajectory coloring."""
        # Derive color via hash for consistency
        hash_val = hash(str(vehicle_id))
        r = (hash_val & 0xFF)
        g = ((hash_val >> 8) & 0xFF)
        b = ((hash_val >> 16) & 0xFF)
        return (b, g, r)
    
    def draw_lane_statistics(self, frame, lane_stats):
        """Overlay lane-level statistics on the frame using either Chinese renderer or OpenCV fallback."""
        y_offset = 30
        
        # Attempt to import Chinese text renderer
        try:
            from chinese_text_renderer import draw_chinese_text_with_background
            use_chinese_renderer = True
        except ImportError:
            use_chinese_renderer = False
        
        for lane_id, stats in lane_stats.items():
            texts = [
                f"Lane {lane_id}:",
                f"  Vehicles: {stats['vehicle_count']}",
                f"  Avg Speed: {stats['avg_speed']:.1f} km/h",
                f"  Density: {stats['density']:.1f} veh/km",
                f"  Avg Spacing: {stats['avg_spacing']:.1f} m"
            ]
            
            if use_chinese_renderer:
                # Use Chinese renderer when available
                for i, text in enumerate(texts):
                    frame = draw_chinese_text_with_background(
                        frame, text, 
                        (15, y_offset + i * 22),
                        font_size=14,
                        text_color=(255, 255, 255),
                        bg_color=(0, 0, 0),
                        padding=3
                    )
            else:
                # Fallback to OpenCV methods
                # Draw background box
                max_width = max([len(text) for text in texts]) * 8
                cv2.rectangle(frame, (10, y_offset - 20), (10 + max_width, y_offset + len(texts) * 20), (0, 0, 0), -1)
                
                # Use OpenCV default font
                for i, text in enumerate(texts):
                    cv2.putText(frame, text, (15, y_offset + i * 20), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            y_offset += len(texts) * 25 + 10
        
        return frame


# Global analyzer instance
trajectory_analyzer = VehicleTrajectoryAnalyzer()
