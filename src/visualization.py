"""
Visualization Module for Surgical Robotics
===========================================

This module provides all visualization capabilities for the surgical robotics
simulation, including 2D and 3D rendering of the environment, robot,
patient, and computer vision results.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import cv2
from typing import Dict, Any, List

class VisualizationManager:
    """
    Manages all visualization tasks for the surgical robotics simulation.
    """
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the visualization manager.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.fig = None
        self.axes = {}

    def setup_main_visualization(self):
        """Set up the main visualization window."""
        self.fig = plt.figure(figsize=(14, 10))
        self.fig.suptitle('Surgical Robotics Development Environment', fontsize=16)

        gs = self.fig.add_gridspec(2, 3, height_ratios=[2, 1])
        self.axes['env'] = self.fig.add_subplot(gs[0, :2])
        self.axes['cv'] = self.fig.add_subplot(gs[0, 2])
        self.axes['control'] = self.fig.add_subplot(gs[1, 0])
        self.axes['patient'] = self.fig.add_subplot(gs[1, 1])
        self.axes['status'] = self.fig.add_subplot(gs[1, 2])

        plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    def update_visualization(self, app_state: Dict[str, Any]):
        """
        Update the entire visualization with new data.

        Args:
            app_state: Dictionary containing the current state of the application
        """
        if not self.fig:
            return

        # Clear all axes
        for ax in self.axes.values():
            ax.clear()

        # Update each panel
        self.update_environment_view(app_state)
        self.update_computer_vision_view(app_state)
        self.update_control_panel(app_state)
        self.update_patient_monitoring(app_state)
        self.update_system_status(app_state)

        # Redraw the canvas
        self.fig.canvas.draw_idle()

    def update_environment_view(self, app_state: Dict[str, Any]):
        """Update the surgical environment visualization."""
        ax = self.axes['env']
        env = app_state['env']
        env_state = app_state['env_state']

        # Draw environment
        self._draw_environment(ax, env)

        # Add status information
        status_text = f"Time: {env_state['time']:.2f}s\n"
        status_text += f"Running: {env_state['is_running']}\n"
        status_text += f"Emergency Stop: {env_state['emergency_stop']}"
        ax.text(0.02, 0.98, status_text, transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        ax.set_title('Surgical Environment')

    def _draw_environment(self, ax, env):
        """Draw the surgical environment on the given axis."""
        # Draw room boundaries
        ax.add_patch(Rectangle((0, 0), env.room_size[0], env.room_size[1],
                              fill=False, color='black', linewidth=2))

        # Draw operating table
        table = env.operating_table
        ax.add_patch(Rectangle((table['position'][0] - table['size'][0]/2,
                               table['position'][1] - table['size'][1]/2),
                              table['size'][0], table['size'][1],
                              fill=True, color='silver', alpha=0.7))

        # Draw surgical robot
        self._draw_robot(ax, env.surgical_robot)

        # Draw patient
        self._draw_patient(ax, env.patient)

        # Draw equipment
        for name, equip in env.equipment.items():
            if 'position' in equip:
                ax.plot(equip['position'][0], equip['position'][1], 'ko', markersize=8)
                ax.text(equip['position'][0], equip['position'][1] + 0.2, name,
                       ha='center', va='bottom', fontsize=8)

        ax.set_xlim(-0.5, env.room_size[0] + 0.5)
        ax.set_ylim(-0.5, env.room_size[1] + 0.5)
        ax.set_aspect('equal')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.grid(True, alpha=0.3)

    def _draw_robot(self, ax, robot):
        """Visualize the robot on the given matplotlib axis."""
        # Draw robot base
        ax.plot(robot.base_position[0], robot.base_position[1], 'ko', markersize=12)
        ax.text(robot.base_position[0], robot.base_position[1] - 0.3, 'ROBOT',
               ha='center', va='top', fontsize=10, weight='bold')

        # Draw robot links
        current_pos = robot.base_position.copy()
        for i, (angle, length) in enumerate(zip(robot.joint_angles, robot.link_lengths)):
            if i < 3:  # Only draw first 3 links for 2D visualization
                next_pos = current_pos + length * np.array([np.cos(angle), np.sin(angle)])
                ax.plot([current_pos[0], next_pos[0]], [current_pos[1], next_pos[1]],
                       'b-', linewidth=3)
                ax.plot(next_pos[0], next_pos[1], 'bo', markersize=8)
                current_pos = next_pos

        # Draw end effector
        ax.plot(robot.end_effector_position[0], robot.end_effector_position[1],
               'ro', markersize=10, label='End Effector')

    def _draw_patient(self, ax, patient):
        """Visualize the patient on the given matplotlib axis."""
        # Draw patient outline
        patient_width = 0.5
        patient_length = 1.8

        # Patient body
        ax.add_patch(Rectangle((patient.position[0] - patient_width/2,
                               patient.position[1] - patient_length/2),
                              patient_width, patient_length,
                              fill=True, color='lightblue', alpha=0.7))

        # Patient head
        head_radius = 0.15
        ax.add_patch(Circle((patient.position[0], patient.position[1] + patient_length/2 + head_radius),
                           head_radius, fill=True, color='peachpuff'))

        # Anatomical landmarks
        for name, pos in patient.anatomical_landmarks.items():
            ax.plot(pos[0], pos[1], 'g*', markersize=8)
            ax.text(pos[0], pos[1] + 0.05, name.replace('_', '\n'),
                   ha='center', va='bottom', fontsize=6)

        # Patient label
        ax.text(patient.position[0], patient.position[1] + patient_length/2 + 0.4, 'PATIENT',
               ha='center', va='bottom', fontsize=10, weight='bold')

    def update_computer_vision_view(self, app_state: Dict[str, Any]):
        """Update the computer vision visualization."""
        ax = self.axes['cv']
        cv = app_state['cv']

        if hasattr(cv, 'processed_frame') and cv.processed_frame is not None:
            frame_rgb = cv2.cvtColor(cv.processed_frame, cv2.COLOR_BGR2RGB)
            ax.imshow(frame_rgb)
            ax.axis('off')
        else:
            ax.text(0.5, 0.5, 'No CV Data\nAvailable',
                   transform=ax.transAxes, ha='center', va='center')
            ax.axis('off')
        ax.set_title('Computer Vision')

    def update_control_panel(self, app_state: Dict[str, Any]):
        """Update the robot control panel."""
        ax = self.axes['control']
        robot_state = app_state['env_state']['robot_state']
        control_mode = app_state['control_mode']

        joint_text = "Robot Joints:\n"
        for i, angle in enumerate(robot_state['joint_angles']):
            joint_text += f"J{i+1}: {np.degrees(angle):.1f}°\n"
        pos = robot_state['end_effector_position']
        joint_text += f"\nEnd Effector:\n"
        joint_text += f"X: {pos[0]:.3f}m\nY: {pos[1]:.3f}m\nZ: {pos[2]:.3f}m\n"
        joint_text += f"\nForce: {np.linalg.norm(robot_state['joint_forces']):.2f}N"

        ax.text(0.02, 0.98, joint_text, transform=ax.transAxes,
                verticalalignment='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        ax.text(0.02, 0.02, f"Mode: {control_mode}",
                transform=ax.transAxes, fontsize=10, weight='bold')
        ax.set_title('Robot Control')
        ax.axis('off')

    def update_patient_monitoring(self, app_state: Dict[str, Any]):
        """Update the patient monitoring display."""
        ax = self.axes['patient']
        patient_state = app_state['env_state']['patient_state']
        patient = app_state['env'].patient

        vitals = patient_state['vital_signs']
        vital_text = "Patient Vitals:\n"
        vital_text += f"HR: {vitals['heart_rate']:.0f} bpm\n"
        vital_text += f"BP: {vitals['blood_pressure']:.0f} mmHg\n"
        vital_text += f"SpO2: {vitals['oxygen_saturation']:.1f}%\n"
        vital_text += f"Temp: {vitals['temperature']:.1f}°C\n"
        vital_text += f"\nPatient Info:\n"
        vital_text += f"Height: {patient.height}m\n"
        vital_text += f"Weight: {patient.weight}kg\n"
        vital_text += f"Age: {patient.age}y"

        ax.text(0.02, 0.98, vital_text, transform=ax.transAxes,
                verticalalignment='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
        ax.set_title('Patient Monitoring')
        ax.axis('off')

    def update_system_status(self, app_state: Dict[str, Any]):
        """Update the system status display."""
        ax = self.axes['status']
        cv_metrics = app_state['cv_metrics']
        env_state = app_state['env_state']
        sim_speed = app_state['sim_speed']
        is_running = app_state['is_running']

        status_text = "System Status:\n"
        status_text += f"CV FPS: {cv_metrics['fps']:.1f}\n"
        status_text += f"CV Accuracy: {cv_metrics['detection_accuracy']:.1%}\n"
        status_text += f"Processing Time: {cv_metrics['avg_processing_time']*1000:.1f}ms\n"
        status_text += f"\nSafety Status:\n"
        status_text += f"Emergency Stop: {env_state['emergency_stop']}\n"
        status_text += f"Collision Risk: {'LOW' if not env_state['emergency_stop'] else 'HIGH'}\n"
        status_text += f"\nSimulation:\n"
        status_text += f"Speed: {sim_speed}x\n"
        status_text += f"Running: {is_running}"

        ax.text(0.02, 0.98, status_text, transform=ax.transAxes,
                verticalalignment='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        ax.set_title('System Status')
        ax.axis('off')

    def create_cv_visualization_frame(self, original_frame: np.ndarray,
                                      results: Dict) -> np.ndarray:
        """
        Create a visualization frame for computer vision with results overlaid.
        """
        vis_frame = original_frame.copy()
        if 'tissue_recognition' in results:
            vis_frame = self._draw_tissue_recognition(vis_frame, results['tissue_recognition'])
        if 'instrument_detection' in results:
            vis_frame = self._draw_instrument_detection(vis_frame, results['instrument_detection'])
        if 'landmark_detection' in results:
            vis_frame = self._draw_landmark_detection(vis_frame, results['landmark_detection'])
        if 'vessel_segmentation' in results:
            vis_frame = self._draw_vessel_segmentation(vis_frame, results['vessel_segmentation'])
        return vis_frame

    def _draw_tissue_recognition(self, frame: np.ndarray,
                                tissue_results: Dict) -> np.ndarray:
        """Draw tissue recognition results on frame."""
        overlay = frame.copy()
        tissue_colors = {
            'skin': (0, 255, 0), 'muscle': (255, 0, 0), 'bone': (0, 0, 255),
            'fat': (255, 255, 0), 'blood_vessel': (255, 0, 255)
        }
        for i, (tissue_type, data) in enumerate(tissue_results.items()):
            if tissue_type in tissue_colors:
                color = tissue_colors[tissue_type]
                cv2.putText(overlay, f"{tissue_type}: {data['probability']:.2f}",
                           (10, 30 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        return cv2.addWeighted(frame, 0.3, overlay, 0.7, 0)

    def _draw_instrument_detection(self, frame: np.ndarray,
                                  instrument_results: List) -> np.ndarray:
        """Draw instrument detection results on frame."""
        for instrument in instrument_results:
            bbox = instrument['bbox']
            label = f"{instrument['type']}: {instrument['confidence']:.2f}"
            cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            cv2.putText(frame, label, (bbox[0], bbox[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        return frame

    def _draw_landmark_detection(self, frame: np.ndarray,
                                landmark_results: List) -> np.ndarray:
        """Draw landmark detection results on frame."""
        for landmark in landmark_results:
            pos = (int(landmark['position'][0]), int(landmark['position'][1]))
            label = f"{landmark['type']}: {landmark['confidence']:.2f}"
            cv2.circle(frame, pos, 5, (255, 0, 0), -1)
            cv2.putText(frame, label, (pos[0] + 10, pos[1] - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        return frame

    def _draw_vessel_segmentation(self, frame: np.ndarray,
                                 vessel_results: Dict) -> np.ndarray:
        """Draw vessel segmentation results on frame."""
        if 'vessel_mask' in vessel_results:
            mask = vessel_results['vessel_mask']
            if mask.shape[:2] != frame.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), (frame.shape[1], frame.shape[0])) > 0
            overlay = np.zeros_like(frame)
            overlay[mask] = [0, 0, 255]  # Red for vessels
            return cv2.addWeighted(frame, 0.4, overlay, 0.6, 0)
        return frame

    def close(self):
        """Close the visualization window."""
        if self.fig:
            plt.close(self.fig)