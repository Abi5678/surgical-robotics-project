"""
Main Application for Surgical Robotics Development
================================================

This is the main entry point for the surgical robotics simulation and development
environment. It integrates all components and provides a user interface.
"""

import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import cv2
from typing import Optional, Dict, Any
import argparse
import json

# Import our modules
from surgical_environment import SurgicalEnvironment
from computer_vision import SurgicalComputerVision


class SurgicalRoboticsApp:
    """
    Main application class for surgical robotics development.
    
    This class provides:
    - Integrated simulation environment
    - Real-time visualization
    - Computer vision processing
    - User interaction and control
    - Data logging and analysis
    """
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize the surgical robotics application.
        
        Args:
            config_file: Optional configuration file path
        """
        # Load configuration
        self.config = self._load_config(config_file)
        
        # Initialize components
        self.surgical_env = SurgicalEnvironment(
            room_size=self.config.get('room_size', (10.0, 8.0))
        )
        
        self.computer_vision = SurgicalComputerVision(
            camera_resolution=self.config.get('camera_resolution', (1920, 1080)),
            fps=self.config.get('fps', 30)
        )
        
        # Application state
        self.is_running = False
        self.simulation_speed = self.config.get('simulation_speed', 1.0)
        self.auto_save_interval = self.config.get('auto_save_interval', 60)  # seconds
        
        # Data logging
        self.log_data = []
        self.last_save_time = time.time()
        
        # Visualization
        self.fig = None
        self.ax = None
        self.animation = None
        
        # User interface
        self.control_mode = 'manual'  # 'manual', 'autonomous', 'semi_autonomous'
        
        print("Surgical Robotics Application initialized successfully!")
        
    def _load_config(self, config_file: Optional[str]) -> Dict[str, Any]:
        """
        Load configuration from file or use defaults.
        
        Args:
            config_file: Configuration file path
            
        Returns:
            Configuration dictionary
        """
        default_config = {
            'room_size': (10.0, 8.0),
            'camera_resolution': (1920, 1080),
            'fps': 30,
            'simulation_speed': 1.0,
            'auto_save_interval': 60,
            'safety_limits': {
                'max_force': 50.0,
                'max_velocity': 0.1,
                'collision_threshold': 0.1
            },
            'computer_vision': {
                'enable_tissue_recognition': True,
                'enable_instrument_detection': True,
                'enable_landmark_detection': True,
                'enable_vessel_segmentation': True
            }
        }
        
        if config_file:
            try:
                with open(config_file, 'r') as f:
                    file_config = json.load(f)
                # Merge with defaults
                default_config.update(file_config)
                print(f"Configuration loaded from {config_file}")
            except Exception as e:
                print(f"Warning: Could not load config file {config_file}: {e}")
                print("Using default configuration")
                
        return default_config
        
    def start(self):
        """Start the surgical robotics application."""
        print("Starting Surgical Robotics Application...")
        
        # Start simulation
        self.surgical_env.start_simulation()
        self.is_running = True
        
        # Initialize visualization
        self._setup_visualization()
        
        # Start main loop
        self._main_loop()
        
    def stop(self):
        """Stop the surgical robotics application."""
        print("Stopping Surgical Robotics Application...")
        
        self.is_running = False
        
        # Stop simulation
        self.surgical_env.stop_simulation()
        
        # Save final data
        self._save_data()
        
        # Close visualization
        if self.fig:
            plt.close(self.fig)
            
        print("Application stopped successfully!")
        
    def _setup_visualization(self):
        """Set up the visualization system."""
        # Create figure and axis
        self.fig, self.ax = plt.subplots(figsize=(14, 10))
        self.fig.suptitle('Surgical Robotics Development Environment', fontsize=16)
        
        # Set up subplots
        gs = self.fig.add_gridspec(2, 3, height_ratios=[2, 1])
        
        # Main surgical environment view
        self.ax_env = self.fig.add_subplot(gs[0, :2])
        self.ax_env.set_title('Surgical Environment')
        
        # Computer vision results
        self.ax_cv = self.fig.add_subplot(gs[0, 2])
        self.ax_cv.set_title('Computer Vision')
        
        # Robot control panel
        self.ax_control = self.fig.add_subplot(gs[1, 0])
        self.ax_control.set_title('Robot Control')
        
        # Patient monitoring
        self.ax_patient = self.fig.add_subplot(gs[1, 1])
        self.ax_patient.set_title('Patient Monitoring')
        
        # System status
        self.ax_status = self.fig.add_subplot(gs[1, 2])
        self.ax_status.set_title('System Status')
        
        # Set up animation
        self.animation = FuncAnimation(
            self.fig, self._update_visualization, 
            interval=100, blit=False
        )
        
        plt.tight_layout()
        
    def _update_visualization(self, frame):
        """Update the visualization for animation."""
        if not self.is_running:
            return
            
        # Clear all axes
        for ax in [self.ax_env, self.ax_cv, self.ax_control, self.ax_patient, self.ax_status]:
            ax.clear()
            
        # Update surgical environment view
        self._update_environment_view()
        
        # Update computer vision view
        self._update_computer_vision_view()
        
        # Update control panel
        self._update_control_panel()
        
        # Update patient monitoring
        self._update_patient_monitoring()
        
        # Update system status
        self._update_system_status()
        
        # Set titles
        self.ax_env.set_title('Surgical Environment')
        self.ax_cv.set_title('Computer Vision')
        self.ax_control.set_title('Robot Control')
        self.ax_patient.set_title('Patient Monitoring')
        self.ax_status.set_title('System Status')
        
    def _update_environment_view(self):
        """Update the surgical environment visualization."""
        # Get current environment state
        env_state = self.surgical_env.get_environment_state()
        
        # Draw the environment
        self.surgical_env._draw_environment(self.ax_env)
        
        # Add status information
        status_text = f"Time: {env_state['time']:.2f}s\n"
        status_text += f"Running: {env_state['is_running']}\n"
        status_text += f"Emergency Stop: {env_state['emergency_stop']}"
        
        self.ax_env.text(0.02, 0.98, status_text, transform=self.ax_env.transAxes,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
    def _update_computer_vision_view(self):
        """Update the computer vision visualization."""
        if hasattr(self.computer_vision, 'processed_frame') and self.computer_vision.processed_frame is not None:
            # Convert BGR to RGB for matplotlib
            frame_rgb = cv2.cvtColor(self.computer_vision.processed_frame, cv2.COLOR_BGR2RGB)
            
            # Resize for display
            height, width = frame_rgb.shape[:2]
            if height > 300 or width > 400:
                scale = min(300/height, 400/width)
                new_height, new_width = int(height * scale), int(width * scale)
                frame_rgb = cv2.resize(frame_rgb, (new_width, new_height))
                
            self.ax_cv.imshow(frame_rgb)
            self.ax_cv.axis('off')
            
            # Add CV results summary
            if hasattr(self.computer_vision, 'detection_results'):
                results = self.computer_vision.detection_results
                summary_text = "CV Results:\n"
                
                if 'tissue_recognition' in results:
                    for tissue, data in results['tissue_recognition'].items():
                        summary_text += f"{tissue}: {data['probability']:.2f}\n"
                        
                if 'instrument_detection' in results:
                    summary_text += f"Instruments: {len(results['instrument_detection'])}\n"
                    
                self.ax_cv.text(0.02, 0.98, summary_text, transform=self.ax_cv.transAxes,
                               verticalalignment='top', fontsize=8,
                               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        else:
            # Show placeholder
            self.ax_cv.text(0.5, 0.5, 'No CV Data\nAvailable', 
                           transform=self.ax_cv.transAxes, ha='center', va='center')
            self.ax_cv.axis('off')
            
    def _update_control_panel(self):
        """Update the robot control panel."""
        robot_state = self.surgical_env.surgical_robot.get_state()
        
        # Robot joint angles
        joint_text = "Robot Joints:\n"
        for i, angle in enumerate(robot_state['joint_angles']):
            joint_text += f"J{i+1}: {np.degrees(angle):.1f}°\n"
            
        # End effector position
        pos = robot_state['end_effector_position']
        joint_text += f"\nEnd Effector:\n"
        joint_text += f"X: {pos[0]:.3f}m\n"
        joint_text += f"Y: {pos[1]:.3f}m\n"
        joint_text += f"Z: {pos[2]:.3f}m\n"
        
        # Force information
        force = self.surgical_env.surgical_robot.get_current_force()
        joint_text += f"\nForce: {force:.2f}N"
        
        self.ax_control.text(0.02, 0.98, joint_text, transform=self.ax_control.transAxes,
                            verticalalignment='top', fontsize=8,
                            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # Control mode
        self.ax_control.text(0.02, 0.02, f"Mode: {self.control_mode}", 
                            transform=self.ax_control.transAxes, fontsize=10, weight='bold')
        
    def _update_patient_monitoring(self):
        """Update the patient monitoring display."""
        patient_state = self.surgical_env.patient.get_state()
        
        # Vital signs
        vitals = patient_state['vital_signs']
        vital_text = "Patient Vitals:\n"
        vital_text += f"HR: {vitals['heart_rate']:.0f} bpm\n"
        vital_text += f"BP: {vitals['blood_pressure']:.0f} mmHg\n"
        vital_text += f"SpO2: {vitals['oxygen_saturation']:.1f}%\n"
        vital_text += f"Temp: {vitals['temperature']:.1f}°C\n"
        
        # Patient info
        vital_text += f"\nPatient Info:\n"
        vital_text += f"Height: {self.surgical_env.patient.height}m\n"
        vital_text += f"Weight: {self.surgical_env.patient.weight}kg\n"
        vital_text += f"Age: {self.surgical_env.patient.age}y"
        
        self.ax_patient.text(0.02, 0.98, vital_text, transform=self.ax_patient.transAxes,
                            verticalalignment='top', fontsize=8,
                            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
        
    def _update_system_status(self):
        """Update the system status display."""
        # Performance metrics
        cv_metrics = self.computer_vision.get_performance_metrics()
        
        status_text = "System Status:\n"
        status_text += f"CV FPS: {cv_metrics['fps']:.1f}\n"
        status_text += f"CV Accuracy: {cv_metrics['detection_accuracy']:.1%}\n"
        status_text += f"Processing Time: {cv_metrics['avg_processing_time']*1000:.1f}ms\n"
        
        # Safety status
        env_state = self.surgical_env.get_environment_state()
        status_text += f"\nSafety Status:\n"
        status_text += f"Emergency Stop: {env_state['emergency_stop']}\n"
        status_text += f"Collision Risk: {'LOW' if not env_state['emergency_stop'] else 'HIGH'}\n"
        
        # Simulation info
        status_text += f"\nSimulation:\n"
        status_text += f"Speed: {self.simulation_speed}x\n"
        status_text += f"Running: {self.is_running}"
        
        self.ax_status.text(0.02, 0.98, status_text, transform=self.ax_status.transAxes,
                           verticalalignment='top', fontsize=8,
                           bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
    def _main_loop(self):
        """Main application loop."""
        print("Entering main loop...")
        print("Press 'q' to quit, 'h' for help")
        
        try:
            while self.is_running:
                # Update simulation
                self.surgical_env.update(self.surgical_env.time_step * self.simulation_speed)
                
                # Process computer vision (simulate camera input)
                if self.computer_vision and self.surgical_env.is_running:
                    # Create synthetic camera frame from environment
                    camera_frame = self._generate_camera_frame()
                    
                    # Process with computer vision
                    cv_results = self.computer_vision.process_frame(camera_frame)
                    
                    # Use CV results for robot control (if in autonomous mode)
                    if self.control_mode == 'autonomous':
                        self._autonomous_control(cv_results)
                        
                # Log data
                self._log_data()
                
                # Auto-save
                if time.time() - self.last_save_time > self.auto_save_interval:
                    self._save_data()
                    self.last_save_time = time.time()
                    
                # Handle user input
                if self._handle_user_input():
                    break
                    
                # Small delay
                time.sleep(0.01)
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"Error in main loop: {e}")
        finally:
            self.stop()
            
    def _generate_camera_frame(self) -> np.ndarray:
        """
        Generate a synthetic camera frame from the surgical environment.
        
        Returns:
            Synthetic camera frame
        """
        # Create a frame based on environment state
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Get environment state
        env_state = self.surgical_env.get_environment_state()
        robot_state = env_state['robot_state']
        patient_state = env_state['patient_state']
        
        # Draw robot (simplified)
        robot_pos = robot_state['end_effector_position']
        robot_x = int((robot_pos[0] / self.surgical_env.room_size[0]) * frame.shape[1])
        robot_y = int((robot_pos[1] / self.surgical_env.room_size[1]) * frame.shape[0])
        
        cv2.circle(frame, (robot_x, robot_y), 20, (0, 255, 0), -1)
        cv2.putText(frame, 'ROBOT', (robot_x - 30, robot_y + 40),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Draw patient (simplified)
        patient_pos = patient_state['position']
        patient_x = int((patient_pos[0] / self.surgical_env.room_size[0]) * frame.shape[1])
        patient_y = int((patient_pos[1] / self.surgical_env.room_size[1]) * frame.shape[0])
        
        cv2.rectangle(frame, (patient_x - 40, patient_y - 60), (patient_x + 40, patient_y + 60),
                     (255, 255, 255), -1)
        cv2.putText(frame, 'PATIENT', (patient_x - 40, patient_y + 80),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Add some noise and texture
        noise = np.random.randint(0, 30, frame.shape, dtype=np.uint8)
        frame = cv2.add(frame, noise)
        
        return frame
        
    def _autonomous_control(self, cv_results: Dict[str, Any]):
        """
        Autonomous robot control based on computer vision results.
        
        Args:
            cv_results: Computer vision detection results
        """
        # Simple autonomous behavior for demonstration
        # In practice, this would use sophisticated AI planning algorithms
        
        if 'tissue_recognition' in cv_results:
            # Avoid certain tissue types
            for tissue_type, tissue_data in cv_results['tissue_recognition'].items():
                if tissue_type == 'blood_vessel' and tissue_data['probability'] > 0.8:
                    # Move away from blood vessels
                    current_pos = self.surgical_env.surgical_robot.end_effector_position
                    safe_pos = current_pos + np.array([0.1, 0.1, 0])
                    self._move_robot_to_position(safe_pos)
                    
        if 'instrument_detection' in cv_results:
            # Track surgical instruments
            for instrument in cv_results['instrument_detection']:
                if instrument['type'] == 'scalpel' and instrument['confidence'] > 0.8:
                    # Follow scalpel
                    instrument_pos = np.array(instrument['position'])
                    target_pos = instrument_pos + np.array([0.05, 0.05, 0])
                    self._move_robot_to_position(target_pos)
                    
    def _move_robot_to_position(self, target_pos: np.ndarray):
        """
        Move robot to target position.
        
        Args:
            target_pos: Target position [x, y, z]
        """
        # Simple proportional control
        current_pos = self.surgical_env.surgical_robot.end_effector_position
        error = target_pos - current_pos
        
        # Calculate joint velocities (simplified)
        kp = 1.0
        joint_velocities = kp * error[:3]  # Only use first 3 joints for position
        
        # Set robot velocities
        self.surgical_env.surgical_robot.set_joint_velocities(joint_velocities)
        
    def _handle_user_input(self) -> bool:
        """
        Handle user input and return True if should quit.
        
        Returns:
            True if should quit, False otherwise
        """
        # This is a simplified input handler
        # In practice, you might want to use a proper GUI framework
        
        # Check for matplotlib key events
        if self.fig.canvas.manager:
            # Handle key presses
            pass
            
        return False
        
    def _log_data(self):
        """Log current system data."""
        timestamp = time.time()
        
        # Get current states
        env_state = self.surgical_env.get_environment_state()
        cv_metrics = self.computer_vision.get_performance_metrics()
        
        # Create log entry
        log_entry = {
            'timestamp': timestamp,
            'environment_state': env_state,
            'computer_vision_metrics': cv_metrics,
            'control_mode': self.control_mode,
            'simulation_speed': self.simulation_speed
        }
        
        self.log_data.append(log_entry)
        
    def _save_data(self):
        """Save logged data to file."""
        if self.log_data:
            filename = f"surgical_robotics_data_{int(time.time())}.json"
            
            # Convert numpy arrays to lists for JSON serialization
            serializable_data = []
            for entry in self.log_data:
                serializable_entry = {}
                for key, value in entry.items():
                    if isinstance(value, np.ndarray):
                        serializable_entry[key] = value.tolist()
                    elif isinstance(value, dict):
                        serializable_entry[key] = self._make_serializable(value)
                    else:
                        serializable_entry[key] = value
                serializable_data.append(serializable_entry)
                
            try:
                with open(filename, 'w') as f:
                    json.dump(serializable_data, f, indent=2)
                print(f"Data saved to {filename}")
            except Exception as e:
                print(f"Error saving data: {e}")
                
    def _make_serializable(self, obj):
        """Convert numpy objects to serializable types."""
        if isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        else:
            return obj
            
    def emergency_stop(self):
        """Activate emergency stop."""
        print("EMERGENCY STOP ACTIVATED!")
        self.surgical_env.emergency_stop_activated()
        
    def change_control_mode(self, mode: str):
        """
        Change the control mode.
        
        Args:
            mode: New control mode ('manual', 'autonomous', 'semi_autonomous')
        """
        if mode in ['manual', 'autonomous', 'semi_autonomous']:
            self.control_mode = mode
            print(f"Control mode changed to: {mode}")
        else:
            print(f"Invalid control mode: {mode}")
            
    def set_simulation_speed(self, speed: float):
        """
        Set the simulation speed multiplier.
        
        Args:
            speed: Speed multiplier (1.0 = real-time, 2.0 = 2x speed, etc.)
        """
        if speed > 0:
            self.simulation_speed = speed
            print(f"Simulation speed set to: {speed}x")
        else:
            print("Simulation speed must be positive")


def main():
    """Main entry point for the application."""
    parser = argparse.ArgumentParser(description='Surgical Robotics Development Environment')
    parser.add_argument('--config', '-c', type=str, help='Configuration file path')
    parser.add_argument('--headless', action='store_true', help='Run without GUI')
    
    args = parser.parse_args()
    
    # Create and start application
    app = SurgicalRoboticsApp(config_file=args.config)
    
    try:
        if args.headless:
            print("Running in headless mode...")
            # Run without visualization
            app.surgical_env.start_simulation()
            app.is_running = True
            
            # Run for a fixed time
            start_time = time.time()
            while time.time() - start_time < 30:  # Run for 30 seconds
                app.surgical_env.update(app.surgical_env.time_step)
                time.sleep(0.01)
                
            app.stop()
        else:
            # Run with GUI
            app.start()
            
    except KeyboardInterrupt:
        print("\nApplication interrupted by user")
        app.stop()
    except Exception as e:
        print(f"Application error: {e}")
        app.stop()
        sys.exit(1)


if __name__ == "__main__":
    main() 