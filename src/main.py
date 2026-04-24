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
from visualization import VisualizationManager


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
    
    def __init__(self, config_file: Optional[str] = "config/default.json"):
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
        
        self.visualization_manager = VisualizationManager(self.config)

        # Application state
        self.is_running = False
        self.simulation_speed = self.config.get('simulation_speed', 1.0)
        self.auto_save_interval = self.config.get('auto_save_interval', 60)  # seconds
        
        # Data logging
        self.log_data = []
        self.last_save_time = time.time()
        
        # Visualization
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
        if config_file:
            try:
                with open(config_file, 'r') as f:
                    config = json.load(f)
                print(f"Configuration loaded from {config_file}")
                return config
            except Exception as e:
                print(f"Warning: Could not load config file {config_file}: {e}")
                print("Using default configuration")

        return {}
        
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
        self.visualization_manager.close()
            
        print("Application stopped successfully!")
        
    def _setup_visualization(self):
        """Set up the visualization system."""
        self.visualization_manager.setup_main_visualization()
        self.animation = FuncAnimation(
            self.visualization_manager.fig, self._update_visualization,
            interval=100, blit=False
        )

    def _update_visualization(self, frame):
        """Update the visualization for animation."""
        if not self.is_running:
            return

        app_state = {
            'env': self.surgical_env,
            'env_state': self.surgical_env.get_environment_state(),
            'cv': self.computer_vision,
            'cv_metrics': self.computer_vision.get_performance_metrics(),
            'control_mode': self.control_mode,
            'sim_speed': self.simulation_speed,
            'is_running': self.is_running,
        }
        self.visualization_manager.update_visualization(app_state)
        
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
                    
                    # Create visualization frame
                    self.computer_vision.processed_frame = self.visualization_manager.create_cv_visualization_frame(
                        camera_frame, cv_results
                    )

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
        Generate a more realistic synthetic camera frame.
        """
        # Enhanced frame generation
        frame = np.full((480, 640, 3), (100, 140, 120), dtype=np.uint8)  # Surgical green background

        # Get states
        env_state = self.surgical_env.get_environment_state()
        robot_state = env_state['robot_state']
        patient_state = env_state['patient_state']

        # Draw patient with more detail
        p_pos = patient_state['position']
        p_x = int((p_pos[0] / self.surgical_env.room_size[0]) * frame.shape[1])
        p_y = int((p_pos[1] / self.surgical_env.room_size[1]) * frame.shape[0])
        
        # Skin-like ellipse for patient body
        cv2.ellipse(frame, (p_x, p_y), (80, 120), 0, 0, 360, (180, 210, 240), -1)
        # Add some texture to patient skin
        noise = np.random.randint(-10, 10, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        # Draw robot with more detail
        r_pos = robot_state['end_effector_position']
        r_x = int((r_pos[0] / self.surgical_env.room_size[0]) * frame.shape[1])
        r_y = int((r_pos[1] / self.surgical_env.room_size[1]) * frame.shape[0])
        
        # Metallic-looking robot arm
        cv2.circle(frame, (r_x, r_y), 15, (192, 192, 192), -1)
        cv2.circle(frame, (r_x, r_y), 15, (128, 128, 128), 2)
        cv2.putText(frame, 'ROBOT', (r_x - 30, r_y + 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

        # Add simulated surgical instruments
        for i, instrument in enumerate(self.surgical_env.equipment.get('instrument_tray', {}).get('instruments', [])):
            i_x = p_x + (i - 1.5) * 50
            i_y = p_y + 150
            cv2.rectangle(frame, (int(i_x), int(i_y)), (int(i_x) + 10, int(i_y) + 40), (200, 200, 200), -1)
            cv2.putText(frame, instrument, (int(i_x) - 10, int(i_y) + 55),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 220), 1)
        
        # Add blood vessel-like structures
        for _ in range(3):
            start_point = (np.random.randint(p_x - 50, p_x + 50), np.random.randint(p_y - 80, p_y + 80))
            end_point = (np.random.randint(p_x - 50, p_x + 50), np.random.randint(p_y - 80, p_y + 80))
            cv2.line(frame, start_point, end_point, (0, 0, 180), 2)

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