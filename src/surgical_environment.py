"""
Surgical Environment Simulation
==============================

This module provides a simulation environment for surgical robotics research,
including operating room setup, surgical robot, and patient models.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from transforms3d.axangles import axangle2mat
# from transforms3d.quaternions import quat_from_axangle  # Not used in this implementation
import cv2
from typing import List, Tuple, Optional, Dict
import time


class SurgicalEnvironment:
    """
    Main surgical environment simulation class.
    
    This class provides a complete operating room simulation including:
    - Operating room layout and equipment
    - Surgical robot with multiple degrees of freedom
    - Patient model with anatomical structures
    - Real-time visualization and interaction
    """
    
    def __init__(self, room_size: Tuple[float, float] = (10.0, 8.0)):
        """
        Initialize the surgical environment.
        
        Args:
            room_size: Dimensions of the operating room (width, length) in meters
        """
        self.room_size = room_size
        self.time_step = 0.01  # 10ms time step
        self.current_time = 0.0
        
        # Operating room components
        self.operating_table = None
        self.surgical_robot = None
        self.patient = None
        self.equipment = {}
        self.lighting = {}
        
        # Simulation state
        self.is_running = False
        self.emergency_stop = False
        
        # Initialize components
        self._setup_operating_room()
        self._setup_surgical_robot()
        self._setup_patient()
        self._setup_equipment()
        self._setup_lighting()
        
    def _setup_operating_room(self):
        """Set up the basic operating room layout."""
        # Operating table position (center of room)
        table_pos = (self.room_size[0] / 2, self.room_size[1] / 2)
        table_size = (2.0, 0.8)  # 2m x 0.8m table
        
        self.operating_table = {
            'position': table_pos,
            'size': table_size,
            'height': 1.0,  # 1m height
            'material': 'stainless_steel'
        }
        
    def _setup_surgical_robot(self):
        """Initialize the surgical robot system."""
        # Robot base position (near operating table)
        base_pos = (self.room_size[0] / 2 - 1.5, self.room_size[1] / 2)
        
        self.surgical_robot = SurgicalRobot(
            base_position=base_pos,
            num_joints=6,  # 6-DOF robot
            joint_limits=(-np.pi, np.pi),
            max_velocity=0.1,  # 10cm/s max velocity
            max_force=50.0     # 50N max force
        )
        
    def _setup_patient(self):
        """Initialize the patient model."""
        # Patient position (on operating table)
        patient_pos = self.operating_table['position']
        
        self.patient = Patient(
            position=patient_pos,
            height=1.7,  # 1.7m height
            weight=70.0, # 70kg weight
            age=45       # 45 years old
        )
        
    def _setup_equipment(self):
        """Set up surgical equipment and instruments."""
        # Surgical instruments tray
        tray_pos = (self.room_size[0] / 2 + 1.0, self.room_size[1] / 2)
        self.equipment['instrument_tray'] = {
            'position': tray_pos,
            'instruments': ['scalpel', 'forceps', 'scissors', 'retractor'],
            'sterile': True
        }
        
        # Monitor for surgical guidance
        monitor_pos = (self.room_size[0] / 2, self.room_size[1] / 2 + 2.0)
        self.equipment['monitor'] = {
            'position': monitor_pos,
            'size': (0.6, 0.4),  # 60cm x 40cm
            'resolution': (1920, 1080)
        }
        
        # Emergency equipment
        crash_cart_pos = (self.room_size[0] - 1.0, self.room_size[1] - 1.0)
        self.equipment['crash_cart'] = {
            'position': crash_cart_pos,
            'equipment': ['defibrillator', 'medications', 'airway_equipment'],
            'accessible': True
        }
        
    def _setup_lighting(self):
        """Set up surgical lighting system."""
        # Main surgical light above operating table
        main_light_pos = (self.room_size[0] / 2, self.room_size[1] / 2, 3.0)
        self.lighting['main_surgical_light'] = {
            'position': main_light_pos,
            'intensity': 100000,  # 100k lux
            'color_temp': 4000,   # 4000K (neutral white)
            'beam_angle': 30      # 30 degree beam
        }
        
        # Ambient lighting
        self.lighting['ambient'] = {
            'intensity': 500,     # 500 lux
            'color_temp': 3500    # 3500K (warm white)
        }
        
    def start_simulation(self):
        """Start the surgical simulation."""
        self.is_running = True
        self.emergency_stop = False
        print("Surgical simulation started.")
        
    def stop_simulation(self):
        """Stop the surgical simulation."""
        self.is_running = False
        print("Surgical simulation stopped.")
        
    def emergency_stop_activated(self):
        """Activate emergency stop."""
        self.emergency_stop = True
        self.is_running = False
        self.surgical_robot.emergency_stop()
        print("EMERGENCY STOP ACTIVATED!")
        
    def update(self, dt: float):
        """
        Update the simulation for one time step.
        
        Args:
            dt: Time step in seconds
        """
        if not self.is_running or self.emergency_stop:
            return
            
        self.current_time += dt
        
        # Update robot
        self.surgical_robot.update(dt)
        
        # Update patient
        self.patient.update(dt)
        
        # Check for safety violations
        self._check_safety_violations()
        
    def _check_safety_violations(self):
        """Check for safety violations and take appropriate action."""
        # Check robot-patient collision
        if self.surgical_robot.check_collision(self.patient):
            print("WARNING: Robot-patient collision detected!")
            self.emergency_stop_activated()
            
        # Check force limits
        if self.surgical_robot.get_current_force() > self.surgical_robot.max_force:
            print("WARNING: Force limit exceeded!")
            self.emergency_stop_activated()
            
    def get_environment_state(self) -> Dict:
        """Get the current state of the surgical environment."""
        return {
            'time': self.current_time,
            'robot_state': self.surgical_robot.get_state(),
            'patient_state': self.patient.get_state(),
            'emergency_stop': self.emergency_stop,
            'is_running': self.is_running
        }
        
    def visualize(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Visualize the surgical environment.
        
        Args:
            figsize: Figure size for visualization
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Draw room boundaries
        ax.add_patch(Rectangle((0, 0), self.room_size[0], self.room_size[1], 
                              fill=False, color='black', linewidth=2))
        
        # Draw operating table
        table = self.operating_table
        ax.add_patch(Rectangle((table['position'][0] - table['size'][0]/2,
                               table['position'][1] - table['size'][1]/2),
                              table['size'][0], table['size'][1],
                              fill=True, color='silver', alpha=0.7))
        
        # Draw surgical robot
        self.surgical_robot.visualize(ax)
        
        # Draw patient
        self.patient.visualize(ax)
        
        # Draw equipment
        for name, equip in self.equipment.items():
            if 'position' in equip:
                ax.plot(equip['position'][0], equip['position'][1], 'ko', markersize=8)
                ax.text(equip['position'][0], equip['position'][1] + 0.2, name,
                       ha='center', va='bottom', fontsize=8)
        
        # Set plot properties
        ax.set_xlim(-0.5, self.room_size[0] + 0.5)
        ax.set_ylim(-0.5, self.room_size[1] + 0.5)
        ax.set_aspect('equal')
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.set_title('Surgical Environment Simulation')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig, ax


class SurgicalRobot:
    """Surgical robot with multiple degrees of freedom."""
    
    def __init__(self, base_position: Tuple[float, float], num_joints: int,
                 joint_limits: Tuple[float, float], max_velocity: float, max_force: float):
        """
        Initialize the surgical robot.
        
        Args:
            base_position: Base position of the robot
            num_joints: Number of joints (degrees of freedom)
            joint_limits: Joint angle limits (min, max) in radians
            max_velocity: Maximum joint velocity in m/s
            max_force: Maximum force in Newtons
        """
        self.base_position = np.array(base_position)
        self.num_joints = num_joints
        self.joint_limits = joint_limits
        self.max_velocity = max_velocity
        self.max_force = max_force
        
        # Joint states
        self.joint_angles = np.zeros(num_joints)
        self.joint_velocities = np.zeros(num_joints)
        self.joint_forces = np.zeros(num_joints)
        
        # Robot dimensions
        self.link_lengths = [0.3, 0.25, 0.25, 0.2, 0.15, 0.1]  # Link lengths in meters
        
        # End effector
        self.end_effector_position = np.array([0.0, 0.0, 0.0])
        self.end_effector_orientation = np.eye(3)
        
        # Safety
        self.emergency_stop_active = False
        
    def update(self, dt: float):
        """Update robot state for one time step."""
        if self.emergency_stop_active:
            return
            
        # Update joint angles based on velocities
        self.joint_angles += self.joint_velocities * dt
        
        # Apply joint limits
        self.joint_angles = np.clip(self.joint_angles, 
                                   self.joint_limits[0], self.joint_limits[1])
        
        # Update end effector position and orientation
        self._update_end_effector()
        
    def _update_end_effector(self):
        """Update end effector position and orientation using forward kinematics."""
        # Simple forward kinematics for demonstration
        # In a real implementation, this would use proper DH parameters
        
        # Calculate end effector position
        x = self.base_position[0]
        y = self.base_position[1]
        z = 0.0
        
        for i, (angle, length) in enumerate(zip(self.joint_angles, self.link_lengths)):
            if i < 3:  # First 3 joints affect position
                x += length * np.cos(angle)
                y += length * np.sin(angle)
                z += length * np.sin(angle) * 0.1  # Small Z component
                
        self.end_effector_position = np.array([x, y, z])
        
        # Calculate orientation (simplified)
        total_rotation = np.eye(3)
        for angle in self.joint_angles:
            rotation_matrix = axangle2mat([0, 0, 1], angle)
            total_rotation = total_rotation @ rotation_matrix
            
        self.end_effector_orientation = total_rotation
        
    def set_joint_velocities(self, velocities: np.ndarray):
        """Set joint velocities."""
        if self.emergency_stop_active:
            return
            
        # Limit velocities
        velocities = np.clip(velocities, -self.max_velocity, self.max_velocity)
        self.joint_velocities = velocities
        
    def set_joint_targets(self, target_angles: np.ndarray):
        """Set target joint angles and calculate velocities to reach them."""
        if self.emergency_stop_active:
            return
            
        # Simple proportional control
        kp = 2.0  # Proportional gain
        errors = target_angles - self.joint_angles
        self.joint_velocities = kp * errors
        
        # Limit velocities
        self.joint_velocities = np.clip(self.joint_velocities, 
                                       -self.max_velocity, self.max_velocity)
        
    def get_current_force(self) -> float:
        """Get the current force at the end effector."""
        return np.linalg.norm(self.joint_forces)
        
    def emergency_stop(self):
        """Activate emergency stop."""
        self.emergency_stop_active = True
        self.joint_velocities = np.zeros(self.num_joints)
        self.joint_forces = np.zeros(self.num_joints)
        
    def check_collision(self, patient) -> bool:
        """Check for collision with patient."""
        # Simple collision detection
        patient_pos = np.array(patient.position)
        distance = np.linalg.norm(self.end_effector_position[:2] - patient_pos)
        return distance < 0.1  # 10cm collision threshold
        
    def get_state(self) -> Dict:
        """Get current robot state."""
        return {
            'joint_angles': self.joint_angles.copy(),
            'joint_velocities': self.joint_velocities.copy(),
            'joint_forces': self.joint_forces.copy(),
            'end_effector_position': self.end_effector_position.copy(),
            'end_effector_orientation': self.end_effector_orientation.copy(),
            'emergency_stop': self.emergency_stop_active
        }
        
    def visualize(self, ax):
        """Visualize the robot on the given matplotlib axis."""
        # Draw robot base
        ax.plot(self.base_position[0], self.base_position[1], 'ko', markersize=12)
        ax.text(self.base_position[0], self.base_position[1] - 0.3, 'ROBOT',
               ha='center', va='top', fontsize=10, weight='bold')
        
        # Draw robot links
        current_pos = self.base_position.copy()
        for i, (angle, length) in enumerate(zip(self.joint_angles, self.link_lengths)):
            if i < 3:  # Only draw first 3 links for 2D visualization
                next_pos = current_pos + length * np.array([np.cos(angle), np.sin(angle)])
                ax.plot([current_pos[0], next_pos[0]], [current_pos[1], next_pos[1]], 
                       'b-', linewidth=3)
                ax.plot(next_pos[0], next_pos[1], 'bo', markersize=8)
                current_pos = next_pos
        
        # Draw end effector
        ax.plot(self.end_effector_position[0], self.end_effector_position[1], 
               'ro', markersize=10, label='End Effector')


class Patient:
    """Patient model for surgical simulation."""
    
    def __init__(self, position: Tuple[float, float], height: float, weight: float, age: int):
        """
        Initialize the patient model.
        
        Args:
            position: Patient position on operating table
            height: Patient height in meters
            weight: Patient weight in kilograms
            age: Patient age in years
        """
        self.position = np.array(position)
        self.height = height
        self.weight = weight
        self.age = age
        
        # Vital signs
        self.heart_rate = 75.0      # beats per minute
        self.blood_pressure = 120.0 # systolic mmHg
        self.oxygen_saturation = 98.0  # percentage
        self.temperature = 37.0     # Celsius
        
        # Anatomical landmarks
        self.anatomical_landmarks = self._setup_anatomical_landmarks()
        
        # Tissue properties
        self.tissue_properties = {
            'skin': {'elasticity': 0.8, 'density': 1.1, 'thickness': 0.002},
            'muscle': {'elasticity': 0.6, 'density': 1.05, 'thickness': 0.02},
            'bone': {'elasticity': 0.9, 'density': 1.8, 'thickness': 0.005}
        }
        
    def _setup_anatomical_landmarks(self) -> Dict:
        """Set up anatomical landmarks for surgical guidance."""
        landmarks = {}
        
        # Head
        landmarks['head'] = self.position + np.array([0, 0.3])
        
        # Torso
        landmarks['chest'] = self.position
        landmarks['abdomen'] = self.position + np.array([0, -0.2])
        
        # Extremities
        landmarks['left_arm'] = self.position + np.array([-0.4, 0.1])
        landmarks['right_arm'] = self.position + np.array([0.4, 0.1])
        landmarks['left_leg'] = self.position + np.array([-0.2, -0.5])
        landmarks['right_leg'] = self.position + np.array([0.2, -0.5])
        
        return landmarks
        
    def update(self, dt: float):
        """Update patient state for one time step."""
        # Simulate slight variations in vital signs
        self.heart_rate += np.random.normal(0, 0.1) * dt
        self.blood_pressure += np.random.normal(0, 0.05) * dt
        self.oxygen_saturation += np.random.normal(0, 0.01) * dt
        self.temperature += np.random.normal(0, 0.001) * dt
        
        # Keep vital signs within reasonable bounds
        self.heart_rate = np.clip(self.heart_rate, 60, 100)
        self.blood_pressure = np.clip(self.blood_pressure, 90, 140)
        self.oxygen_saturation = np.clip(self.oxygen_saturation, 95, 100)
        self.temperature = np.clip(self.temperature, 36.5, 37.5)
        
    def get_state(self) -> Dict:
        """Get current patient state."""
        return {
            'position': self.position.copy(),
            'vital_signs': {
                'heart_rate': self.heart_rate,
                'blood_pressure': self.blood_pressure,
                'oxygen_saturation': self.oxygen_saturation,
                'temperature': self.temperature
            },
            'anatomical_landmarks': self.anatomical_landmarks.copy()
        }
        
    def visualize(self, ax):
        """Visualize the patient on the given matplotlib axis."""
        # Draw patient outline
        patient_width = 0.5
        patient_length = 1.8
        
        # Patient body
        ax.add_patch(Rectangle((self.position[0] - patient_width/2,
                               self.position[1] - patient_length/2),
                              patient_width, patient_length,
                              fill=True, color='lightblue', alpha=0.7))
        
        # Patient head
        head_radius = 0.15
        ax.add_patch(Circle((self.position[0], self.position[1] + patient_length/2 + head_radius),
                           head_radius, fill=True, color='peachpuff'))
        
        # Anatomical landmarks
        for name, pos in self.anatomical_landmarks.items():
            ax.plot(pos[0], pos[1], 'g*', markersize=8)
            ax.text(pos[0], pos[1] + 0.05, name.replace('_', '\n'),
                   ha='center', va='bottom', fontsize=6)
        
        # Patient label
        ax.text(self.position[0], self.position[1] + patient_length/2 + 0.4, 'PATIENT',
               ha='center', va='bottom', fontsize=10, weight='bold')


if __name__ == "__main__":
    # Test the surgical environment
    env = SurgicalEnvironment()
    
    # Start simulation
    env.start_simulation()
    
    # Run for a few seconds
    for i in range(100):
        env.update(0.01)
        time.sleep(0.01)
    
    # Visualize
    fig, ax = env.visualize()
    plt.show() 