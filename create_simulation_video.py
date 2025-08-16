#!/usr/bin/env python3
"""
Simulation Video Creator for Surgical Robotics
=============================================

This script creates a high-quality video demonstration of the surgical robotics
simulation system, showcasing all major features and capabilities.
"""

import sys
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Circle
import cv2
from typing import List, Tuple, Optional
import os

# Add src to path
sys.path.append('src')

def create_simulation_video(output_file: str = "surgical_robotics_demo.mp4", 
                           duration: int = 30, fps: int = 30):
    """
    Create a simulation video demonstrating the surgical robotics system.
    
    Args:
        output_file: Output video file path
        duration: Video duration in seconds
        fps: Frames per second
    """
    print(f"Creating simulation video: {output_file}")
    print(f"Duration: {duration} seconds, FPS: {fps}")
    
    # Import our modules
    from surgical_environment import SurgicalEnvironment
    from computer_vision import SurgicalComputerVision
    
    # Create components
    env = SurgicalEnvironment()
    cv_system = SurgicalComputerVision()
    
    # Start simulation
    env.start_simulation()
    
    # Set up video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_file, fourcc, fps, (1280, 720))
    
    # Calculate total frames
    total_frames = duration * fps
    frame_time = 1.0 / fps
    
    print("Starting video recording...")
    
    try:
        for frame_num in range(total_frames):
            # Update simulation
            env.update(frame_time)
            
            # Generate camera frame
            camera_frame = generate_camera_frame(env, cv_system)
            
            # Process with computer vision
            cv_results = cv_system.process_frame(camera_frame)
            
            # Create visualization frame
            vis_frame = create_visualization_frame(env, cv_system, cv_results, frame_num, total_frames)
            
            # Write frame to video
            video_writer.write(vis_frame)
            
            # Progress indicator
            if frame_num % fps == 0:
                progress = (frame_num / total_frames) * 100
                print(f"Progress: {progress:.1f}% ({frame_num}/{total_frames} frames)")
                
    except Exception as e:
        print(f"Error during video creation: {e}")
    finally:
        # Clean up
        video_writer.release()
        env.stop_simulation()
        print(f"Video saved to: {output_file}")
        
def generate_camera_frame(env, cv_system):
    """Generate a synthetic camera frame from the surgical environment."""
    # Create a frame based on environment state
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Get environment state
    env_state = env.get_environment_state()
    robot_state = env_state['robot_state']
    patient_state = env_state['patient_state']
    
    # Draw robot (simplified)
    robot_pos = robot_state['end_effector_position']
    robot_x = int((robot_pos[0] / env.room_size[0]) * frame.shape[1])
    robot_y = int((robot_pos[1] / env.room_size[1]) * frame.shape[0])
    
    # Ensure coordinates are within frame bounds
    robot_x = max(20, min(frame.shape[1] - 20, robot_x))
    robot_y = max(20, min(frame.shape[0] - 40, robot_y))
    
    cv2.circle(frame, (robot_x, robot_y), 20, (0, 255, 0), -1)
    cv2.putText(frame, 'ROBOT', (robot_x - 30, robot_y + 40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Draw patient (simplified)
    patient_pos = patient_state['position']
    patient_x = int((patient_pos[0] / env.room_size[0]) * frame.shape[1])
    patient_y = int((patient_pos[1] / env.room_size[1]) * frame.shape[0])
    
    # Ensure coordinates are within frame bounds
    patient_x = max(40, min(frame.shape[1] - 40, patient_x))
    patient_y = max(60, min(frame.shape[0] - 80, patient_y))
    
    cv2.rectangle(frame, (patient_x - 40, patient_y - 60), (patient_x + 40, patient_y + 60),
                 (255, 255, 255), -1)
    cv2.putText(frame, 'PATIENT', (patient_x - 40, patient_y + 80),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Add some noise and texture
    noise = np.random.randint(0, 30, frame.shape, dtype=np.uint8)
    frame = cv2.add(frame, noise)
    
    return frame

def create_visualization_frame(env, cv_system, cv_results, frame_num, total_frames):
    """Create a comprehensive visualization frame for the video."""
    # Create main frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    
    # Calculate time
    time_elapsed = frame_num / total_frames * 30  # 30 second video
    
    # Create sub-frames
    env_frame = create_environment_frame(env, time_elapsed)
    cv_frame = create_computer_vision_frame(cv_system, cv_results)
    control_frame = create_control_frame(env)
    status_frame = create_status_frame(env, cv_system, time_elapsed)
    
    # Arrange sub-frames
    # Top left: Environment (640x360)
    frame[0:360, 0:640] = cv2.resize(env_frame, (640, 360))
    
    # Top right: Computer Vision (640x360)
    frame[0:360, 640:1280] = cv2.resize(cv_frame, (640, 360))
    
    # Bottom left: Control Panel (640x360)
    frame[360:720, 0:640] = cv2.resize(control_frame, (640, 360))
    
    # Bottom right: Status (640x360)
    frame[360:720, 640:1280] = cv2.resize(status_frame, (640, 360))
    
    # Add title and frame counter
    cv2.putText(frame, "Surgical Robotics Simulation", (50, 50),
               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
    
    cv2.putText(frame, f"Frame: {frame_num}/{total_frames} | Time: {time_elapsed:.1f}s", 
               (50, 680), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    
    return frame

def create_environment_frame(env, time_elapsed):
    """Create the surgical environment visualization frame."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    
    # Draw room boundaries
    cv2.rectangle(frame, (20, 20), (620, 340), (255, 255, 255), 2)
    
    # Draw operating table
    table_x, table_y = 320, 180
    cv2.rectangle(frame, (table_x - 80, table_y - 40), (table_x + 80, table_y + 40),
                 (192, 192, 192), -1)
    cv2.putText(frame, "OPERATING TABLE", (table_x - 70, table_y + 60),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Draw surgical robot
    robot_state = env.surgical_robot.get_state()
    robot_pos = robot_state['end_effector_position']
    
    # Map robot position to frame coordinates
    robot_x = int((robot_pos[0] / env.room_size[0]) * 600) + 20
    robot_y = int((robot_pos[1] / env.room_size[1]) * 300) + 20
    
    # Ensure coordinates are within bounds
    robot_x = max(30, min(610, robot_x))
    robot_y = max(30, min(330, robot_y))
    
    # Draw robot base
    cv2.circle(frame, (robot_x - 100, robot_y), 15, (0, 255, 0), -1)
    cv2.putText(frame, "ROBOT", (robot_x - 120, robot_y + 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Draw end effector
    cv2.circle(frame, (robot_x, robot_y), 8, (0, 0, 255), -1)
    
    # Draw robot links (simplified)
    for i in range(3):
        link_length = 30
        angle = robot_state['joint_angles'][i] if i < len(robot_state['joint_angles']) else 0
        next_x = robot_x + int(link_length * np.cos(angle))
        next_y = robot_y + int(link_length * np.sin(angle))
        
        # Ensure coordinates are within bounds
        next_x = max(30, min(610, next_x))
        next_y = max(30, min(330, next_y))
        
        cv2.line(frame, (robot_x, robot_y), (next_x, next_y), (0, 255, 0), 3)
        robot_x, robot_y = next_x, next_y
    
    # Draw patient
    patient_pos = env.patient.position
    patient_x = int((patient_pos[0] / env.room_size[0]) * 600) + 20
    patient_y = int((patient_pos[1] / env.room_size[1]) * 300) + 20
    
    # Ensure coordinates are within bounds
    patient_x = max(40, min(600, patient_x))
    patient_y = max(40, min(300, patient_y))
    
    cv2.rectangle(frame, (patient_x - 30, patient_y - 50), (patient_x + 30, patient_y + 50),
                 (173, 216, 230), -1)
    cv2.putText(frame, "PATIENT", (patient_x - 30, patient_y + 70),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Add title
    cv2.putText(frame, "Surgical Environment", (20, 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    return frame

def create_computer_vision_frame(cv_system, cv_results):
    """Create the computer vision results frame."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    
    # Add title
    cv2.putText(frame, "Computer Vision Results", (20, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Display tissue recognition results
    y_offset = 70
    if 'tissue_recognition' in cv_results:
        cv2.putText(frame, "Tissue Recognition:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_offset += 30
        
        for tissue_type, tissue_data in cv_results['tissue_recognition'].items():
            prob = tissue_data['probability']
            color = (0, 255, 0) if prob > 0.7 else (0, 255, 255) if prob > 0.5 else (0, 165, 255)
            cv2.putText(frame, f"  {tissue_type}: {prob:.2f}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 25
    
    # Display instrument detection results
    if 'instrument_detection' in cv_results:
        cv2.putText(frame, "Instrument Detection:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        y_offset += 30
        
        for instrument in cv_results['instrument_detection']:
            cv2.putText(frame, f"  {instrument['type']}: {instrument['confidence']:.2f}", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
            y_offset += 25
    
    # Display landmark detection results
    if 'landmark_detection' in cv_results:
        cv2.putText(frame, "Landmark Detection:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        y_offset += 30
        
        for landmark in cv_results['landmark_detection']:
            cv2.putText(frame, f"  {landmark['type']}: {landmark['confidence']:.2f}", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            y_offset += 25
    
    # Display vessel segmentation results
    if 'vessel_segmentation' in cv_results:
        cv2.putText(frame, "Vessel Segmentation:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        y_offset += 30
        
        vessel_data = cv_results['vessel_segmentation']
        cv2.putText(frame, f"  Vessels: {vessel_data.get('num_vessels', 0)}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
        y_offset += 25
        
        density = vessel_data.get('vessel_density', 0)
        cv2.putText(frame, f"  Density: {density:.3f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    
    return frame

def create_control_frame(env):
    """Create the robot control panel frame."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    
    # Add title
    cv2.putText(frame, "Robot Control Panel", (20, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Get robot state
    robot_state = env.surgical_robot.get_state()
    
    # Display joint angles
    y_offset = 70
    cv2.putText(frame, "Joint Angles:", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    y_offset += 30
    
    for i, angle in enumerate(robot_state['joint_angles']):
        angle_deg = np.degrees(angle)
        cv2.putText(frame, f"  J{i+1}: {angle_deg:6.1f}°", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        y_offset += 25
    
    # Display end effector position
    y_offset += 10
    pos = robot_state['end_effector_position']
    cv2.putText(frame, "End Effector Position:", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    y_offset += 30
    
    cv2.putText(frame, f"  X: {pos[0]:6.3f} m", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    y_offset += 25
    
    cv2.putText(frame, f"  Y: {pos[1]:6.3f} m", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    y_offset += 25
    
    cv2.putText(frame, f"  Z: {pos[2]:6.3f} m", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Display force information
    y_offset += 10
    force = env.surgical_robot.get_current_force()
    cv2.putText(frame, f"Current Force: {force:.2f} N", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    # Display safety status
    y_offset += 40
    safety_color = (0, 255, 0) if not env.emergency_stop else (0, 0, 255)
    safety_text = "SAFE" if not env.emergency_stop else "EMERGENCY STOP"
    cv2.putText(frame, safety_text, (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, safety_color, 2)
    
    return frame

def create_status_frame(env, cv_system, time_elapsed):
    """Create the system status frame."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    
    # Add title
    cv2.putText(frame, "System Status", (20, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Get performance metrics
    cv_metrics = cv_system.get_performance_metrics()
    
    # Display computer vision metrics
    y_offset = 70
    cv2.putText(frame, "Computer Vision:", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    y_offset += 30
    
    cv2.putText(frame, f"  FPS: {cv_metrics['fps']:.1f}", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    y_offset += 25
    
    cv2.putText(frame, f"  Accuracy: {cv_metrics['detection_accuracy']:.1%}", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    y_offset += 25
    
    cv2.putText(frame, f"  Processing: {cv_metrics['avg_processing_time']*1000:.1f}ms", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    # Display simulation metrics
    y_offset += 40
    cv2.putText(frame, "Simulation:", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    y_offset += 30
    
    env_state = env.get_environment_state()
    cv2.putText(frame, f"  Time: {env_state['time']:.2f}s", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    y_offset += 25
    
    cv2.putText(frame, f"  Running: {env_state['is_running']}", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    y_offset += 25
    
    cv2.putText(frame, f"  Emergency: {env_state['emergency_stop']}", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Display patient vitals
    y_offset += 40
    cv2.putText(frame, "Patient Vitals:", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    y_offset += 30
    
    patient_state = env.patient.get_state()
    vitals = patient_state['vital_signs']
    
    cv2.putText(frame, f"  HR: {vitals['heart_rate']:.0f} bpm", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    y_offset += 25
    
    cv2.putText(frame, f"  BP: {vitals['blood_pressure']:.0f} mmHg", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    y_offset += 25
    
    cv2.putText(frame, f"  SpO2: {vitals['oxygen_saturation']:.1f}%", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    
    return frame

def main():
    """Main function to create the simulation video."""
    print("Surgical Robotics Simulation Video Creator")
    print("=" * 50)
    
    # Create output directory if it doesn't exist
    os.makedirs("videos", exist_ok=True)
    
    # Create video
    output_file = "videos/surgical_robotics_demo.mp4"
    create_simulation_video(output_file, duration=30, fps=30)
    
    print(f"\nVideo creation completed!")
    print(f"Output file: {output_file}")
    print(f"File size: {os.path.getsize(output_file) / (1024*1024):.1f} MB")

if __name__ == "__main__":
    main() 