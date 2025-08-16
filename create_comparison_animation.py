#!/usr/bin/env python3
"""
Surgical Robotics vs NVIDIA Isaac Comparison Animation
====================================================

This script creates an animated comparison video showing our surgical robotics
system in operation and comparing its capabilities to NVIDIA Isaac Sim.
"""

import sys
import time
import numpy as np
import cv2
from typing import List, Tuple, Optional
import os
import math

# Add src to path
sys.path.append('src')

def create_comparison_animation(output_file: str = "videos/isaac_comparison_animation.mp4", 
                               duration: int = 45, fps: int = 30):
    """
    Create a comparison animation video between our system and NVIDIA Isaac.
    
    Args:
        output_file: Output video file path
        duration: Video duration in seconds
        fps: Frames per second
    """
    print(f"Creating Isaac comparison animation: {output_file}")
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
    video_writer = cv2.VideoWriter(output_file, fourcc, fps, (1920, 1080))
    
    # Calculate total frames
    total_frames = duration * fps
    frame_time = 1.0 / fps
    
    print("Starting comparison animation recording...")
    
    try:
        for frame_num in range(total_frames):
            # Update simulation
            env.update(frame_time)
            
            # Generate camera frame
            camera_frame = generate_camera_frame(env, cv_system)
            
            # Process with computer vision
            cv_results = cv_system.process_frame(camera_frame)
            
            # Create comparison frame
            vis_frame = create_comparison_frame(env, cv_system, cv_results, frame_num, total_frames)
            
            # Write frame to video
            video_writer.write(vis_frame)
            
            # Progress indicator
            if frame_num % fps == 0:
                progress = (frame_num / total_frames) * 100
                print(f"Progress: {progress:.1f}% ({frame_num}/{total_frames} frames)")
                
    except Exception as e:
        print(f"Error during animation creation: {e}")
    finally:
        # Clean up
        video_writer.release()
        env.stop_simulation()
        print(f"Comparison animation saved to: {output_file}")

def generate_camera_frame(env, cv_system):
    """Generate a synthetic camera frame from the surgical environment."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Get environment state
    env_state = env.get_environment_state()
    robot_state = env_state['robot_state']
    patient_state = env_state['patient_state']
    
    # Draw robot
    robot_pos = robot_state['end_effector_position']
    robot_x = int((robot_pos[0] / env.room_size[0]) * frame.shape[1])
    robot_y = int((robot_pos[1] / env.room_size[1]) * frame.shape[0])
    
    robot_x = max(20, min(frame.shape[1] - 20, robot_x))
    robot_y = max(20, min(frame.shape[0] - 40, robot_y))
    
    cv2.circle(frame, (robot_x, robot_y), 20, (0, 255, 0), -1)
    cv2.putText(frame, 'ROBOT', (robot_x - 30, robot_y + 40),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Draw patient
    patient_pos = patient_state['position']
    patient_x = int((patient_pos[0] / env.room_size[0]) * frame.shape[1])
    patient_y = int((patient_pos[1] / env.room_size[1]) * frame.shape[0])
    
    patient_x = max(40, min(frame.shape[1] - 40, patient_x))
    patient_y = max(60, min(frame.shape[0] - 80, patient_y))
    
    cv2.rectangle(frame, (patient_x - 40, patient_y - 60), (patient_x + 40, patient_y + 60),
                 (255, 255, 255), -1)
    cv2.putText(frame, 'PATIENT', (patient_x - 40, patient_y + 80),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Add noise and texture
    noise = np.random.randint(0, 30, frame.shape, dtype=np.uint8)
    frame = cv2.add(frame, noise)
    
    return frame

def create_comparison_frame(env, cv_system, cv_results, frame_num, total_frames):
    """Create a comprehensive comparison frame."""
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    
    # Calculate time
    time_elapsed = frame_num / total_frames * 45  # 45 second video
    
    # Create sections
    our_system_frame = create_our_system_frame(env, cv_system, cv_results, time_elapsed)
    isaac_frame = create_isaac_comparison_frame(time_elapsed)
    comparison_frame = create_feature_comparison_frame(time_elapsed)
    
    # Arrange sections
    # Top: Our System (960x540)
    frame[0:540, 0:960] = cv2.resize(our_system_frame, (960, 540))
    
    # Top right: Isaac Sim (960x540)
    frame[0:540, 960:1920] = cv2.resize(isaac_frame, (960, 540))
    
    # Bottom: Feature Comparison (1920x540)
    frame[540:1080, 0:1920] = cv2.resize(comparison_frame, (1920, 540))
    
    # Add main title
    title_alpha = 0.8 + 0.2 * math.sin(time_elapsed * 1.5)
    title_color = (int(255 * title_alpha), int(255 * title_alpha), int(255 * title_alpha))
    
    cv2.putText(frame, "Surgical Robotics: Python vs NVIDIA Isaac", (50, 50),
               cv2.FONT_HERSHEY_SIMPLEX, 1.5, title_color, 3)
    
    # Add progress bar
    progress = frame_num / total_frames
    bar_width = int(800 * progress)
    cv2.rectangle(frame, (50, 100), (50 + bar_width, 110), (0, 255, 0), -1)
    cv2.rectangle(frame, (50, 100), (850, 110), (255, 255, 255), 2)
    
    # Add time and frame info
    cv2.putText(frame, f"Time: {time_elapsed:.1f}s | Frame: {frame_num}/{total_frames}", 
               (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    
    return frame

def create_our_system_frame(env, cv_system, cv_results, time_elapsed):
    """Create frame showing our Python-based system."""
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    
    # Add title
    cv2.putText(frame, "Our Python-Based System", (20, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    # Create sub-sections
    env_frame = create_environment_visualization(env, time_elapsed)
    cv_frame = create_cv_visualization(cv_system, cv_results)
    
    # Arrange sub-sections
    frame[60:300, 20:470] = cv2.resize(env_frame, (450, 240))
    frame[60:300, 490:940] = cv2.resize(cv_frame, (450, 240))
    
    # Add system info
    y_offset = 320
    cv2.putText(frame, "System Architecture:", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    y_offset += 30
    
    cv2.putText(frame, "  • Python 3.11 + NumPy + OpenCV", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    y_offset += 25
    
    cv2.putText(frame, "  • Custom Physics Engine", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    y_offset += 25
    
    cv2.putText(frame, "  • Real-time Computer Vision", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    y_offset += 25
    
    cv2.putText(frame, "  • Cross-platform (macOS, Linux, Windows)", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Performance metrics
    y_offset += 40
    cv_metrics = cv_system.get_performance_metrics()
    cv2.putText(frame, f"Performance: {cv_metrics['fps']:.1f} FPS", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return frame

def create_isaac_comparison_frame(time_elapsed):
    """Create frame showing NVIDIA Isaac Sim capabilities."""
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    
    # Add title
    cv2.putText(frame, "NVIDIA Isaac Sim", (20, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
    
    # Create Isaac Sim visualization
    isaac_env = create_isaac_environment_visualization(time_elapsed)
    isaac_features = create_isaac_features_visualization(time_elapsed)
    
    # Arrange sub-sections
    frame[60:300, 20:470] = cv2.resize(isaac_env, (450, 240))
    frame[60:300, 490:940] = cv2.resize(isaac_features, (450, 240))
    
    # Add Isaac info
    y_offset = 320
    cv2.putText(frame, "Isaac Sim Capabilities:", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    y_offset += 30
    
    cv2.putText(frame, "  • High-fidelity Physics (PhysX)", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    y_offset += 25
    
    cv2.putText(frame, "  • Real-time Ray Tracing", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    y_offset += 25
    
    cv2.putText(frame, "  • GPU-accelerated Simulation", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    y_offset += 25
    
    cv2.putText(frame, "  • NVIDIA GPU Required", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    
    # Performance comparison
    y_offset += 40
    cv2.putText(frame, "Performance: 60+ FPS (RTX)", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    
    return frame

def create_environment_visualization(env, time_elapsed):
    """Create environment visualization for our system."""
    frame = np.zeros((240, 450, 3), dtype=np.uint8)
    
    # Draw room boundaries
    cv2.rectangle(frame, (20, 20), (430, 220), (255, 255, 255), 2)
    
    # Draw operating table
    table_x, table_y = 225, 120
    cv2.rectangle(frame, (table_x - 60, table_y - 30), (table_x + 60, table_y + 30),
                 (192, 192, 192), -1)
    cv2.putText(frame, "TABLE", (table_x - 25, table_y + 45),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Draw surgical robot
    robot_state = env.surgical_robot.get_state()
    robot_pos = robot_state['end_effector_position']
    
    robot_x = int((robot_pos[0] / env.room_size[0]) * 400) + 20
    robot_y = int((robot_pos[1] / env.room_size[1]) * 200) + 20
    
    robot_x = max(30, min(420, robot_x))
    robot_y = max(30, min(210, robot_y))
    
    # Draw robot base
    cv2.circle(frame, (robot_x - 60, robot_y), 12, (0, 255, 0), -1)
    cv2.putText(frame, "ROBOT", (robot_x - 70, robot_y + 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    # Draw end effector with animation
    pulse = 0.8 + 0.2 * math.sin(time_elapsed * 3)
    effector_size = int(6 * pulse)
    cv2.circle(frame, (robot_x, robot_y), effector_size, (0, 0, 255), -1)
    
    # Draw robot links
    current_x, current_y = robot_x - 60, robot_y
    for i in range(2):
        link_length = 25
        angle = robot_state['joint_angles'][i] if i < len(robot_state['joint_angles']) else 0
        angle += time_elapsed * 0.3
        
        next_x = current_x + int(link_length * math.cos(angle))
        next_y = current_y + int(link_length * math.sin(angle))
        
        next_x = max(30, min(420, next_x))
        next_y = max(30, min(210, next_y))
        
        cv2.line(frame, (current_x, current_y), (next_x, next_y), (0, 255, 0), 2)
        cv2.circle(frame, (next_x, next_y), 4, (0, 255, 255), -1)
        
        current_x, current_y = next_x, next_y
    
    # Draw patient
    patient_pos = env.patient.position
    patient_x = int((patient_pos[0] / env.room_size[0]) * 400) + 20
    patient_y = int((patient_pos[1] / env.room_size[1]) * 200) + 20
    
    patient_x = max(40, min(410, patient_x))
    patient_y = max(40, min(200, patient_y))
    
    cv2.rectangle(frame, (patient_x - 25, patient_y - 40), (patient_x + 25, patient_y + 40),
                 (173, 216, 230), -1)
    cv2.circle(frame, (patient_x, patient_y - 50), 15, (255, 218, 185), -1)
    cv2.putText(frame, "PATIENT", (patient_x - 30, patient_y + 55),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Add title
    cv2.putText(frame, "Python Environment", (20, 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame

def create_cv_visualization(cv_system, cv_results):
    """Create computer vision visualization."""
    frame = np.zeros((240, 450, 3), dtype=np.uint8)
    
    # Add title
    cv2.putText(frame, "Computer Vision", (20, 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Display CV results
    y_offset = 50
    if 'tissue_recognition' in cv_results:
        cv2.putText(frame, "Tissue Recognition:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        y_offset += 20
        
        for tissue_type, tissue_data in list(cv_results['tissue_recognition'].items())[:3]:
            prob = tissue_data['probability']
            color = (0, 255, 0) if prob > 0.7 else (0, 255, 255) if prob > 0.5 else (0, 165, 255)
            cv2.putText(frame, f"  {tissue_type}: {prob:.2f}", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1)
            y_offset += 15
    
    if 'instrument_detection' in cv_results:
        cv2.putText(frame, "Instruments:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
        y_offset += 20
        
        for instrument in cv_results['instrument_detection'][:2]:
            cv2.putText(frame, f"  {instrument['type']}: {instrument['confidence']:.2f}", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
            y_offset += 15
    
    # Add performance info
    cv_metrics = cv_system.get_performance_metrics()
    y_offset += 10
    cv2.putText(frame, f"FPS: {cv_metrics['fps']:.1f}", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    return frame

def create_isaac_environment_visualization(time_elapsed):
    """Create Isaac Sim environment visualization."""
    frame = np.zeros((240, 450, 3), dtype=np.uint8)
    
    # Draw room boundaries with 3D effect
    for i in range(2, 6):
        alpha = 1.0 - (i - 2) / 4.0
        color = (int(255 * alpha), int(255 * alpha), int(255 * alpha))
        cv2.rectangle(frame, (20-i, 20-i), (430+i, 220+i), color, 1)
    
    # Draw high-fidelity operating table
    table_x, table_y = 225, 120
    # Table shadow
    cv2.rectangle(frame, (table_x - 65, table_y + 35), (table_x + 65, table_y + 40),
                 (100, 100, 100), -1)
    # Table top with texture
    cv2.rectangle(frame, (table_x - 60, table_y - 30), (table_x + 60, table_y + 30),
                 (192, 192, 192), -1)
    # Add table texture lines
    for i in range(-50, 51, 10):
        cv2.line(frame, (table_x + i, table_y - 30), (table_x + i, table_y + 30),
                (150, 150, 150), 1)
    
    cv2.putText(frame, "HD TABLE", (table_x - 35, table_y + 45),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Draw advanced robot with more joints
    robot_x, robot_y = 225, 120
    
    # Robot base with 3D effect
    cv2.circle(frame, (robot_x - 80, robot_y), 15, (0, 200, 0), -1)
    cv2.circle(frame, (robot_x - 80, robot_y), 15, (0, 255, 0), 2)
    cv2.putText(frame, "ISAAC", (robot_x - 90, robot_y + 25),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
    
    # Draw robot with more complex kinematics
    current_x, current_y = robot_x - 80, robot_y
    for i in range(4):  # More joints
        link_length = 20
        angle = time_elapsed * 0.5 + i * 0.5
        
        next_x = current_x + int(link_length * math.cos(angle))
        next_y = current_y + int(link_length * math.sin(angle))
        
        next_x = max(30, min(420, next_x))
        next_y = max(30, min(210, next_y))
        
        # Draw link with gradient
        cv2.line(frame, (current_x, current_y), (next_x, next_y), (0, 255, 0), 3)
        cv2.line(frame, (current_x, current_y), (next_x, next_y), (0, 200, 0), 1)
        
        # Draw joint
        cv2.circle(frame, (next_x, next_y), 5, (0, 255, 255), -1)
        cv2.circle(frame, (next_x, next_y), 5, (255, 255, 255), 1)
        
        current_x, current_y = next_x, next_y
    
    # Draw patient with enhanced detail
    patient_x, patient_y = 225, 120
    
    # Patient body with 3D effect
    cv2.rectangle(frame, (patient_x - 30, patient_y + 45), (patient_x + 30, patient_y + 50),
                 (120, 120, 120), -1)  # Shadow
    cv2.rectangle(frame, (patient_x - 25, patient_y - 40), (patient_x + 25, patient_y + 40),
                 (173, 216, 230), -1)  # Body
    cv2.rectangle(frame, (patient_x - 25, patient_y - 40), (patient_x + 25, patient_y - 35),
                 (150, 200, 220), -1)  # Edge
    
    # Patient head with more detail
    cv2.circle(frame, (patient_x, patient_y - 50), 18, (255, 218, 185), -1)
    cv2.circle(frame, (patient_x, patient_y - 50), 18, (200, 170, 150), 2)
    
    # Add facial features
    cv2.circle(frame, (patient_x - 8, patient_y - 55), 2, (0, 0, 0), -1)  # Left eye
    cv2.circle(frame, (patient_x + 8, patient_y - 55), 2, (0, 0, 0), -1)  # Right eye
    cv2.circle(frame, (patient_x, patient_y - 45), 1, (0, 0, 0), -1)      # Nose
    
    cv2.putText(frame, "HD PATIENT", (patient_x - 35, patient_y + 55),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    # Add lighting effects
    for i in range(3):
        light_x = int(100 + 200 * math.sin(time_elapsed * 2 + i))
        light_y = int(50 + 100 * math.cos(time_elapsed * 1.5 + i))
        cv2.circle(frame, (light_x, light_y), 3, (255, 255, 255), -1)
    
    # Add title
    cv2.putText(frame, "Isaac Sim Environment", (20, 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return frame

def create_isaac_features_visualization(time_elapsed):
    """Create Isaac Sim features visualization."""
    frame = np.zeros((240, 450, 3), dtype=np.uint8)
    
    # Add title
    cv2.putText(frame, "Isaac Features", (20, 20),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Display Isaac features
    y_offset = 50
    features = [
        ("PhysX Physics", 0.95, (0, 255, 0)),
        ("Ray Tracing", 0.92, (0, 255, 0)),
        ("GPU Acceleration", 0.98, (0, 255, 0)),
        ("Real-time Rendering", 0.89, (0, 255, 0)),
        ("Advanced Materials", 0.91, (0, 255, 0)),
        ("Dynamic Lighting", 0.94, (0, 255, 0))
    ]
    
    for feature, confidence, color in features:
        cv2.putText(frame, f"{feature}: {confidence:.2f}", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        y_offset += 20
    
    # Add performance indicator
    y_offset += 20
    cv2.putText(frame, "Performance: 60+ FPS", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
    
    # Draw performance bar
    y_offset += 30
    cv2.rectangle(frame, (20, y_offset), (420, y_offset + 20), (128, 128, 128), 2)
    cv2.rectangle(frame, (20, y_offset), (420, y_offset + 20), (0, 255, 0), -1)
    
    return frame

def create_feature_comparison_frame(time_elapsed):
    """Create feature comparison frame."""
    frame = np.zeros((540, 1920, 3), dtype=np.uint8)
    
    # Add title
    cv2.putText(frame, "Feature Comparison: Python vs NVIDIA Isaac", (50, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    
    # Create comparison table
    y_offset = 80
    
    # Headers
    cv2.putText(frame, "Feature", (50, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    cv2.putText(frame, "Our System", (400, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, "NVIDIA Isaac", (800, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
    cv2.putText(frame, "Advantage", (1200, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    
    y_offset += 50
    
    # Feature rows
    features = [
        ("Physics Engine", "Custom Python", "PhysX GPU", "Isaac"),
        ("Graphics", "OpenCV + Matplotlib", "Real-time Ray Tracing", "Isaac"),
        ("Performance", "30-60 FPS", "60+ FPS", "Isaac"),
        ("Platform", "Cross-platform", "NVIDIA GPU Only", "Our System"),
        ("Cost", "Free", "Expensive Hardware", "Our System"),
        ("Setup", "Simple", "Complex", "Our System"),
        ("Customization", "Full Control", "Limited", "Our System"),
        ("Real-time CV", "Yes", "Yes", "Tie"),
        ("Safety Features", "Yes", "Yes", "Tie"),
        ("Documentation", "Comprehensive", "Limited", "Our System")
    ]
    
    for feature, our_system, isaac, advantage in features:
        # Feature name
        cv2.putText(frame, feature, (50, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Our system
        cv2.putText(frame, our_system, (400, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Isaac
        cv2.putText(frame, isaac, (800, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
        
        # Advantage
        if advantage == "Our System":
            color = (0, 255, 0)
        elif advantage == "Isaac":
            color = (255, 0, 255)
        else:
            color = (255, 255, 0)
        
        cv2.putText(frame, advantage, (1200, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        y_offset += 35
    
    # Add summary
    y_offset += 30
    cv2.putText(frame, "Summary:", (50, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    y_offset += 40
    
    cv2.putText(frame, "• Our Python system provides excellent accessibility and customization", (50, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    y_offset += 25
    
    cv2.putText(frame, "• NVIDIA Isaac offers superior graphics and physics performance", (50, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    y_offset += 25
    
    cv2.putText(frame, "• Both systems achieve the core surgical robotics simulation goals", (50, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    # Add animated elements
    # Progress indicator
    progress = time_elapsed / 45.0
    bar_width = int(800 * progress)
    cv2.rectangle(frame, (50, 500), (50 + bar_width, 510), (0, 255, 0), -1)
    cv2.rectangle(frame, (50, 500), (850, 510), (255, 255, 255), 2)
    
    return frame

def main():
    """Main function to create the comparison animation."""
    print("Surgical Robotics vs NVIDIA Isaac Comparison Animation")
    print("=" * 60)
    
    # Create output directory if it doesn't exist
    os.makedirs("videos", exist_ok=True)
    
    # Create comparison animation
    output_file = "videos/isaac_comparison_animation.mp4"
    create_comparison_animation(output_file, duration=45, fps=30)
    
    print(f"\nComparison animation completed!")
    print(f"Output file: {output_file}")
    
    # Check file size
    if os.path.exists(output_file):
        file_size = os.path.getsize(output_file) / (1024*1024)
        print(f"File size: {file_size:.1f} MB")

if __name__ == "__main__":
    main() 