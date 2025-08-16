#!/usr/bin/env python3
"""
Preview Video Creator for Surgical Robotics
==========================================

This script creates a shorter, high-impact preview video showcasing the key
features of the surgical robotics system.
"""

import sys
import time
import numpy as np
import cv2
from typing import List, Tuple, Optional
import os

# Add src to path
sys.path.append('src')

def create_preview_video(output_file: str = "videos/surgical_robotics_preview.mp4", 
                        duration: int = 10, fps: int = 30):
    """
    Create a preview video demonstrating the surgical robotics system.
    
    Args:
        output_file: Output video file path
        duration: Video duration in seconds
        fps: Frames per second
    """
    print(f"Creating preview video: {output_file}")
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
    
    print("Starting preview video recording...")
    
    try:
        for frame_num in range(total_frames):
            # Update simulation
            env.update(frame_time)
            
            # Generate camera frame
            camera_frame = generate_camera_frame(env, cv_system)
            
            # Process with computer vision
            cv_results = cv_system.process_frame(camera_frame)
            
            # Create enhanced visualization frame
            vis_frame = create_enhanced_frame(env, cv_system, cv_results, frame_num, total_frames)
            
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
        print(f"Preview video saved to: {output_file}")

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

def create_enhanced_frame(env, cv_system, cv_results, frame_num, total_frames):
    """Create an enhanced visualization frame for the preview video."""
    # Create main frame
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    
    # Calculate time
    time_elapsed = frame_num / total_frames * 10  # 10 second video
    
    # Create sub-frames
    env_frame = create_enhanced_environment_frame(env, time_elapsed)
    cv_frame = create_enhanced_cv_frame(cv_system, cv_results)
    metrics_frame = create_metrics_frame(env, cv_system, time_elapsed)
    
    # Arrange sub-frames
    # Left: Environment (640x720)
    frame[0:720, 0:640] = cv2.resize(env_frame, (640, 720))
    
    # Right: Computer Vision + Metrics (640x720)
    frame[0:360, 640:1280] = cv2.resize(cv_frame, (640, 360))
    frame[360:720, 640:1280] = cv2.resize(metrics_frame, (640, 360))
    
    # Add animated title and frame counter
    title_alpha = 0.8 + 0.2 * np.sin(time_elapsed * 2)  # Pulsing effect
    title_color = (int(255 * title_alpha), int(255 * title_alpha), int(255 * title_alpha))
    
    cv2.putText(frame, "Surgical Robotics AI System", (50, 50),
               cv2.FONT_HERSHEY_SIMPLEX, 1.2, title_color, 3)
    
    # Add progress bar
    progress = frame_num / total_frames
    bar_width = int(600 * progress)
    cv2.rectangle(frame, (50, 680), (50 + bar_width, 690), (0, 255, 0), -1)
    cv2.rectangle(frame, (50, 680), (650, 690), (255, 255, 255), 2)
    
    # Add time and frame info
    cv2.putText(frame, f"Time: {time_elapsed:.1f}s | Frame: {frame_num}/{total_frames}", 
               (50, 710), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
    
    return frame

def create_enhanced_environment_frame(env, time_elapsed):
    """Create an enhanced surgical environment visualization frame."""
    frame = np.zeros((720, 640, 3), dtype=np.uint8)
    
    # Draw room boundaries with gradient
    for i in range(2, 8):
        alpha = 1.0 - (i - 2) / 6.0
        color = (int(255 * alpha), int(255 * alpha), int(255 * alpha))
        cv2.rectangle(frame, (20-i, 20-i), (620+i, 700+i), color, 1)
    
    # Draw operating table with 3D effect
    table_x, table_y = 320, 360
    # Table shadow
    cv2.rectangle(frame, (table_x - 85, table_y + 45), (table_x + 85, table_y + 55),
                 (100, 100, 100), -1)
    # Table top
    cv2.rectangle(frame, (table_x - 80, table_y - 40), (table_x + 80, table_y + 40),
                 (192, 192, 192), -1)
    # Table edge
    cv2.rectangle(frame, (table_x - 80, table_y - 40), (table_x + 80, table_y - 35),
                 (150, 150, 150), -1)
    
    cv2.putText(frame, "OPERATING TABLE", (table_x - 70, table_y + 70),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Draw surgical robot with enhanced visualization
    robot_state = env.surgical_robot.get_state()
    robot_pos = robot_state['end_effector_position']
    
    # Map robot position to frame coordinates
    robot_x = int((robot_pos[0] / env.room_size[0]) * 600) + 20
    robot_y = int((robot_pos[1] / env.room_size[1]) * 600) + 20
    
    # Ensure coordinates are within bounds
    robot_x = max(30, min(610, robot_x))
    robot_y = max(30, min(690, robot_y))
    
    # Draw robot base with 3D effect
    cv2.circle(frame, (robot_x - 100, robot_y), 20, (0, 200, 0), -1)
    cv2.circle(frame, (robot_x - 100, robot_y), 20, (0, 255, 0), 2)
    cv2.putText(frame, "ROBOT", (robot_x - 120, robot_y + 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Draw end effector with pulsing effect
    pulse = 0.8 + 0.2 * np.sin(time_elapsed * 4)
    effector_size = int(10 * pulse)
    cv2.circle(frame, (robot_x, robot_y), effector_size, (0, 0, 255), -1)
    cv2.circle(frame, (robot_x, robot_y), effector_size, (255, 255, 255), 2)
    
    # Draw robot links with enhanced visualization
    current_x, current_y = robot_x - 100, robot_y
    for i in range(3):
        link_length = 40
        angle = robot_state['joint_angles'][i] if i < len(robot_state['joint_angles']) else 0
        
        # Add some movement to make it more dynamic
        angle += time_elapsed * 0.5
        
        next_x = current_x + int(link_length * np.cos(angle))
        next_y = current_y + int(link_length * np.sin(angle))
        
        # Ensure coordinates are within bounds
        next_x = max(30, min(610, next_x))
        next_y = max(30, min(690, next_y))
        
        # Draw link with gradient
        cv2.line(frame, (current_x, current_y), (next_x, next_y), (0, 255, 0), 4)
        cv2.line(frame, (current_x, current_y), (next_x, next_y), (0, 200, 0), 2)
        
        # Draw joint
        cv2.circle(frame, (next_x, next_y), 6, (0, 255, 255), -1)
        cv2.circle(frame, (next_x, next_y), 6, (255, 255, 255), 1)
        
        current_x, current_y = next_x, next_y
    
    # Draw patient with enhanced visualization
    patient_pos = env.patient.position
    patient_x = int((patient_pos[0] / env.room_size[0]) * 600) + 20
    patient_y = int((patient_pos[1] / env.room_size[1]) * 600) + 20
    
    # Ensure coordinates are within bounds
    patient_x = max(40, min(600, patient_x))
    patient_y = max(40, min(680, patient_y))
    
    # Patient body with 3D effect
    cv2.rectangle(frame, (patient_x - 35, patient_y + 55), (patient_x + 35, patient_y + 65),
                 (120, 120, 120), -1)  # Shadow
    cv2.rectangle(frame, (patient_x - 30, patient_y - 50), (patient_x + 30, patient_y + 50),
                 (173, 216, 230), -1)  # Body
    cv2.rectangle(frame, (patient_x - 30, patient_y - 50), (patient_x + 30, patient_y - 45),
                 (150, 200, 220), -1)  # Edge
    
    # Patient head
    cv2.circle(frame, (patient_x, patient_y - 60), 20, (255, 218, 185), -1)
    cv2.circle(frame, (patient_x, patient_y - 60), 20, (200, 170, 150), 2)
    
    cv2.putText(frame, "PATIENT", (patient_x - 35, patient_y + 80),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Add animated elements
    # Floating particles
    for i in range(5):
        particle_x = int(100 + 400 * np.sin(time_elapsed * 2 + i))
        particle_y = int(100 + 200 * np.cos(time_elapsed * 1.5 + i))
        particle_size = int(3 + 2 * np.sin(time_elapsed * 3 + i))
        cv2.circle(frame, (particle_x, particle_y), particle_size, (255, 255, 255), -1)
    
    # Add title
    cv2.putText(frame, "Surgical Environment", (20, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    return frame

def create_enhanced_cv_frame(cv_system, cv_results):
    """Create an enhanced computer vision results frame."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    
    # Add animated title
    cv2.putText(frame, "AI Computer Vision", (20, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
    # Display tissue recognition results with enhanced visualization
    y_offset = 70
    if 'tissue_recognition' in cv_results:
        cv2.putText(frame, "Tissue Recognition:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        y_offset += 30
        
        for tissue_type, tissue_data in cv_results['tissue_recognition'].items():
            prob = tissue_data['probability']
            # Color coding based on probability
            if prob > 0.8:
                color = (0, 255, 0)  # Green for high confidence
                confidence_text = "HIGH"
            elif prob > 0.6:
                color = (0, 255, 255)  # Yellow for medium confidence
                confidence_text = "MEDIUM"
            else:
                color = (0, 165, 255)  # Orange for low confidence
                confidence_text = "LOW"
                
            cv2.putText(frame, f"  {tissue_type}: {prob:.2f} ({confidence_text})", (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            y_offset += 25
    
    # Display instrument detection results
    if 'instrument_detection' in cv_results:
        cv2.putText(frame, "Instrument Detection:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        y_offset += 30
        
        for instrument in cv_results['instrument_detection']:
            # Add confidence indicator
            conf = instrument['confidence']
            conf_color = (0, 255, 0) if conf > 0.8 else (0, 255, 255) if conf > 0.6 else (0, 165, 255)
            cv2.putText(frame, f"  {instrument['type']}: {conf:.2f}", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, conf_color, 1)
            y_offset += 25
    
    # Display landmark detection results
    if 'landmark_detection' in cv_results:
        cv2.putText(frame, "Anatomical Landmarks:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        y_offset += 30
        
        for landmark in cv_results['landmark_detection']:
            cv2.putText(frame, f"  {landmark['type']}: {landmark['confidence']:.2f}", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            y_offset += 25
    
    # Display vessel segmentation results
    if 'vessel_segmentation' in cv_results:
        cv2.putText(frame, "Blood Vessel Mapping:", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
        y_offset += 30
        
        vessel_data = cv_results['vessel_segmentation']
        cv2.putText(frame, f"  Vessels Detected: {vessel_data.get('num_vessels', 0)}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
        y_offset += 25
        
        density = vessel_data.get('vessel_density', 0)
        cv2.putText(frame, f"  Density: {density:.3f}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
    
    # Add performance indicator
    cv_metrics = cv_system.get_performance_metrics()
    y_offset += 20
    cv2.putText(frame, f"Processing: {cv_metrics['fps']:.1f} FPS", 
               (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    
    return frame

def create_metrics_frame(env, cv_system, time_elapsed):
    """Create a comprehensive metrics frame."""
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    
    # Add title
    cv2.putText(frame, "System Performance", (20, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    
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
    
    # Safety status with color coding
    safety_color = (0, 255, 0) if not env.emergency_stop else (0, 0, 255)
    safety_text = "SAFE" if not env.emergency_stop else "EMERGENCY STOP"
    cv2.putText(frame, f"  Safety: {safety_text}", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, safety_color, 1)
    
    # Display patient vitals
    y_offset += 40
    cv2.putText(frame, "Patient Vitals:", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    y_offset += 30
    
    patient_state = env.patient.get_state()
    vitals = patient_state['vital_signs']
    
    # Heart rate with color coding
    hr = vitals['heart_rate']
    hr_color = (0, 255, 0) if 60 <= hr <= 100 else (0, 165, 255)
    cv2.putText(frame, f"  HR: {hr:.0f} bpm", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, hr_color, 1)
    y_offset += 25
    
    # Blood pressure with color coding
    bp = vitals['blood_pressure']
    bp_color = (0, 255, 0) if 90 <= bp <= 140 else (0, 165, 255)
    cv2.putText(frame, f"  BP: {bp:.0f} mmHg", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, bp_color, 1)
    y_offset += 25
    
    # Oxygen saturation with color coding
    spo2 = vitals['oxygen_saturation']
    spo2_color = (0, 255, 0) if spo2 >= 95 else (0, 165, 255)
    cv2.putText(frame, f"  SpO2: {spo2:.1f}%", (20, y_offset),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, spo2_color, 1)
    
    # Add real-time performance graph placeholder
    cv2.putText(frame, "Performance Graph", (400, 70),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1)
    
    # Draw simple performance indicator
    performance = min(1.0, cv_metrics['fps'] / 30.0)  # Normalize to 30 FPS
    bar_height = int(100 * performance)
    cv2.rectangle(frame, (400, 100), (420, 200), (128, 128, 128), 2)
    cv2.rectangle(frame, (400, 200 - bar_height), (420, 200), (0, 255, 0), -1)
    
    return frame

def main():
    """Main function to create the preview video."""
    print("Surgical Robotics Preview Video Creator")
    print("=" * 50)
    
    # Create output directory if it doesn't exist
    os.makedirs("videos", exist_ok=True)
    
    # Create preview video
    output_file = "videos/surgical_robotics_preview.mp4"
    create_preview_video(output_file, duration=10, fps=30)
    
    print(f"\nPreview video creation completed!")
    print(f"Output file: {output_file}")
    
    # Check file size
    if os.path.exists(output_file):
        file_size = os.path.getsize(output_file) / (1024*1024)
        print(f"File size: {file_size:.1f} MB")

if __name__ == "__main__":
    main() 