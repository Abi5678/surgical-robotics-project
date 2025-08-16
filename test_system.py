#!/usr/bin/env python3
"""
Test Script for Surgical Robotics System
========================================

This script tests all components of the surgical robotics system to ensure
they are working correctly.
"""

import sys
import time
import numpy as np

# Add src to path
sys.path.append('src')

def test_surgical_environment():
    """Test the surgical environment module."""
    print("Testing Surgical Environment...")
    
    try:
        from surgical_environment import SurgicalEnvironment
        
        # Create environment
        env = SurgicalEnvironment()
        print("✓ Surgical environment created successfully")
        
        # Test basic functionality
        env.start_simulation()
        print("✓ Simulation started successfully")
        
        # Update a few times
        for i in range(10):
            env.update(0.01)
            
        # Get state
        state = env.get_environment_state()
        print(f"✓ Environment state retrieved: {len(state)} components")
        
        # Test emergency stop
        env.emergency_stop_activated()
        print("✓ Emergency stop activated successfully")
        
        env.stop_simulation()
        print("✓ Simulation stopped successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Surgical environment test failed: {e}")
        return False

def test_computer_vision():
    """Test the computer vision module."""
    print("\nTesting Computer Vision...")
    
    try:
        from computer_vision import SurgicalComputerVision
        
        # Create CV system
        cv_system = SurgicalComputerVision()
        print("✓ Computer vision system created successfully")
        
        # Create test frame
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        print("✓ Test frame created successfully")
        
        # Process frame
        results = cv_system.process_frame(test_frame)
        print(f"✓ Frame processed successfully: {len(results)} result types")
        
        # Get performance metrics
        metrics = cv_system.get_performance_metrics()
        print(f"✓ Performance metrics retrieved: {len(metrics)} metrics")
        
        return True
        
    except Exception as e:
        print(f"✗ Computer vision test failed: {e}")
        return False

def test_integration():
    """Test integration between components."""
    print("\nTesting Component Integration...")
    
    try:
        from surgical_environment import SurgicalEnvironment
        from computer_vision import SurgicalComputerVision
        
        # Create both components
        env = SurgicalEnvironment()
        cv_system = SurgicalComputerVision()
        
        print("✓ Both components created successfully")
        
        # Start simulation
        env.start_simulation()
        
        # Generate camera frame from environment
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Process with computer vision
        cv_results = cv_system.process_frame(frame)
        
        # Use results to control robot (simplified)
        if 'tissue_recognition' in cv_results:
            print("✓ Computer vision results can be used for robot control")
            
        env.stop_simulation()
        print("✓ Integration test completed successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Integration test failed: {e}")
        return False

def test_performance():
    """Test system performance."""
    print("\nTesting System Performance...")
    
    try:
        from surgical_environment import SurgicalEnvironment
        from computer_vision import SurgicalComputerVision
        
        # Create components
        env = SurgicalEnvironment()
        cv_system = SurgicalComputerVision()
        
        # Performance test
        start_time = time.time()
        
        # Run simulation for 100 steps
        for i in range(100):
            env.update(0.01)
            
            # Process frame every 10 steps
            if i % 10 == 0:
                frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
                cv_system.process_frame(frame)
                
        end_time = time.time()
        
        total_time = end_time - start_time
        steps_per_second = 100 / total_time
        
        print(f"✓ Performance test completed: {steps_per_second:.1f} steps/second")
        
        # Get CV performance metrics
        cv_metrics = cv_system.get_performance_metrics()
        print(f"✓ CV processing time: {cv_metrics['avg_processing_time']*1000:.1f}ms")
        
        return True
        
    except Exception as e:
        print(f"✗ Performance test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Surgical Robotics System Test Suite")
    print("=" * 40)
    
    tests = [
        test_surgical_environment,
        test_computer_vision,
        test_integration,
        test_performance
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
        
    print("Test Results Summary")
    print("=" * 20)
    print(f"Passed: {passed}/{total}")
    print(f"Success Rate: {passed/total*100:.1f}%")
    
    if passed == total:
        print("\n🎉 All tests passed! System is ready for development.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 