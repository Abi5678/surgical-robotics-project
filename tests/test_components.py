import pytest
import numpy as np
import sys

sys.path.append('src')

from surgical_environment import SurgicalRobot, Patient
from computer_vision import TissueClassifier, SurgicalInstrumentDetector

def test_surgical_robot_initialization():
    robot = SurgicalRobot(base_position=(0, 0), num_joints=6, joint_limits=(-np.pi, np.pi), max_velocity=0.1, max_force=50)
    assert robot.num_joints == 6
    assert np.array_equal(robot.joint_angles, np.zeros(6))

def test_patient_initialization():
    patient = Patient(position=(0, 0), height=1.7, weight=70, age=45)
    assert patient.age == 45
    assert patient.get_state()['vital_signs']['heart_rate'] > 0

def test_tissue_classifier():
    classifier = TissueClassifier()
    frame = (np.random.rand(100, 100, 3) * 255).astype(np.uint8)
    results = classifier.classify_tissues(frame)
    assert isinstance(results, dict)
    assert len(results) > 0

def test_instrument_detector():
    detector = SurgicalInstrumentDetector()
    frame = np.random.rand(100, 100, 3)
    results = detector.detect_instruments(frame)
    assert isinstance(results, list)