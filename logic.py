import numpy as np

def calculate_angle(a, b, c):
    """
    Calculates angle between vector ba and bc.
    b is the vertex.
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)
    
    if angle > 180.0:
        angle = 360-angle
        
    return angle

def get_knee_flexion(hip, knee, ankle):
    """
    0 degrees = Straight Leg
    160 degrees = Fully Bent
    """
    raw_angle = calculate_angle(hip, knee, ankle)
    
    # Invert: 180 (straight) becomes 0.
    rehab_angle = 180 - raw_angle
    
    # Clamp to human limits (0 to 160)
    # This prevents noise from showing "175 degrees"
    if rehab_angle < 0: rehab_angle = 0
    if rehab_angle > 160: rehab_angle = 160
        
    return int(rehab_angle)

def get_shoulder_abduction(hip, shoulder, elbow):
    """
    0 degrees = Arm at side (Resting)
    180 degrees = Arm straight up
    """
    # Vector 1: Shoulder -> Hip (Vertical Body Line)
    # Vector 2: Shoulder -> Elbow (Arm Line)
    # When arm is down, both vectors point roughly down, so angle is ~0.
    angle = calculate_angle(hip, shoulder, elbow)
    
    return int(angle)