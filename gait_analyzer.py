import cv2
import mediapipe as mp
import numpy as np

# =====================================================================
# 1. HELPER MATH FUNCTION
# =====================================================================
def calculate_angle(p1, p2, p3):
    """Calculates the angle at joint p2 given three points p1, p2, p3"""
    p1 = np.array(p1)
    p2 = np.array(p2)
    p3 = np.array(p3)
    
    radians = np.arctan2(p3[1] - p2[1], p3[0] - p2[0]) - np.arctan2(p1[1] - p2[1], p1[0] - p2[0])
    angle = np.abs(radians * 180.0 / np.pi)
    
    if angle > 180.0:
        angle = 360.0 - angle
    return angle

# =====================================================================
# 2. INITIALIZE MEDIAPIPE & VIDEO PATHS
# =====================================================================
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Use the exact filename of your uploaded video
input_video_path = '3125907-uhd_3840_2160_25fps.mp4'
output_video_path = 'gait_analysis_output.mp4'

cap = cv2.VideoCapture(input_video_path)

# Extract video video properties for saving the output cleanly
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Setup video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

# Initialize MediaPipe Pose configuration
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

print("Processing your beach running video... Press 'q' to stop early.")

# =====================================================================
# 3. MAIN GAIT PROCESSING LOOP
# =====================================================================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break # Video has finished processing
        
    # MediaPipe requires RGB images; OpenCV loads them as BGR
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    
    # Run the pose estimation model
    results = pose.process(image)
    
    # Revert image flags back for OpenCV drawing
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    if results.pose_landmarks:
        try:
            landmarks = results.pose_landmarks.landmark
            
            # Extract key joints (Focusing on the LEFT side profile visible in your video)
            shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x, landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x, landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
            ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x, landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
            
            # A virtual vertical coordinate straight down from the hip to calculate posture lean
            virtual_vertical = [hip[0], hip[1] - 0.5] 

            # Calculate Core Gait Metrics
            knee_angle = calculate_angle(hip, knee, ankle)
            hip_angle = calculate_angle(shoulder, hip, knee)
            trunk_lean = calculate_angle(shoulder, hip, virtual_vertical)

            # Convert normalized tracking values to pixel coordinates for text placement
            knee_pixel = tuple(np.multiply(knee, [frame_width, frame_height]).astype(int))
            hip_pixel = tuple(np.multiply(hip, [frame_width, frame_height]).astype(int))
            shoulder_pixel = tuple(np.multiply(shoulder, [frame_width, frame_height]).astype(int))

            # =====================================================================
            # 4. RENDER TELEMETRY OVERLAYS
            # =====================================================================
            # Draw calculated metrics right onto the corresponding joints
            cv2.putText(image, f"Knee: {int(knee_angle)} deg", knee_pixel, cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
            cv2.putText(image, f"Hip: {int(hip_angle)} deg", hip_pixel, cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
            
            # Create a clean telemetry Dashboard box on the top left corner
            cv2.rectangle(image, (30, 30), (550, 230), (0, 0, 0), -1) # Black background card
            cv2.putText(image, "GAIT METRICS:", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            cv2.putText(image, f"Trunk Lean: {int(trunk_lean)} deg", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
            cv2.putText(image, f"Max Knee Ext: {int(knee_angle)} deg", (50, 170), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

            # Basic Gait Logic Feedback
            if trunk_lean > 15:
                cv2.putText(image, "ALERT: Leaning Forward Too Much", (50, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            elif trunk_lean < 2:
                cv2.putText(image, "ALERT: Running Too Upright", (50, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            else:
                cv2.putText(image, "Posture: Optimal Lean", (50, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        except Exception as e:
            pass

        # Draw full skeletal tracking wireframe lines over the runner
        mp_drawing.draw_landmarks(
            image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=3),
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=4, circle_radius=2)
        )

    # Write the calculated gait analysis frame to our output video file
    out.write(image)
    
    # Scale down display window so it comfortably fits onto your monitor screen while processing
    cv2.imshow('Live Gait Analysis Processing...', cv2.resize(image, (960, 540)))
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up environment variables and save files safely
cap.release()
out.release()
cv2.destroyAllWindows()
print(f"Gait analysis complete! Your output video has been saved as: '{output_video_path}'")
