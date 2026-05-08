import os
import cv2
import numpy as np
import scipy.io as sio
import time

# ==========================================
# 1. THE 3D GENERIC FACE MODEL
# ==========================================
model_points_3D = np.array([
    (0.0, 0.0, 0.0),             # Nose tip (Point 31 in 68-mark system)
    (0.0, -330.0, -65.0),        # Chin (Point 9)
    (-225.0, 170.0, -135.0),     # Left eye left corner (Point 37)
    (225.0, 170.0, -135.0),      # Right eye right corner (Point 46)
    (-150.0, -150.0, -125.0),    # Left Mouth corner (Point 49)
    (150.0, -150.0, -125.0)      # Right mouth corner (Point 55)
], dtype=np.float64)

# ==========================================
# 2. THE PnP SOLVER FUNCTION
# ==========================================
import cv2
import numpy as np

def calculate_head_pose(image_points_2D, image_size):
    start_time = time.perf_counter() # Fixed the timer start

    focal_length = image_size[1]
    center = (image_size[1]/2, image_size[0]/2)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]],
         [0, focal_length, center[1]],
         [0, 0, 1]], dtype="double"
    )

    # Use a standardized 3D model that matches AFLW coordinates better
    model_points_3D = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye
        (225.0, 170.0, -135.0),      # Right eye
        (-150.0, -150.0, -125.0),    # Left Mouth
        (150.0, -150.0, -125.0)      # Right mouth
    ], dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(model_points_3D, image_points_2D, camera_matrix, None, flags=cv2.SOLVEPNP_EPNP)

    if not success:
        return None

    rmat, _ = cv2.Rodrigues(rvec)
    
    # Robust Euler Angle Decomposition
    pitch = np.degrees(np.arctan2(rmat[2,1], rmat[2,2]))
    yaw = np.degrees(np.arctan2(-rmat[2,0], np.sqrt(rmat[0,0]**2 + rmat[1,0]**2)))
    roll = np.degrees(np.arctan2(rmat[1,0], rmat[0,0]))

    # AFLW2000 specific coordinate correction:
    # If the solver detects the back of the head, we normalize it to the front
    if pitch > 90: pitch -= 180
    if pitch < -90: pitch += 180

    latency_ms = (time.perf_counter() - start_time) * 1000

    return {"pitch": pitch, "yaw": yaw, "roll": roll, "latency_ms": latency_ms}

# ==========================================
# 3. DATASET PARSING & BENCHMARKING
# ==========================================
def run_benchmark(dataset_path):
    print("Starting PnP Benchmark on AFLW2000-3D...")
    
    yaw_errors = []
    pitch_errors = []
    latencies = []
    successful_frames = 0
    
    # Get all .mat files in the directory
    mat_files = [f for f in os.listdir(dataset_path) if f.endswith('.mat')]
    
    for mat_filename in mat_files:
        mat_path = os.path.join(dataset_path, mat_filename)
        
        try:
            # Load the MATLAB file
            mat_data = sio.loadmat(mat_path)
            
            # 1. Extract Ground Truth Angles (AFLW stores in radians)
            # Pose_Para contains: [pitch, yaw, roll, tdx, tdy, tdz, scale_factor]
            pose_para = mat_data['Pose_Para'][0]
            gt_pitch = np.degrees(pose_para[0])
            gt_yaw = np.degrees(pose_para[1])
            
            # 2. Extract 2D Landmarks (pt3d_68 is a 3x68 array: X, Y, Z)
            # We only need the X and Y coordinates of specific 6 points
            pt3d = mat_data['pt3d_68']
            
            # AFLW2000 68-point index mapping (0-indexed):
            idx_nose = 30
            idx_chin = 8
            idx_leye = 36
            idx_reye = 45
            idx_lmouth = 48
            idx_rmouth = 54
            
            points_2D = np.array([
                (pt3d[0][idx_nose], pt3d[1][idx_nose]),
                (pt3d[0][idx_chin], pt3d[1][idx_chin]),
                (pt3d[0][idx_leye], pt3d[1][idx_leye]),
                (pt3d[0][idx_reye], pt3d[1][idx_reye]),
                (pt3d[0][idx_lmouth], pt3d[1][idx_lmouth]),
                (pt3d[0][idx_rmouth], pt3d[1][idx_rmouth])
            ], dtype=np.float64)
            
            # standard size for AFLW2000 images is 450x450
            img_size = (450, 450) 
            
            # 3. Run the PnP Algorithm
            results = calculate_head_pose(points_2D, img_size)
            
            if results is not None:
                successful_frames += 1
                
                # 4. Calculate Absolute Errors
                yaw_err = abs(gt_yaw - results['yaw'])
                pitch_err = abs(gt_pitch - results['pitch'])
                
                yaw_errors.append(yaw_err)
                pitch_errors.append(pitch_err)
                latencies.append(results['latency_ms'])
                
        except Exception as e:
            continue # Skip corrupted files

    # ==========================================
    # 4. CALCULATE FINAL METRICS (MAE)
    # ==========================================
    if successful_frames > 0:
        mae_yaw = np.mean(yaw_errors)
        mae_pitch = np.mean(pitch_errors)
        avg_latency = np.mean(latencies)
        
        print("\n" + "="*40)
        print(" BENCHMARK RESULTS ")
        print("="*40)
        print(f"Total Images Processed : {successful_frames}")
        print(f"Mean Absolute Error (Yaw)   : {mae_yaw:.2f} degrees")
        print(f"Mean Absolute Error (Pitch) : {mae_pitch:.2f} degrees")
        print(f"Average Processing Latency  : {avg_latency:.4f} ms per frame")
        print("="*40)
    else:
        print("No valid data processed. Please check the dataset path.")

if __name__ == "__main__":
    DATASET_DIRECTORY = "./AFLW2000" 
    run_benchmark(DATASET_DIRECTORY)