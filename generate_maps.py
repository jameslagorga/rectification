import numpy as np
import cv2
import argparse
import os
import glob
from itertools import combinations

def find_latest_calico_dir(base_path):
    """Finds the most recent 'calico_output_*' directory."""
    search_path = os.path.join(base_path, 'calico_output_*')
    dirs = glob.glob(search_path)
    if not dirs:
        raise FileNotFoundError(f"No calico output directories found in '{base_path}'")
    # Sort directories by name (which includes a timestamp)
    latest_dir = sorted(dirs)[-1]
    print(f"Found latest calico output directory: {latest_dir}")
    return latest_dir

def parse_calico_output(calibration_data):
    """
    Parses the string data from calico's camera_cali_incremental.txt.
    """
    lines = calibration_data.strip().split('\n')
    num_cameras = int(lines[0])
    
    cameras = {}
    for i in range(num_cameras):
        parts = lines[i+1].split()
        cam_name = parts[0]
        
        data = [float(p) for p in parts[1:]]
        
        K = np.array(data[0:9]).reshape(3, 3)
        R = np.array(data[9:18]).reshape(3, 3)
        t = np.array(data[18:21]).reshape(3, 1)
        D = np.array(data[21:26]).reshape(5, 1)
        
        cameras[cam_name] = {'K': K, 'D': D, 'R': R, 't': t}
        
    return cameras

def generate_rectification_for_pair(cam1_name, cam2_name, cameras, image_size):
    """
    Computes and saves rectification maps for a given pair of cameras.
    """
    print(f"--- Generating rectification maps for pair: ({cam1_name}, {cam2_name}) ---")
    
    cam1_data = cameras[cam1_name]
    cam2_data = cameras[cam2_name]

    K1, D1, R1, t1 = cam1_data['K'], cam1_data['D'], cam1_data['R'], cam1_data['t']
    K2, D2, R2, t2 = cam2_data['K'], cam2_data['D'], cam2_data['R'], cam2_data['t']

    # Calculate the relative transformation from camera 1 to camera 2
    R_rel = R2 @ R1.T
    t_rel = t2 - (R_rel @ t1)

    # Perform stereo rectification
    R1_rect, R2_rect, P1_rect, P2_rect, Q, roi1, roi2 = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R_rel, t_rel,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1
    )

    # Compute the undistortion and rectification maps
    map1x, map1y = cv2.initUndistortRectifyMap(K1, D1, R1_rect, P1_rect, image_size, cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(K2, D2, R2_rect, P2_rect, image_size, cv2.CV_32FC1)

    # Save results to a uniquely named file on the shared NFS volume
    output_dir = '/mnt/nfs/calibration/rectification'
    os.makedirs(output_dir, exist_ok=True)
    output_filename = f'{output_dir}/rectification_maps_{cam1_name[-1]}_{cam2_name[-1]}.npz'
    
    np.savez(
        output_filename,
        image_size=image_size,
        K1=K1, D1=D1,
        K2=K2, D2=D2,
        R_rel=R_rel, t_rel=t_rel,
        R1_rect=R1_rect, R2_rect=R2_rect,
        P1_rect=P1_rect, P2_rect=P2_rect,
        Q=Q,
        map1x=map1x, map1y=map1y,
        map2x=map2x, map2y=map2y
    )
    print(f"Rectification maps saved to '{output_filename}'")

def main():
    # The base directory where calico outputs are stored
    calico_base_dir = '/mnt/nfs/calibration'

    try:
        latest_calico_dir = find_latest_calico_dir(calico_base_dir)
        calib_file_path = os.path.join(latest_calico_dir, 'camera_cali_incremental.txt')
        
        with open(calib_file_path, 'r') as f:
            calibration_data = f.read()
            
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return

    # --- IMPORTANT ---
    # Adjust this to the actual resolution of the images you want to rectify.
    image_width = 1280
    image_height = 720
    image_size = (image_width, image_height)

    # Parse the calibration data
    cameras = parse_calico_output(calibration_data)
    camera_names = sorted(cameras.keys())

    # Generate rectification maps for all unique pairs of cameras
    for cam1_name, cam2_name in combinations(camera_names, 2):
        generate_rectification_for_pair(cam1_name, cam2_name, cameras, image_size)

if __name__ == '__main__':
    main()
