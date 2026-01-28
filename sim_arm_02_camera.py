import pybullet as p
import pybullet_data
import numpy as np
import time

def get_camera_image(width=640, height=480):
    # Simple fixed camera looking at the robot
    cam_target = [0.4, 0.0, 0.4]
    cam_pos    = [1.2, 0.0, 0.9]
    cam_up     = [0.0, 0.0, 1.0]

    view = p.computeViewMatrix(cam_pos, cam_target, cam_up)
    proj = p.computeProjectionMatrixFOV(fov=60, aspect=width/height, nearVal=0.02, farVal=5.0)

    img = p.getCameraImage(width, height, view, proj, renderer=p.ER_BULLET_HARDWARE_OPENGL)
    # img[2] is RGBA
    rgba = np.array(img[2], dtype=np.uint8).reshape((height, width, 4))
    rgb = rgba[:, :, :3]
    return rgb

def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot_id = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)

    while True:
        p.stepSimulation()
        rgb = get_camera_image()
        # For now we won’t display it; later this becomes YOLO input
        time.sleep(1.0/240.0)

if __name__ == "__main__":
    main()
