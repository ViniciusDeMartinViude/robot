import pybullet as p
import pybullet_data
import time

def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")

    robot_id = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)

    # KUKA iiwa in PyBullet often uses link 6 as the last link (end area),
    # but we will verify by printing joint/link names:
    for j in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, j)
        print(j, info[12].decode("utf-8"))  # link name

    
    ee_link = 6

    # Target position in world coords (x,y,z)
    target_pos = [0.6, 0.0, 0.5]

    while True:
        # Solve IK for joint angles to reach target_pos
        joint_positions = p.calculateInverseKinematics(robot_id, ee_link, target_pos)

        # Apply IK result to joints (0..6)
        for j in range(7):
            p.setJointMotorControl2(
                robot_id, j,
                controlMode=p.POSITION_CONTROL,
                targetPosition=joint_positions[j],
                force=200
            )

        p.stepSimulation()
        time.sleep(1.0 / 240.0)

if __name__ == "__main__":
    main()
