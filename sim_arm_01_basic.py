import pybullet as p
import pybullet_data
import time
import math

def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)

    p.loadURDF("plane.urdf")

    robot_id = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)

    num_joints = p.getNumJoints(robot_id)
    print(f"Number of joints in the robot: {num_joints}")

    for j in range(num_joints):
        info = p.getJointInfo(robot_id, j)
        joint_name = info[1].decode('utf-8')
        joint_type = info[2]

        print(j, joint_name, "type:", joint_type)

    t = 0.0
    while True:
        t += 0.01
        # iiwa has 7 revolute joints (0..6)
        for j in range(min(7, num_joints)):
            angle = 0.5 * math.sin(t + j * 0.3)
            p.setJointMotorControl2(
                bodyIndex=robot_id,
                jointIndex=j,
                controlMode=p.POSITION_CONTROL,
                targetPosition=angle,
                force=200
            )

        p.stepSimulation()
        time.sleep(1.0 / 240.0)        

if __name__ == "__main__":
    main()