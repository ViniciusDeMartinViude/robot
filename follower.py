import time
import numpy as np
import cv2
import pybullet as p
import pybullet_data
from ultralytics import YOLO


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def get_biggest_detection(result):
    """
    Returns (xyxy, cls_id, conf) for the biggest bbox by area, or None if no detections.
    xyxy: (x1,y1,x2,y2) in pixels (floats)
    """
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None

    # xyxy: Nx4, conf: Nx1, cls: Nx1
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls  = boxes.cls.cpu().numpy().astype(int)

    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    idx = int(np.argmax(areas))
    return xyxy[idx], cls[idx], float(conf[idx])


def main():
    # -----------------------
    # Config
    # -----------------------
    webcam_index = 0
    model_path = "yolov8n.pt"   # lightweight default
    conf_thres = 0.35

    # Robot follow behavior (tune during lecture)
    # Higher = more aggressive movement
    gain_yaw = 0.040
    gain_pitch = 0.040

    # Limit joints to keep it stable
    yaw_joint = 0     # base-ish joint
    pitch_joint = 3   # mid joint for up/down-ish
    max_joint_step = 0.03  # rad per frame

    # If no detection, slowly relax to neutral
    relax_speed = 0.01

    # -----------------------
    # Start webcam
    # -----------------------
    cap = cv2.VideoCapture(webcam_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Try webcam_index=1 or check permissions.")

    # Lower latency settings (may or may not be supported depending on webcam/driver)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Read one frame to get size
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Could not read from webcam.")
    h, w = frame.shape[:2]

    # -----------------------
    # Start PyBullet simulation
    # -----------------------
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    p.resetDebugVisualizerCamera(
        cameraDistance=1.6,
        cameraYaw=35,
        cameraPitch=-25,
        cameraTargetPosition=[0.4, 0.0, 0.35]
    )

    robot_id = p.loadURDF("kuka_iiwa/model.urdf", useFixedBase=True)

    # Print joints (helpful in lecture)
    # for j in range(p.getNumJoints(robot_id)):
    #     info = p.getJointInfo(robot_id, j)
    #     print(j, info[1].decode("utf-8"), "link:", info[12].decode("utf-8"))

    # Neutral posture for the 7 joints
    neutral = [0.0, 0.6, 0.0, -1.1, 0.0, 0.8, 0.0]
    current = neutral.copy()

    # Set initial pose
    for j in range(7):
        p.resetJointState(robot_id, j, neutral[j])

    # -----------------------
    # Load YOLO
    # -----------------------
    model = YOLO(model_path)

    print("Running. Press ESC in the webcam window to quit.")
    last_time = time.time()

    while True:
        # Step the simulation a bit (keep GUI responsive)
        for _ in range(3):
            p.stepSimulation()

        ok, frame_bgr = cap.read()
        if not ok:
            break

        # YOLO expects RGB if passing numpy directly (ultralytics handles BGR too, but keep consistent)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        results = model.predict(source=frame_rgb, conf=conf_thres, verbose=False)
        result = results[0]

        biggest = get_biggest_detection(result)

        status_text = "NO DETECTION"
        target_dot = None

        if biggest is not None:
            (x1, y1, x2, y2), cls_id, conf = biggest
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5

            # Normalize center to [-1, +1], where (0,0) is image center
            nx = (cx - (w / 2)) / (w / 2)
            ny = (cy - (h / 2)) / (h / 2)

            # Follow mapping (heuristic):
            # - If object is on the right (nx>0), increase yaw (or decrease, depending on your robot orientation)
            # - If object is up (ny<0), pitch upward (sign may need flipping)
            yaw_delta = clamp(nx * gain_yaw, -max_joint_step, max_joint_step)
            pitch_delta = clamp(-ny * gain_pitch, -max_joint_step, max_joint_step)

            current[yaw_joint] += yaw_delta
            current[pitch_joint] += pitch_delta

            # Clamp to a reasonable range so it doesn't go wild
            current[yaw_joint] = clamp(current[yaw_joint], -2.2, 2.2)
            current[pitch_joint] = clamp(current[pitch_joint], -2.0, 0.0)

            status_text = f"FOLLOWING: cls={cls_id} conf={conf:.2f}"
            target_dot = (int(cx), int(cy))

        else:
            # Relax toward neutral when nothing is detected
            for j in range(7):
                diff = neutral[j] - current[j]
                step = clamp(diff, -relax_speed, relax_speed)
                current[j] += step

        # Apply joint targets
        for j in range(7):
            p.setJointMotorControl2(
                bodyIndex=robot_id,
                jointIndex=j,
                controlMode=p.POSITION_CONTROL,
                targetPosition=current[j],
                force=200
            )

        # Draw YOLO annotations on the webcam window
        annotated = result.plot()  # RGB image with boxes
        annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)

        # Draw the "biggest object center" marker
        if target_dot is not None:
            cv2.circle(annotated_bgr, target_dot, 6, (0, 255, 255), -1)

        cv2.putText(
            annotated_bgr, status_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA
        )

        cv2.imshow("Webcam + YOLO (biggest object)", annotated_bgr)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break

        # (Optional) crude fps limiter
        now = time.time()
        dt = now - last_time
        last_time = now
        # If you want, you can print FPS:
        # print(f"FPS: {1.0/max(dt,1e-6):.1f}")

    cap.release()
    cv2.destroyAllWindows()
    p.disconnect()


if __name__ == "__main__":
    main()
