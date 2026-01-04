#!/usr/bin/env python3
import time
import numpy as np
from MujocoSim import FR3Sim
def main():
    robot = FR3Sim()
    dt = 0.005
    try:
        # Get the address for the slider joint's velocity
        joint_id = robot.model.joint("redblock_slide").id
        qvel_adr = robot.model.jnt_dofadr[joint_id]
        print(f"Successfully linked to X-axis slider.")
    except Exception as e:
        print(f"Error: Could not find 'redblock_slide' in XML. {e}")
        return
    print("Animating block along X-axis (Red/Green axis)...")
    start_time = time.time()
    try:
        while True:
            current_time = time.time() - start_time
            # To oscillate 1.5m total distance (amplitude = 0.75m), we need position x(t) = 0.75 * sin(omega * t).
            # Velocity is the derivative: v(t) = 0.75 * omega * cos(omega * t).
            # Let's pick a frequency f = 0.5 Hz, so omega = 2 * pi * 0.5 = pi.
            freq = 0.15
            omega = 2.0 * np.pi * freq
            amplitude = 0.75  # 1.5m total range means +/- 0.75m from center
            velocity = amplitude * omega * np.cos(omega * current_time)
            if hasattr(robot, 'data'):
                # This now moves X because the XML defines the joint axis as 1 0 0
                robot.data.qvel[qvel_adr] = velocity
            # 2. STEP PHYSICS
            if hasattr(robot, 'step'):
                robot.step()
            # 3. PRINT X POSITION
            if int(current_time * 100) % 50 == 0:
                x_pos = robot.data.body("redblock").xpos[0]
                print(f"Time: {current_time:.2f}s | Block X-Pos: {x_pos:.4f}")
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        robot.close()
if __name__ == "__main__":
    main()