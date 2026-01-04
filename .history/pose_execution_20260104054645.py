#!/usr/bin/env python3
import time
import numpy as np
import faulthandler
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
faulthandler.enable()
# Assuming your FR3Sim wrapper gives access to the underlying MuJoCo 'sim' or 'data'
from MujocoSim import FR3Sim
# ----------------------------
# Helpers & Impedance Gains
# ----------------------------
K_imp = np.diag([400.0, 400.0, 400.0, 40.0, 40.0, 40.0])
D_imp = np.diag([60.0, 60.0, 60.0, 6.0, 6.0, 6.0])
def _orthonormalize(Rm: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(Rm)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn
def _compute_tau_impedance(robot, q, dq, x_des, R_des, K, D):
    T = robot.get_pose(q)
    x = T[:3, 3]
    R_ee = _orthonormalize(T[:3, :3])
    J = robot.get_jacobian(q)
    J_spatial = np.block([[R_ee @ J[3:, :]], [R_ee @ J[:3, :]]])
    twist = J_spatial @ dq
    pos_err = x - x_des
    R_err = _orthonormalize(R_ee @ R_des.T)
    rotvec_err = R.from_matrix(R_err).as_rotvec()
    err = np.concatenate([pos_err, rotvec_err])
    wrench = -K @ err - D @ twist
    tau = J_spatial.T @ wrench + robot.get_gravity(q)
    return tau, twist, x, R_ee
# ----------------------------
# Core Movement with Dynamic Block Physics
# ----------------------------
def move_to_moving_block(
    robot,
    block_name: str,
    duration: float,
    dt: float,
    K: np.ndarray,
    D: np.ndarray,
    gripper_cmd: int,
    apply_push: float = 0.05 # Newtons to push the block sideways
):
    """
    Moves the robot to the CURRENT position of the block while 
    simultaneously pushing the block sideways in the physics engine.
    """
    steps = max(1, int(np.ceil(duration / dt)))
    # Define a standard 'grasp' orientation (looking down)
    # Adjust this R_des based on how your gripper needs to face the cylinder
    R_des = R.from_euler('xyz', [np.pi, 0, 0]).as_matrix()
    print(f"[Task] Tracking {block_name} for {duration}s...")
    for i in range(steps):
        # 1. APPLY PHYSICS: Push the block sideways
        # This makes the cylinder move dynamically during the simulation
        if hasattr(robot, 'data'):
            # Apply force to the joint of the redblock
            joint_id = robot.model.joint(f"{block_name}_slide").id
            robot.data.qfrc_applied[joint_id] = apply_push
        # 2. PERCEPTION: Get the block's current real-time position
        # We add an offset so the gripper is above/at the block
        block_pos = robot.data.body(block_name).xpos.copy()
        x_des = block_pos + np.array([0, 0, 0.02]) # slight Z offset to not crush it
        # 3. CONTROL: Compute Impedance Torques
        q, dq = robot.get_state()
        tau, _, _, _ = _compute_tau_impedance(robot, q, dq, x_des, R_des, K, D)
        # 4. STEP: Send to robot
        robot.send_joint_torque(tau, gripper_cmd)
        time.sleep(dt)
def hold_and_lift(robot, lift_height, duration, dt, K, D, gripper_cmd):
    """Lifts the object while still applying the sideways push logic if needed."""
    steps = max(1, int(np.ceil(duration / dt)))
    q, _ = robot.get_state()
    T_start = robot.get_pose(q)
    x_start = T_start[:3, 3]
    R_des = _orthonormalize(T_start[:3, :3])
    for i in range(steps):
        t = i / steps
        x_des = x_start + np.array([0, 0, lift_height * t])
        q, dq = robot.get_state()
        tau, _, _, _ = _compute_tau_impedance(robot, q, dq, x_des, R_des, K, D)
        # Still apply push so it keeps moving sideways while being lifted? 
        # (Optional: stop push once gripped)
        robot.send_joint_torque(tau, gripper_cmd)
        time.sleep(dt)
# ----------------------------
# Main Execution
# ----------------------------
def main():
    robot = FR3Sim()
    dt = 0.005
    time.sleep(2) # Wait for Sim to settle
    try:
        # Step 1: Approach the moving block while it's sliding
        # Gripper OPEN (10)
        move_to_moving_block(robot, "redblock", duration=5.0, dt=dt, 
                             K=K_imp, D=D_imp, gripper_cmd=10, apply_push=0.08)
        # Step 2: Close Gripper and Hold (-10)
        print("[Task] Grabbing...")
        for _ in range(int(1.0/dt)):
            q, dq = robot.get_state()
            # Hold current position
            tau, _, _, _ = _compute_tau_impedance(robot, q, dq, robot.data.body("redblock").xpos, 
                                                R.from_euler('xyz', [np.pi, 0, 0]).as_matrix(), K_imp, D_imp)
            robot.send_joint_torque(tau, -10)
            time.sleep(dt)
        # Step 3: Lift the block
        print("[Task] Lifting...")
        hold_and_lift(robot, lift_height=0.2, duration=3.0, dt=dt, K=K_imp, D=D_imp, gripper_cmd=-10)
        print("[Task] Success.")
    finally:
        # Clean shutdown
        if hasattr(robot, 'close'):
            robot.close()
if __name__ == "__main__":
    main()