#!/usr/bin/env python3
import time
import numpy as np
import faulthandler
from scipy.spatial.transform import Rotation as R
faulthandler.enable()
from MujocoSim import FR3Sim
# ----------------------------
# Impedance Gains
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
# Core Movement with Animation Logic
# ----------------------------
def move_to_moving_block(
    robot,
    block_name: str,
    duration: float,
    dt: float,
    K: np.ndarray,
    D: np.ndarray,
    gripper_cmd: int,
):
    """
    Moves the robot to track the block while animating the block's movement.
    """
    steps = max(1, int(np.ceil(duration / dt)))
    R_des = R.from_euler('xyz', [np.pi, 0, 0]).as_matrix() # Top-down grasp
    print(f"[Task] Animating and tracking {block_name}...")
    for i in range(steps):
        current_time = i * dt
        # 1. ANIMATION: Apply oscillating force (Sine wave)
        # This makes the block slide back and forth on its Y-axis joint
        if hasattr(robot, 'data'):
            joint_id = robot.model.joint(f"{block_name}_redblock_slide").id
            # Force = Amplitude * sin(frequency * time)
            push_force = 0.15 * np.sin(2.0 * np.pi * 0.5 * current_time)
            robot.data.qfrc_applied[joint_id] = push_force
        # 2. PERCEPTION: Get the block's current pos from the engine
        block_pos = robot.data.body(block_name).xpos.copy()
        # Adjust target: slightly above the block until the very end
        z_offset = 0.05 if i < (steps * 0.8) else 0.01 
        x_des = block_pos + np.array([0, 0, z_offset])
        # 3. CONTROL
        q, dq = robot.get_state()
        tau, _, _, _ = _compute_tau_impedance(robot, q, dq, x_des, R_des, K, D)
        robot.send_joint_torque(tau, gripper_cmd)
        time.sleep(dt)
def main():
    robot = FR3Sim()
    dt = 0.005
    time.sleep(2)
    try:
        # STEP 1: Track the block while it slides back and forth
        # This creates the "Animation" feel
        move_to_moving_block(robot, "redblock", duration=6.0, dt=dt, 
                             K=K_imp, D=D_imp, gripper_cmd=10)
        # STEP 2: Grabbing
        # Once we stop the animation loop, we apply a steady force to hold it
        print("[Task] Closing Gripper...")
        for _ in range(int(1.5/dt)):
            q, dq = robot.get_state()
            block_pos = robot.data.body("redblock").xpos.copy()
            tau, _, _, _ = _compute_tau_impedance(robot, q, dq, block_pos, 
                                                R.from_euler('xyz', [np.pi, 0, 0]).as_matrix(), K_imp, D_imp)
            robot.send_joint_torque(tau, -10) # Close
            time.sleep(dt)
        # STEP 3: Lift
        print("[Task] Lifting...")
        q, _ = robot.get_state()
        curr_pos = robot.get_pose(q)[:3, 3]
        for i in range(int(2.0/dt)):
            z_up = (i * dt) * 0.1
            x_des = curr_pos + np.array([0, 0, z_up])
            q, dq = robot.get_state()
            tau, _, _, _ = _compute_tau_impedance(robot, q, dq, x_des, R.from_euler('xyz', [np.pi, 0, 0]).as_matrix(), K_imp, D_imp)
            robot.send_joint_torque(tau, -10)
            time.sleep(dt)
        print("[Task] Done!")
    finally:
        robot.close()
if __name__ == "__main__":
    main()