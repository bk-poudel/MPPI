#!/usr/bin/env python3
import time
import numpy as np
import faulthandler
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
faulthandler.enable()
from MujocoSim import FR3Sim
# ----------------------------
# Helpers
# ----------------------------
def _assert_T(T: np.ndarray) -> None:
    if not isinstance(T, np.ndarray) or T.shape != (4, 4):
        raise ValueError("Transform must be a (4,4) numpy array.")
    if not np.allclose(T[3, :], np.array([0, 0, 0, 1]), atol=1e-8):
        raise ValueError("Last row must be [0, 0, 0, 1].")
def _orthonormalize(Rm: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(Rm)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn
def _safe_close(robot) -> None:
    for name in ("close", "shutdown", "destroy", "stop", "disconnect", "terminate"):
        if hasattr(robot, name):
            try:
                getattr(robot, name)()
                return
            except Exception:
                pass
def _send_settle_torques(robot, dt: float, torque_send_arg: int, seconds: float = 0.2):
    """Send benign torque briefly to avoid abrupt teardown."""
    try:
        n_steps = max(1, int(seconds / dt))
        for _ in range(n_steps):
            q, _ = robot.get_state()
            tau = robot.get_gravity(q)
            robot.send_joint_torque(tau, torque_send_arg)
            time.sleep(dt)
    except Exception:
        pass
# ----------------------------
# Impedance gains
# ----------------------------
K_imp = np.diag([400.0, 400.0, 400.0, 40.0, 40.0, 40.0])
D_imp = np.diag([60.0, 60.0, 60.0, 6.0, 6.0, 6.0])
# ----------------------------
# Core control blocks
# ----------------------------
def _compute_tau_impedance(
    robot,
    q: np.ndarray,
    dq: np.ndarray,
    x_des: np.ndarray,
    R_des: np.ndarray,
    K: np.ndarray,
    D: np.ndarray,
):
    """Compute joint torques for impedance control given desired pose."""
    T = robot.get_pose(q)
    x = T[:3, 3]
    R_ee = _orthonormalize(T[:3, :3])
    J = robot.get_jacobian(q)
    J_spatial = np.block([
        [R_ee @ J[3:, :]],  # linear
        [R_ee @ J[:3, :]]   # angular
    ])
    twist = J_spatial @ dq
    pos_err = x - x_des
    R_err = _orthonormalize(R_ee @ R_des.T)
    rotvec_err = R.from_matrix(R_err).as_rotvec()
    err = np.concatenate([pos_err, rotvec_err])
    derr = twist
    wrench = -K @ err - D @ derr
    tau = J_spatial.T @ wrench + robot.get_gravity(q)
    return tau, twist, x, R_ee
def hold_pose_with_gripper(
    robot,
    x_hold: np.ndarray,
    R_hold: np.ndarray,
    hold_seconds: float,
    dt: float,
    K: np.ndarray,
    D: np.ndarray,
    gripper_cmd: int,
    verbose: bool = False,
):
    """
    Hold a pose using impedance while continuously sending gripper command:
      gripper_cmd = -10 close, +10 open (as per your wrapper)
    """
    n = max(1, int(np.ceil(hold_seconds / dt)))
    for k in range(n):
        q, dq = robot.get_state()
        tau, twist, x, R_ee = _compute_tau_impedance(robot, q, dq, x_hold, R_hold, K, D)
        robot.send_joint_torque(tau, gripper_cmd)
        time.sleep(dt)
    if verbose:
        print(f"[hold_pose_with_gripper] Held {hold_seconds:.2f}s with gripper_cmd={gripper_cmd}.")
def move_linear_slerp_impedance(
    robot,
    T_start: np.ndarray,
    T_goal: np.ndarray,
    duration: float,
    dt: float,
    K: np.ndarray,
    D: np.ndarray,
    gripper_cmd: int,
    tol_pos: float = 1e-3,
    tol_ori: float = 1e-2,
    tol_twist: float = 5e-3,
    min_progress: float = 0.6,
    verbose: bool = True,
) -> np.ndarray:
    """
    Linear position + SLERP orientation from T_start to T_goal, impedance control,
    sending torques with gripper_cmd each step.
    Returns final measured pose.
    """
    _assert_T(T_start)
    _assert_T(T_goal)
    steps = max(1, int(np.ceil(duration / dt)))
    x0 = T_start[:3, 3].copy()
    R0 = _orthonormalize(T_start[:3, :3].copy())
    xT = T_goal[:3, 3].copy()
    RT = _orthonormalize(T_goal[:3, :3].copy())
    slerp = Slerp([0.0, 1.0], R.from_matrix(np.stack([R0, RT], axis=0)))
    if verbose:
        print(f"[move] steps={steps}, dt={dt}, duration≈{steps*dt:.3f}s, gripper_cmd={gripper_cmd}")
    T_last = T_start.copy()
    for i in range(steps):
        t = (i + 1) / steps
        x_des = x0 + (xT - x0) * t
        R_des = _orthonormalize(slerp([t]).as_matrix()[0])
        q, dq = robot.get_state()
        tau, twist, x, R_ee = _compute_tau_impedance(robot, q, dq, x_des, R_des, K, D)
        robot.send_joint_torque(tau, gripper_cmd)
        time.sleep(dt)
        # termination check (final goal)
        if t >= min_progress:
            pos_goal = x - xT
            R_goal = _orthonormalize(R_ee @ RT.T)
            ori_goal = R.from_matrix(R_goal).as_rotvec()
            if (np.linalg.norm(pos_goal) < tol_pos and
                np.linalg.norm(ori_goal) < tol_ori and
                np.linalg.norm(twist) < tol_twist):
                if verbose:
                    print(f"[move] Converged at {i+1}/{steps} "
                          f"pos={np.linalg.norm(pos_goal):.3e} "
                          f"ori={np.linalg.norm(ori_goal):.3e} "
                          f"twist={np.linalg.norm(twist):.3e}")
                break
    # final pose read
    q, _ = robot.get_state()
    T_last = robot.get_pose(q)
    return T_last
def translate_along_ee_local_z(T: np.ndarray, dz_m: float) -> np.ndarray:
    """Translate pose along EE local +Z by dz_m meters."""
    _assert_T(T)
    Tout = T.copy()
    Rm = _orthonormalize(Tout[:3, :3])
    z_dir = Rm[:, 2]  # local +Z in world
    Tout[:3, 3] = Tout[:3, 3] + dz_m * z_dir
    return Tout
# ----------------------------
# High-level: go to target, pick, place
# ----------------------------
def go_to_pose_slerp_pick_place(
    robot,
    target_T: np.ndarray,
    dt: float = 0.005,
    K: np.ndarray = K_imp,
    D: np.ndarray = D_imp,
    # move settings
    approach_duration: float = 30.0,
    post_shift_m: float = 0.13, 
    post_shift_duration: float = 2.0,
    # grasp + basket
    close_hold_s: float = 2.0,
    lift_world_z_m: float = 0.10,
    lift_duration: float = 3.0,
    basket_pos: np.ndarray = np.array([0.3, -0.55, 0.3], dtype=float),
    basket_move_duration: float = 8.0,
    basket_hold_s: float = 4.0,
    open_last_s: float = 1.0,
    verbose: bool = True,
):
    """
    Sequence:
      1) Move to target_T (gripper open during approach)
      2) Post-shift +0.5cm along EE local +Z (gripper open)
      3) Hold + close gripper (-10)
      4) Lift in world +Z while keeping closed (-10)
      5) Move to basket while keeping closed (-10)
      6) Hold at basket then open (+10) for last open_last_s
    """
    _assert_T(target_T)
    basket_pos = np.array(basket_pos, dtype=float).reshape(3,)
    # current pose
    q0, _ = robot.get_state()
    T0 = robot.get_pose(q0)
    # 1) move to target with gripper OPEN (cmd=+10)
    if verbose:
        print("[Task] Moving to target pose (gripper open)...")
    T_reached = move_linear_slerp_impedance(
        robot, T0, target_T,
        duration=approach_duration, dt=dt, K=K, D=D,
        gripper_cmd=10,  # open
        verbose=verbose
    )
    # 2) post shift (FIXED) along EE local Z, gripper OPEN
    if post_shift_m and post_shift_m > 0:
        T_shift = translate_along_ee_local_z(T_reached, post_shift_m)
        if verbose:
            print(f"[Task] Post shift +{post_shift_m*100:.1f}cm along EE local +Z (gripper open)...")
        T_reached = move_linear_slerp_impedance(
            robot, T_reached, T_shift,
            duration=post_shift_duration, dt=dt, K=K, D=D,
            gripper_cmd=10,  # open
            verbose=verbose
        )
    # refresh hold pose
    q, _ = robot.get_state()
    T_curr = robot.get_pose(q)
    x_curr = T_curr[:3, 3].copy()
    R_curr = _orthonormalize(T_curr[:3, :3].copy())
    # 3) hold + CLOSE gripper
    if verbose:
        print("[Task] Holding and closing gripper (-10)...")
    hold_pose_with_gripper(robot, x_curr, R_curr, hold_seconds=close_hold_s,
                           dt=dt, K=K, D=D, gripper_cmd=-10, verbose=verbose)
    # 4) lift in WORLD +Z while keeping closed
    q, _ = robot.get_state()
    T_curr = robot.get_pose(q)
    T_lift = T_curr.copy()
    T_lift[:3, 3] = T_lift[:3, 3] + np.array([0.0, 0.0, lift_world_z_m], dtype=float)
    if verbose:
        print(f"[Task] Lifting +{lift_world_z_m*100:.0f}cm in world +Z (keep closed)...")
    T_after_lift = move_linear_slerp_impedance(
        robot, T_curr, T_lift,
        duration=lift_duration, dt=dt, K=K, D=D,
        gripper_cmd=-10,  # keep closed
        verbose=verbose
    )
    # 5) move to basket (keep same orientation), keep closed
    q, _ = robot.get_state()
    T_now = robot.get_pose(q)
    R_now = _orthonormalize(T_now[:3, :3].copy())
    T_basket = np.eye(4)
    T_basket[:3, :3] = R_now
    T_basket[:3, 3] = basket_pos
    if verbose:
        print(f"[Task] Moving to basket at {basket_pos} (keep closed)...")
    T_at_basket = move_linear_slerp_impedance(
        robot, T_after_lift, T_basket,
        duration=basket_move_duration, dt=dt, K=K, D=D,
        gripper_cmd=-10,  # closed
        verbose=verbose
    )
    # 6) hold at basket: closed first, then open for last open_last_s seconds
    q, _ = robot.get_state()
    T_hold = robot.get_pose(q)
    x_hold = T_hold[:3, 3].copy()
    R_hold = _orthonormalize(T_hold[:3, :3].copy())
    if verbose:
        print(f"[Task] Holding at basket for {basket_hold_s}s, opening for last {open_last_s}s...")
    closed_first = max(0.0, basket_hold_s - open_last_s)
    if closed_first > 0:
        hold_pose_with_gripper(robot, x_hold, R_hold, hold_seconds=closed_first,
                               dt=dt, K=K, D=D, gripper_cmd=-10, verbose=False)
    hold_pose_with_gripper(robot, x_hold, R_hold, hold_seconds=open_last_s,
                           dt=dt, K=K, D=D, gripper_cmd=10, verbose=False)
    if verbose:
        print("[Task] Done.")
# ----------------------------
# Demo
# ----------------------------
def main():
    robot = FR3Sim()
    time.sleep(8)
    try:
        q0, _ = robot.get_state()
        T0 = robot.get_pose(q0)
        print("Initial pose (T0):\n", T0)
        T_cam_pose = np.array([
            [ 0.7921111 , -0.27134523,  0.5467465 , -0.3483054 ],
            [ 0.608171  ,  0.42694998, -0.66920984, -0.04996094],
            [-0.05184653,  0.8626039 ,  0.5032161 ,  1.8593602],
            [ 0.0       ,  0.0       ,  0.0       ,  1.0       ],
        ], dtype=float)
        T_cam_pose[2,3]-=1.5
        T_ee_cam = np.array([
            [ 0, -1, 0, -0.05],
            [ 1,  0, 0, -0.06],
            [ 0,  0, 1, +0.0584],
            [ 0,  0, 0, 1],
        ], dtype=float)
        Tz90 = np.array([
            [0.0, -1.0, 0.0, 0.0],
            [1.0,  0.0, 0.0, 0.0],
            [0.0,  0.0, 1.0, 0.0],
            [0.0,  0.0, 0.0, 1.0],
        ], dtype=float)
        T_target = T0 @ T_ee_cam @ T_cam_pose @ Tz90
        print("Target pose (T_target):\n", T_target)
        go_to_pose_slerp_pick_place(
            robot,
            target_T=T_target,
            dt=0.005,
            basket_pos=np.array([0.35, -0.57, 0.3], dtype=float),
            approach_duration=20.0,
            post_shift_m=0.15,          # ✅ 0.5cm
            post_shift_duration=8.0,
            close_hold_s=2.0,
            lift_world_z_m=0.25,
            lift_duration=3.0,
            basket_move_duration=10.0,
            basket_hold_s=5.0,
            open_last_s=2.0,
            verbose=True,
        )
        _send_settle_torques(robot, dt=0.005, torque_send_arg=10, seconds=0.2)
    finally:
        _safe_close(robot)
        time.sleep(0.1)
if __name__ == "__main__":
    main()
