import mujoco
import numpy as np
from MujocoSim import FR3Sim
import time
import torch
import jax
my_robot = FR3Sim(xml_path="assets/fr3_on_table.xml")
my_robot.reset()
horizon_time = 1.0
number_of_trajectories=horizon_time/my_robot.dt
number_of_samples=500
q=my_robot.get_state()[0]
R=my_robot.get_pose(q)[:3,:3]
R_z_90 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
target_orientation = R @ R_z_90
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
init_tau=np.zeros((number_of_trajectories,my_robot.nv))
def mppi_rollout(number_of_samples, number_of_trajectories, q, u_traj):
    q,dq=my_robot.get_state()
    q=torch.tensor(q,dtype=torch.float32).to(device)
    dq=torch.tensor(dq,dtype=torch.float32).to(device)
def reward(collision,position_error,orientation_error,torque):
    return collision*[(abs(position_error))*1000+abs(orientation_error)*500*abs(torque**2)]
