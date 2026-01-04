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
def mppi_rollout(number_of_samples, number_of_trajectories):
    q,dq=my_robot.get_state()
    q=torch.tensor(q,dtype=torch.float32).to(device)
    dq=torch.tensor(dq,dtype=torch.float32).to(device)
    for i in range(number_of_samples):
        tau=torch.tensor(init_tau,dtype=torch.float32).to(device)
        noise=torch.randn((number_of_trajectories,my_robot.nv),dtype=torch.float32).to(device)*0.5
        tau+=noise
        my_robot.set_state(q.cpu().numpy(),dq.cpu().numpy())
        collision_list=[]
        position_error_list=[]
        orientation_error_list=[]
        torque_list=[]
        for t in range(int(number_of_trajectories)):
            my_robot.step(tau[t].cpu().numpy())
            collision=my_robot.check_collision()
            ee_pose=my_robot.get_ee_pose()
            position_error=np.linalg.norm(ee_pose[:3,3]-my_robot.target_position)
            R_current=ee_pose[:3,:3]
            R_diff=R_current.T @ target_orientation
            angle_error=np.arccos((np.trace(R_diff)-1)/2)
            collision_list.append(collision)
            position_error_list.append(position_error)
            orientation_error_list.append(angle_error)
            torque_list.append(np.linalg.norm(tau[t].cpu().numpy()))
        total_reward=reward(collision_list,position_error_list,orientation_error_list,torque_list)
def reward(collision,position_error,orientation_error,torque):
    return collision*[(abs(position_error))*1000+abs(orientation_error)*500*abs(torque**2)]
