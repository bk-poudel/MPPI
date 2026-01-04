import mujoco
import numpy as np
from MujocoSim import FR3Sim
import time
import torch
import jax
my_robot = FR3Sim(xml_path="assets/fr3_on_table.xml")
my_robot.reset()
horizon_time = 1.0
number_of_trajectorues=horizon_time/my_robot.dt
number_of_samples=500
q=my_robot.get_qpos().copy()
R=my_robot.forward_kinematics(q)
device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
while True:
    target_pos = my_robot.data.body("redblock").xpos
    print("Target position:", target_pos)
