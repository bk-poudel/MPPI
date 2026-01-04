import mujoco
import numpy as np
from MujocoSim import FR3Sim
my_robot = FR3Sim(xml_path="assets/fr3_on_table.xml")
while True:
    my_robot.step()
    my_robot.render()
    if my_robot.viewer.is_alive is False:
        break
my_robot.close()