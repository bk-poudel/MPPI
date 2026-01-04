import mujoco
import numpy as np
from mujoco import MjSim, MjViewer
from MujocoSim import FR3Sim
my_robot = FR3Sim(xml_path="assets/fr3_on_table.xml", use_viewer=True)