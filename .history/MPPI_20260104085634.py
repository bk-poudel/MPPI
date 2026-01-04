import os
import time
import jax
import jax.numpy as jnp
from jax import vmap, lax
from functools import partial
import mujoco
from mujoco import mjx
import mujoco.viewer
import numpy as np
# --- HYPERPARAMETERS ---
K = 500           
H = 30            
LAMBDA = 0.1      
SIGMA = 4.0       
DT = 0.01         
class FullGPUMPPI:
    def __init__(self, xml_path):
        # Load Model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "redblock")
        self.ee_site_id = 0 
        # MJX setup
        self.mjx_model = mjx.put_model(self.model)
        self.nu = self.model.nu
        # Initial State on GPU
        self.data = mujoco.MjData(self.model)
        # Set Home Position
        home_pose = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
        self.data.qpos[:7] = home_pose
        mujoco.mj_forward(self.model, self.data)
        # Move simulation state to GPU
        self.mjx_data = mjx.put_data(self.model, self.data)
        # Capture Initial Orientation (GPU)
        self.initial_gripper_mat = jnp.array(self.data.site_xmat[self.ee_site_id]).reshape(3, 3)
        self.u_plan = jnp.zeros((H, self.nu))
        self.key = jax.random.PRNGKey(42)
    @partial(jax.jit, static_argnums=(0,))
    def _rollout_fn(self, sim_state, control_seq, noise_seq, target_pos, target_mat, floor_z):
        """Internal MPPI 'Imagination' Rollout"""
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            d = d.replace(ctrl=u_nom + epsilon)
            d = mjx.step(self.mjx_model, d)
            ee_pos = d.site_xpos[self.ee_site_id]
            dist_sq = jnp.sum(jnp.square(ee_pos - target_pos))
            curr_ee_mat = d.site_xmat[self.ee_site_id].reshape(3, 3)
            mat_diff = curr_ee_mat - target_mat
            quat_cost = jnp.sum(jnp.square(mat_diff))
            z_limit_cost = jnp.where(floor_z - ee_pos[2] > 0, jnp.square(floor_z - ee_pos[2]) * 20000.0, 0.0)
            step_cost = (dist_sq * 5000.0) + (quat_cost * 2500.0) + z_limit_cost + jnp.sum(jnp.square(d.qvel)) * 0.5
            return (d, total_cost + step_cost), None
        (d_final, total_cost), _ = lax.scan(step_fn, (sim_state, 0.0), (control_seq, noise_seq))
        return total_cost
    @partial(jax.jit, static_argnums=(0,))
    def step_simulation(self, sim_data, u_plan, key):
        """The core loop running entirely on GPU"""
        # 1. Get Target Info from current GPU state
        block_pos = sim_data.xpos[self.target_body_id]
        target_pos = block_pos.at[2].add(0.04)
        floor_z = block_pos[2]
        # 2. MPPI Optimization
        subkey, key = jax.random.split(key)
        noise = jax.random.normal(subkey, (K, H, self.nu)) * SIGMA
        costs = vmap(self._rollout_fn, in_axes=(None, None, 0, None, None, None))(
            sim_data, u_plan, noise, target_pos, self.initial_gripper_mat, floor_z
        )
        weights = jax.nn.softmax(-costs / LAMBDA)
        best_u_seq = u_plan + jnp.sum(weights[:, None, None] * noise, axis=0)
        # 3. Apply the first action to the simulation
        actual_action = best_u_seq[0]
        new_sim_data = mjx.step(self.mjx_model, sim_data.replace(ctrl=actual_action))
        # 4. Shift plan for next iteration
        new_u_plan = jnp.roll(best_u_seq, -1, axis=0).at[-1].set(0)
        return new_sim_data, new_u_plan, key
def run_everything_on_gpu():
    xml_path = "assets/fr3_on_table.xml"
    sim = FullGPUMPPI(xml_path)
    print(f"Device: {jax.devices()[0]}")
    print("Compiling Full GPU Loop...")
    # Warmup
    sim.mjx_data, sim.u_plan, sim.key = sim.step_simulation(sim.mjx_data, sim.u_plan, sim.key)
    # We still use the CPU viewer, but only for visualization (once every few steps)
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        while viewer.is_running():
            start = time.perf_counter()
            # RUN PHYSICS + MPPI ON GPU
            sim.mjx_data, sim.u_plan, sim.key = sim.step_simulation(sim.mjx_data, sim.u_plan, sim.key)
            # Update the viewer (Move data GPU -> CPU only for the eyes)
            if viewer.is_running():
                mjx.get_data_into(sim.data, sim.model, sim.mjx_data)
                viewer.sync()
            # Real-time sync
            elapsed = time.perf_counter() - start
            if elapsed < DT:
                time.sleep(DT - elapsed)
if __name__ == "__main__":
    run_everything_on_gpu()