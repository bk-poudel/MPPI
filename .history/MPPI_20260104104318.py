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
K = 1000           
H = 20            
LAMBDA = 0.05      
SIGMA = 5       
DT = 0.01         
class FullGPUMPPI:
    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        # Stability fixes for MJX
        self.model.opt.solver = mujoco.mjtSolver.mjSOL_CG
        self.model.opt.iterations = 4
        # Cleanup geom properties for MJX compatibility
        self.model.geom_margin[:] = 0.0
        self.model.geom_gap[:] = 0.0
        for i in range(self.model.ngeom):
            self.model.geom_contype[i] = 0
            self.model.geom_conaffinity[i] = 0
        self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "redblock")
        self.ee_site_id = 0 
        self.mjx_model = mjx.put_model(self.model)
        self.nu = self.model.nu
        self.data = mujoco.MjData(self.model)
        # Home Pose initialization
        home_pose = np.array([0, -0.785, 0, -2.356, 0, 1.571, 0.785])
        self.data.qpos[:7] = home_pose
        mujoco.mj_forward(self.model, self.data)
        self.mjx_data = mjx.put_data(self.model, self.data)
        initial_mat = jnp.array(self.data.site_xmat[self.ee_site_id]).reshape(3, 3)
        rot_z = jnp.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        self.initial_gripper_mat = initial_mat @ rot_z
        self.u_plan = jnp.zeros((H, self.nu))
        self.key = jax.random.PRNGKey(42)
    @partial(jax.jit, static_argnums=(0,))
    def _rollout_fn(self, sim_state, control_seq, noise_seq, target_pos, target_mat, floor_z):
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
            z_below = floor_z - ee_pos[2]
            z_limit_cost = jnp.where(z_below > 0, jnp.square(z_below) * 20000.0, 0.0)
            vel_cost = jnp.sum(jnp.square(d.qvel))
            step_cost = (dist_sq * 5000.0) + (quat_cost * 2500.0) + z_limit_cost*100 + (vel_cost * 0.7)
            return (d, total_cost + step_cost), None
        (d_final, total_cost), _ = lax.scan(step_fn, (sim_state, 0.0), (control_seq, noise_seq))
        return total_cost
    @partial(jax.jit, static_argnums=(0,))
    def step_simulation(self, sim_data, u_plan, key):
        block_pos = sim_data.xpos[self.target_body_id]
        target_pos = block_pos.at[2].add(0.1)
        target_pos = block_pos.at[1].add(-0.05)
        floor_z = block_pos[2]+0.1
        subkey, key = jax.random.split(key)
        noise = jax.random.normal(subkey, (K, H, self.nu)) * SIGMA
        costs = vmap(self._rollout_fn, in_axes=(None, None, 0, None, None, None))(
            sim_data, u_plan, noise, target_pos, self.initial_gripper_mat, floor_z
        )
        weights = jax.nn.softmax(-costs / LAMBDA)
        best_u_seq = u_plan + jnp.sum(weights[:, None, None] * noise, axis=0)
        actual_action = best_u_seq[0]
        new_sim_data = mjx.step(self.mjx_model, sim_data.replace(ctrl=actual_action))
        new_u_plan = jnp.roll(best_u_seq, -1, axis=0).at[-1].set(0)
        return new_sim_data, new_u_plan, key
def main():
    xml_path = "assets/fr3_on_table.xml" 
    sim = FullGPUMPPI(xml_path)
    # Warmup
    sim.mjx_data, sim.u_plan, sim.key = sim.step_simulation(sim.mjx_data, sim.u_plan, sim.key)
    print("Mouse Force enabled: Double-click 'redblock' then Ctrl+Right Click Drag.")
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        while viewer.is_running():
            step_start = time.perf_counter()
            # --- 1. HANDLE EXTERNAL MOUSE FORCES ---
            # We don't overwrite xfrc_applied here; the viewer handles it.
            # We just step the CPU to apply the viewer's "perturbation" forces.
            mujoco.mj_step(sim.model, sim.data)
            # --- 2. SYNC CPU (World) -> GPU (Planner) ---
            # We push the new positions (including mouse movement) into the GPU
            sim.mjx_data = sim.mjx_data.replace(
                qpos=jnp.array(sim.data.qpos),
                qvel=jnp.array(sim.data.qvel)
            )
            # --- 3. GPU MPPI STEP ---
            sim.mjx_data, sim.u_plan, sim.key = sim.step_simulation(sim.mjx_data, sim.u_plan, sim.key)
            # --- 4. SYNC GPU -> CPU (For Robot visualization) ---
            # We only want to update the robot's joints on the CPU data
            mjx.get_data_into(sim.data, sim.model, sim.mjx_data)
            viewer.sync()
            elapsed = time.perf_counter() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)
if __name__ == "__main__":
    main()