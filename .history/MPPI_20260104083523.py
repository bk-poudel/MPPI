import os
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import vmap, lax
from functools import partial
import mujoco
from mujoco import mjx
import mujoco.viewer
# --- HYPERPARAMETERS ---
K = 500           
H = 30            
LAMBDA = 0.1      
SIGMA = 4.0       
DT = 0.01         
class MPPIController:
    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        try:
            self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "redblock")
            self.ee_site_id = 0 
            # Capture the Base ID (usually 0 or 1 depending on XML structure)
            self.base_body_id = 0 
        except Exception as e:
            print(f"Naming Error: {e}")
            self.target_body_id = 0
        # Disable collisions for MJX compatibility
        for i in range(self.model.ngeom):
            self.model.geom_contype[i] = 0
            self.model.geom_conaffinity[i] = 0
        self.data = mujoco.MjData(self.model)
        self.mjx_model = mjx.put_model(self.model)
        self.nv = self.model.nv
        self.nu = self.model.nu
        self.u_plan = jnp.zeros((H, self.nu))
        self.key = jax.random.PRNGKey(42)
    @partial(jax.jit, static_argnums=(0,))
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq, target_pos, base_mat, floor_z):
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            d = d.replace(ctrl=u_nom + epsilon)
            d = mjx.step(self.mjx_model, d)
            # 1. Position Cost (4cm above block center)
            ee_pos = d.site_xpos[self.ee_site_id] 
            dist_sq = jnp.sum(jnp.square(ee_pos - target_pos))
            # 2. Orientation Cost (Matches the BASE orientation)
            curr_ee_mat = d.site_xmat[self.ee_site_id].reshape(3, 3)
            # Penalize difference from the base's rotation matrix
            mat_diff = curr_ee_mat - base_mat.reshape(3, 3)
            quat_cost = jnp.sum(jnp.square(mat_diff))
            # 3. Z-Floor Penalty (Stay at or above block height)
            z_diff = floor_z - ee_pos[2]
            z_limit_cost = jnp.where(z_diff > 0, jnp.square(z_diff) * 20000.0, 0.0)
            # 4. Velocity Damping
            vel_cost = jnp.sum(jnp.square(d.qvel))
            step_cost = (dist_sq * 5000.0) + (quat_cost * 2500.0) + z_limit_cost + (vel_cost * 0.5)
            return (d, total_cost + step_cost), None
        d_init = mjx.make_data(self.mjx_model).replace(qpos=init_q, qvel=init_dq)
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq, target_pos, base_mat, floor_z):
        self.key, subkey = jax.random.split(self.key)
        noise = jax.random.normal(subkey, (K, H, self.nu)) * SIGMA
        vmap_rollout = vmap(self._rollout_fn, in_axes=(None, None, None, 0, None, None, None))
        costs = vmap_rollout(q, dq, self.u_plan, noise, target_pos, base_mat, floor_z)
        weights = jax.nn.softmax(-costs / LAMBDA)
        self.u_plan = self.u_plan + jnp.sum(weights[:, None, None] * noise, axis=0)
        best_u = self.u_plan[0]
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0).at[-1].set(0)
        return best_u
def run_simulation():
    xml_path = "assets/fr3_on_table.xml" 
    controller = MPPIController(xml_path)
    # Run a forward step to populate matrices
    mujoco.mj_forward(controller.model, controller.data)
    # --- CAPTURE BASE ORIENTATION ONCE ---
    # We use the rotation matrix of the world/base as the reference
    base_mat_init = jnp.array(controller.data.xmat[controller.base_body_id]).reshape(3, 3)
    print("MPPI Active: Tracking redblock Position, locked to BASE orientation.")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            # Current block position for tracking
            block_pos = controller.data.xpos[controller.target_body_id]
            # 1. Target Position (0.04m above block)
            target_pos_now = jnp.array([block_pos[0], block_pos[1], block_pos[2] + 0.04])
            # 2. Floor Z (Stay at or above block center)
            floor_z_now = jnp.array(block_pos[2])
            # Solve (Using the fixed base_mat_init)
            mppi_action = controller.update(q, dq, target_pos_now, base_mat_init, floor_z_now)
            controller.data.ctrl[:] = np.array(mppi_action)
            mujoco.mj_step(controller.model, controller.data)
            viewer.sync()
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)
if __name__ == "__main__":
    run_simulation()