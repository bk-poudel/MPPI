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
SIGMA = 3.0       
DT = 0.01         
class MPPIController:
    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        try:
            self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "redblock")
            self.ee_site_id = 0 
        except Exception as e:
            print(f"Error finding 'redblock': {e}")
            self.target_body_id = 0
        # Disable collisions for MJX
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
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq, target_pos, target_quat):
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            d = d.replace(ctrl=u_nom + epsilon)
            d = mjx.step(self.mjx_model, d)
            # 1. Position Cost (Stay 0.2m above redblock)
            ee_pos = d.site_xpos[self.ee_site_id] 
            dist_sq = jnp.sum(jnp.square(ee_pos - target_pos))
            # 2. Orientation Cost (Quaternion Difference)
            # We penalize 1 - <q1, q2>^2 which is 0 when orientations match
            ee_quat = d.site_xmat[self.ee_site_id] # Site orientation as 3x3 matrix
            # MJX site_xmat is 3x3, let's convert our target to a rotation matrix or 
            # use site_xmat directly.
            # Simple approach: compare rotation matrices directly (Frobenius norm)
            quat_cost = jnp.sum(jnp.square(d.site_xmat[self.ee_site_id] - target_quat))
            # Total cost
            step_cost = (dist_sq * 3000.0) + (quat_cost * 500.0) + jnp.sum(jnp.square(u_nom + epsilon)) * 0.01
            return (d, total_cost + step_cost), None
        d_init = mjx.make_data(self.mjx_model).replace(qpos=init_q, qvel=init_dq)
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq, target_pos, target_quat):
        self.key, subkey = jax.random.split(self.key)
        noise = jax.random.normal(subkey, (K, H, self.nu)) * SIGMA
        vmap_rollout = vmap(self._rollout_fn, in_axes=(None, None, None, 0, None, None))
        costs = vmap_rollout(q, dq, self.u_plan, noise, target_pos, target_quat)
        weights = jax.nn.softmax(-costs / LAMBDA)
        self.u_plan = self.u_plan + jnp.sum(weights[:, None, None] * noise, axis=0)
        best_u = self.u_plan[0]
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0).at[-1].set(0)
        return best_u
def run_simulation():
    xml_path = "assets/fr3_on_table.xml" 
    controller = MPPIController(xml_path)
    # Capture initial orientation to maintain it
    # We use site_xmat (3x3 rotation matrix)
    target_quat_init = jnp.array(controller.data.site_xmat[controller.ee_site_id])
    print("MPPI Running: Tracking redblock + 0.2m Z-offset and locked orientation.")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            # 1. Get block position and ADD 0.2m to Z
            block_pos = controller.data.xpos[controller.target_body_id]
            target_now = jnp.array([block_pos[0], block_pos[1], block_pos[2] + 0.2])
            # 2. Gravity Compensation (CPU)
            grav_comp = controller.data.qfrc_gravitative[:controller.nu] 
            # 3. MPPI Update (Pass current robot's target orientation)
            mppi_action = controller.update(q, dq, target_now, target_quat_init)
            # 4. Apply combined torques
            controller.data.ctrl[:] = grav_comp + np.array(mppi_action)
            mujoco.mj_step(controller.model, controller.data)
            viewer.sync()
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)
if __name__ == "__main__":
    run_simulation()