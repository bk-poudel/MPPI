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
K = 500           # Parallel samples for the GPU to "imagine"
H = 30            # Horizon steps (0.3s prediction window)
LAMBDA = 0.1      # MPPI Temperature
SIGMA = 2.5       # Control noise (Nm) - lowered slightly for zero-g precision
DT = 0.01         
class MPPIController:
    def __init__(self, xml_path):
        # 1. Load Model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        # Ensure we find the block and the gripper site
        try:
            self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "redblock")
            self.ee_site_id = 0 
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
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq, target_pos, target_quat):
        """Simulates trajectories on GPU."""
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            # Apply control
            d = d.replace(ctrl=u_nom + epsilon)
            d = mjx.step(self.mjx_model, d)
            # 1. Position Cost (Target is 0.2m above block)
            ee_pos = d.site_xpos[self.ee_site_id] 
            dist_sq = jnp.sum(jnp.square(ee_pos - target_pos))
            # 2. Orientation Cost
            # Difference between current 3x3 rotation matrix and target 3x3 matrix
            quat_cost = jnp.sum(jnp.square(d.site_xmat[self.ee_site_id] - target_quat))
            # 3. Smoothness/Velocity Cost (prevents shaking in zero-g)
            velocity_cost = jnp.sum(jnp.square(d.qvel))
            step_cost = (dist_sq * 4000.0) + (quat_cost * 800.0) + (velocity_cost * 0.1)
            return (d, total_cost + step_cost), None
        d_init = mjx.make_data(self.mjx_model).replace(qpos=init_q, qvel=init_dq)
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq, target_pos, target_quat):
        self.key, subkey = jax.random.split(self.key)
        noise = jax.random.normal(subkey, (K, H, self.nu)) * SIGMA
        # Parallel Rollouts
        vmap_rollout = vmap(self._rollout_fn, in_axes=(None, None, None, 0, None, None))
        costs = vmap_rollout(q, dq, self.u_plan, noise, target_pos, target_quat)
        # Softmax Weighting
        weights = jax.nn.softmax(-costs / LAMBDA)
        self.u_plan = self.u_plan + jnp.sum(weights[:, None, None] * noise, axis=0)
        best_u = self.u_plan[0]
        # Shift horizon
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0).at[-1].set(0)
        return best_u
def run_simulation():
    xml_path = "assets/fr3_on_table.xml" 
    controller = MPPIController(xml_path)
    # Store the initial orientation to keep it locked
    target_quat_init = jnp.array(controller.data.site_xmat[controller.ee_site_id])
    print("MPPI Zero-G Mode: Tracking 0.2m above redblock with fixed orientation.")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            # State from CPU
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            # 1. Update target position dynamically
            block_pos = controller.data.xpos[controller.target_body_id]
            target_now = jnp.array([block_pos[0], block_pos[1], block_pos[2] + 0.2])
            # 2. Get MPPI Control (No gravity comp needed)
            mppi_action = controller.update(q, dq, target_now, target_quat_init)
            # 3. Apply Action
            controller.data.ctrl[:] = np.array(mppi_action)
            # 4. Step Physics
            mujoco.mj_step(controller.model, controller.data)
            viewer.sync()
            # Maintain frequency
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)
if __name__ == "__main__":
    run_simulation()