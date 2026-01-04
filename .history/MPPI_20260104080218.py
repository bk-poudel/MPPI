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
K = 500           # Parallel samples
H = 30            # Horizon steps
LAMBDA = 0.1      # Sensitivity
SIGMA = 1.2       # Exploration noise
DT = 0.01         
class MPPIController:
    def __init__(self, xml_path):
        # 1. Load CPU Model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        # Identify the Target Body and the End Effector Site
        try:
            self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "redblock")
            # Usually site 0 is the gripper center. Adjust if you have multiple sites.
            self.ee_site_id = 0 
        except Exception as e:
            print(f"Error finding 'redblock': {e}")
            self.target_body_id = 0
        # --- MJX COMPATIBILITY: DISABLE COLLISIONS ---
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
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq, target_pos):
        """Vectorized rollout on GPU tracking a dynamic target_pos."""
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            # Step physics
            d = d.replace(ctrl=u_nom + epsilon)
            d = mjx.step(self.mjx_model, d)
            # Position Cost: EE Site to Redblock Position
            ee_pos = d.site_xpos[self.ee_site_id] 
            dist_sq = jnp.sum(jnp.square(ee_pos - target_pos))
            # Smoothness penalty
            effort = jnp.sum(jnp.square(u_nom + epsilon))
            step_cost = (dist_sq * 2000.0) + (effort * 0.01)
            return (d, total_cost + step_cost), None
        d_init = mjx.make_data(self.mjx_model)
        d_init = d_init.replace(qpos=init_q, qvel=init_dq)
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq, target_pos):
        self.key, subkey = jax.random.split(self.key)
        noise = jax.random.normal(subkey, (K, H, self.nu)) * SIGMA
        # Pass target_pos into the jit-compiled rollout
        vmap_rollout = vmap(self._rollout_fn, in_axes=(None, None, None, 0, None))
        costs = vmap_rollout(q, dq, self.u_plan, noise, target_pos)
        weights = jax.nn.softmax(-costs / LAMBDA)
        self.u_plan = self.u_plan + jnp.sum(weights[:, None, None] * noise, axis=0)
        best_u = self.u_plan[0]
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0).at[-1].set(0)
        return best_u
def run_simulation():
    xml_path = "assets/fr3_on_table.xml" 
    controller = MPPIController(xml_path)
    print("Compiling JAX kernels... tracking 'redblock'")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            # 1. Get current robot state
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            # 2. Get current target position (the redblock) from CPU data
            target_now = jnp.array(controller.data.xpos[controller.target_body_id])
            # 3. Solve for best torques on GPU
            action = controller.update(q, dq, target_now)
            # 4. Step Real World (CPU)
            controller.data.ctrl[:] = np.array(action)
            mujoco.mj_step(controller.model, controller.data)
            viewer.sync()
            # Real-time sync
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)
if __name__ == "__main__":
    run_simulation()