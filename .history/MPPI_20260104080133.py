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
SIGMA = 1.5       # Increased slightly to overcome joint friction/gravity residuals
DT = 0.01         
class MPPIController:
    def __init__(self, xml_path):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        # Identify Target and EE
        self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "redblock")
        self.ee_site_id = 0 
        # Strip Collisions for MJX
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
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            # Action: The input here is the DELTA torque added to gravity comp
            ctrl = u_nom + epsilon
            d = d.replace(ctrl=ctrl)
            # Step MJX (Note: MJX calculates gravity internally)
            d = mjx.step(self.mjx_model, d)
            # Position Cost
            ee_pos = d.site_xpos[self.ee_site_id] 
            dist_sq = jnp.sum(jnp.square(ee_pos - target_pos))
            # Total cost
            step_cost = (dist_sq * 3000.0) + jnp.sum(jnp.square(ctrl)) * 0.005
            return (d, total_cost + step_cost), None
        d_init = mjx.make_data(self.mjx_model)
        d_init = d_init.replace(qpos=init_q, qvel=init_dq)
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq, target_pos):
        self.key, subkey = jax.random.split(self.key)
        noise = jax.random.normal(subkey, (K, H, self.nu)) * SIGMA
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
    print("Compiling JAX... Gravity compensation active.")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            # 1. Get State
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            target_now = jnp.array(controller.data.xpos[controller.target_body_id])
            # 2. Calculate Gravity Compensation (CPU)
            # qfrc_gravity contains the torques needed to counteract gravity at current q
            # We use this to keep the arm floating
            grav_comp = controller.data.qfrc_gravitative[:7] 
            # 3. Get MPPI Delta Torques (GPU)
            mppi_delta = controller.update(q, dq, target_now)
            # 4. Final Control = Gravity Comp + MPPI Logic
            controller.data.ctrl[:7] = grav_comp + np.array(mppi_delta)
            # 5. Step and Sync
            mujoco.mj_step(controller.model, controller.data)
            viewer.sync()
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)
if __name__ == "__main__":
    run_simulation()