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
SIGMA = 1.5       # Slightly lowered for stability
DT = 0.01         
class MPPIController:
    def __init__(self, xml_path):
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"XML file not found at {xml_path}")
        # 1. Load CPU Model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        # 2. Load MJX Model
        self.mjx_model = mjx.put_model(self.model)
        self.nv = self.model.nv
        # 3. Initialize
        self.u_plan = jnp.zeros((H, self.nv))
        self.key = jax.random.PRNGKey(0)
        # Set a target position (x, y, z)
        self.target_pos = jnp.array([0.6, 0.2, 0.4])
    @partial(jax.jit, static_argnums=(0,))
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq):
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            ctrl = u_nom + epsilon
            d = d.replace(ctrl=ctrl)
            d = mjx.step(self.mjx_model, d)
            # Position Cost (End Effector is usually the last site or a specific ID)
            # Use site_xpos[0] or whatever ID corresponds to your gripper site
            ee_pos = d.site_xpos[0] 
            dist = jnp.linalg.norm(ee_pos - self.target_pos)
            # Collision Penalty: 
            # We wrap this in a try-block style logic using jnp.where 
            # to stay compatible with MJX's current limitations
            coll_dist = d.contact.dist
            # Only count collisions if distances are negative
            n_collisions = jnp.sum(coll_dist < 0.0)
            collision_cost = n_collisions * 500.0
            # Total step cost
            step_cost = (dist * 100.0) + collision_cost + jnp.sum(jnp.square(ctrl)) * 0.01
            return (d, total_cost + step_cost), None
        d_init = mjx.make_data(self.mjx_model)
        d_init = d_init.replace(qpos=init_q, qvel=init_dq)
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq):
        self.key, subkey = jax.random.split(self.key)
        noise = jax.random.normal(subkey, (K, H, self.nv)) * SIGMA
        vmap_rollout = vmap(self._rollout_fn, in_axes=(None, None, None, 0))
        costs = vmap_rollout(q, dq, self.u_plan, noise)
        weights = jax.nn.softmax(-costs / LAMBDA)
        weighted_noise = jnp.sum(weights[:, None, None] * noise, axis=0)
        self.u_plan = self.u_plan + weighted_noise
        output_control = self.u_plan[0]
        # Roll for next step
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0)
        self.u_plan = self.u_plan.at[-1].set(0)
        return output_control
def run_simulation():
    # Update this path to your actual assets folder
    xml_path = "assets/fr3_on_table.xml" 
    controller = MPPIController(xml_path)
    print("Optimization warm-up (JIT-compiling)...")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            start = time.time()
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            # GPU Calculation
            action = controller.update(q, dq)
            # CPU Execution
            controller.data.ctrl[:] = np.array(action)
            mujoco.mj_step(controller.model, controller.data)
            viewer.sync()
            # Limit to ~100Hz
            while time.time() - start < DT:
                pass
if __name__ == "__main__":
    run_simulation()