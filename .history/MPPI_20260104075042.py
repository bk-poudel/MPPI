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
K = 500           # Number of parallel samples
H = 30            # Horizon steps
LAMBDA = 0.1      # MPPI temperature
SIGMA = 1.5       # Control noise (Torque Nm)
DT = 0.01         
class MPPIController:
    def __init__(self, xml_path):
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"XML file not found at {xml_path}")
        # 1. Load CPU Model (The "Real World")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        # 2. Load MJX Model (The "Imagination")
        self.mjx_model = mjx.put_model(self.model)
        self.nv = self.model.nv
        # 3. Initialize Control Plan
        self.u_plan = jnp.zeros((H, self.nv))
        self.key = jax.random.PRNGKey(0)
        # Set target (x, y, z) for the end-effector
        self.target_pos = jnp.array([0.6, 0.2, 0.4])
    @partial(jax.jit, static_argnums=(0,))
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq):
        """Simulates one sample for H steps on the GPU."""
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            # Apply nominal control + noise
            ctrl = u_nom + epsilon
            d = d.replace(ctrl=ctrl)
            # Step the physics (MJX automatically handles FK)
            d = mjx.step(self.mjx_model, d)
            # --- COST CALCULATION (No Collisions) ---
            # Distance to target (FK is stored in site_xpos)
            ee_pos = d.site_xpos[0] 
            dist_sq = jnp.sum(jnp.square(ee_pos - self.target_pos))
            # Effort penalty to keep torques smooth
            effort = jnp.sum(jnp.square(ctrl))
            step_cost = (dist_sq * 500.0) + (effort * 0.01)
            return (d, total_cost + step_cost), None
        # Reset 'ghost' data to current real-world state
        d_init = mjx.make_data(self.mjx_model)
        d_init = d_init.replace(qpos=init_q, qvel=init_dq)
        # Parallel-in-time scan
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq):
        """MPPI weighting logic on GPU."""
        self.key, subkey = jax.random.split(self.key)
        # Generate random guesses
        noise = jax.random.normal(subkey, (K, H, self.nv)) * SIGMA
        # Vmap across all K samples
        vmap_rollout = vmap(self._rollout_fn, in_axes=(None, None, None, 0))
        costs = vmap_rollout(q, dq, self.u_plan, noise)
        # Softmax weighting based on costs
        weights = jax.nn.softmax(-costs / LAMBDA)
        # Combine guesses into new plan
        weighted_noise = jnp.sum(weights[:, None, None] * noise, axis=0)
        self.u_plan = self.u_plan + weighted_noise
        # Execute the first action
        output_control = self.u_plan[0]
        # Warm start: Shift plan for next iteration
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0)
        self.u_plan = self.u_plan.at[-1].set(0)
        return output_control
def run_simulation():
    xml_path = "assets/fr3_on_table.xml" 
    controller = MPPIController(xml_path)
    print("Optimization warm-up (JIT-compiling)...")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            start_time = time.time()
            # 1. Sync GPU state to current Real state
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            # 2. Run MPPI on GPU (500 samples simultaneously)
            action = controller.update(q, dq)
            # 3. Step Real World on CPU
            controller.data.ctrl[:] = np.array(action)
            mujoco.mj_step(controller.model, controller.data)
            # 4. Update Visualization
            viewer.sync()
            # Control loop timing
            while time.time() - start_time < DT:
                pass
if __name__ == "__main__":
    run_simulation()