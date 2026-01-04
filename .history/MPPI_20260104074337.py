import os
import time
import numpy as np
import jax
import jax.numpy as jnp
from jax import vmap, lax
import mujoco
from mujoco import mjx
from functools import partial  # <--- THIS WAS MISSING
# --- HYPERPARAMETERS ---
K = 500           # Number of parallel samples (ghosts)
H = 30            # Time horizon steps (e.g., 30 * 0.01s = 0.3s)
LAMBDA = 0.1      # Temperature (Lower = more aggressive towards best sample)
SIGMA = 2.0       # Noise strength (Nm for torque)
DT = 0.01         # Time step
class MPPIController:
    def __init__(self, xml_path):
        # 1. Load CPU Model for "Real World"
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        # 2. Load MJX Model for "GPU Imagination"
        self.mjx_model = mjx.put_model(self.model)
        self.nv = self.model.nv
        # 3. Initialize Control Sequence (Mean Plan)
        self.u_plan = jnp.zeros((H, self.nv))
        self.key = jax.random.PRNGKey(0)
        # 4. Target Position (Example)
        self.target_pos = jnp.array([0.5, 0.0, 0.5])
    @partial(jax.jit, static_argnums=(0,))
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq):
        """Simulates one robot trajectory and returns total cost."""
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nominal, epsilon = inputs
            # Control = Mean Plan + Random Noise
            ctrl = u_nominal + epsilon
            # Step physics (FK and Collision happen here automatically)
            d = d.replace(ctrl=ctrl)
            d = mjx.step(self.mjx_model, d)
            # --- COST CALCULATION ---
            # 1. Position Error (Distance to target)
            ee_pos = d.site_xpos[0] # Assumes first site is End Effector
            pos_cost = jnp.sum(jnp.square(ee_pos - self.target_pos))
            # 2. Collision Penalty
            # Negative distance means penetration/collision
            coll_dist = d.contact.dist
            coll_penalty = jnp.where((coll_dist < 0.0).any(), 1e4, 0.0)
            # 3. Effort Penalty (Smoothness)
            effort_cost = 0.01 * jnp.sum(jnp.square(ctrl))
            current_step_cost = pos_cost + coll_penalty + effort_cost
            return (d, total_cost + current_step_cost), None
        # Set up initial state for the ghost
        d_init = mjx.make_data(self.mjx_model)
        d_init = d_init.replace(qpos=init_q, qvel=init_dq)
        # Scan (loop) through the horizon
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq):
        """Main MPPI Update: Noise -> Rollout -> Weight -> Average"""
        self.key, subkey = jax.random.split(self.key)
        # 1. Generate Batch Noise (K, H, nv)
        noise = jax.random.normal(subkey, (K, H, self.nv)) * SIGMA
        # 2. Vectorize the rollout function for K samples
        vmap_rollout = vmap(self._rollout_fn, in_axes=(None, None, None, 0))
        # 3. Run all 500 simulations at once on GPU
        costs = vmap_rollout(q, dq, self.u_plan, noise)
        # 4. Compute Weights (Softmax over negative costs)
        weights = jax.nn.softmax(-costs / LAMBDA)
        # 5. Update Mean Plan (Weighted average of noise)
        # Shift the plan based on successful noise samples
        weighted_noise = jnp.sum(weights[:, None, None] * noise, axis=0)
        self.u_plan = self.u_plan + weighted_noise
        # 6. Extract the immediate command to send to motors
        best_u = self.u_plan[0]
        # 7. Warm Start: Shift the plan forward for the next time step
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0)
        self.u_plan = self.u_plan.at[-1].set(jnp.zeros(self.nv))
        return best_u
# --- MAIN EXECUTION LOOP ---
def run_simulation():
    # Load your XML (Ensure it has a site named for the gripper)
    controller = MPPIController("assets/fr3_on_table.xml")
    # Open Viewer for the "Real World"
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            # 1. Sync State
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            # 2. Run MPPI on GPU
            # This returns the 7 torques for the current step
            action = controller.update(q, dq)
            # 3. Apply to "Real" Robot
            controller.data.ctrl[:] = np.array(action)
            mujoco.mj_step(controller.model, controller.data)
            # 4. Render
            viewer.sync()
            # Maintain real-time loop frequency
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)
if __name__ == "__main__":
    from functools import partial
    import mujoco.viewer
    run_simulation()