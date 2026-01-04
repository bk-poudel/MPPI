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
K = 500           # 500 parallel "imagination" samples
H = 30            # 0.3s lookahead (30 steps * 0.01s)
LAMBDA = 0.1      # Sensitivity to cost (Lower = follows best sample more strictly)
SIGMA = 1.0       # Torque noise exploration (Nm)
DT = 0.01         
class MPPIController:
    def __init__(self, xml_path):
        # 1. Load the underlying MuJoCo model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        # --- THE FIX: STRIP COLLISIONS ---
        # We disable collision detection so MJX doesn't crash on unsupported pairs.
        for i in range(self.model.ngeom):
            self.model.geom_contype[i] = 0
            self.model.geom_conaffinity[i] = 0
        self.data = mujoco.MjData(self.model)
        # 2. Transfer to GPU (MJX)
        self.mjx_model = mjx.put_model(self.model)
        # 3. Initialize Control State
        self.nv = self.model.nv
        self.u_plan = jnp.zeros((H, self.nv))
        self.key = jax.random.PRNGKey(42)
        # Target: Change this to where you want the gripper to go
        self.target_pos = jnp.array([0.5, 0.0, 0.5])
    @partial(jax.jit, static_argnums=(0,))
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq):
        """Pure math rollout on GPU: No collisions, just physics + distance."""
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            # Combine current plan with random noise
            ctrl = u_nom + epsilon
            d = d.replace(ctrl=ctrl)
            # Step physics (FK happens here)
            d = mjx.step(self.mjx_model, d)
            # Position Cost: Distance from EE site to target
            # Note: Ensure index 0 corresponds to your gripper's site
            ee_pos = d.site_xpos[0] 
            dist_sq = jnp.sum(jnp.square(ee_pos - self.target_pos))
            # Effort Cost: Penalize massive torques
            effort = jnp.sum(jnp.square(ctrl))
            # Weights for different cost components
            step_cost = (dist_sq * 1000.0) + (effort * 0.05)
            return (d, total_cost + step_cost), None
        # Reset 'ghost' to current real-world state
        d_init = mjx.make_data(self.mjx_model)
        d_init = d_init.replace(qpos=init_q, qvel=init_dq)
        # Scan (loop) through the H steps
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq):
        """Update the plan using MPPI averaging."""
        self.key, subkey = jax.random.split(self.key)
        # 1. Generate noise on GPU
        noise = jax.random.normal(subkey, (K, H, self.nv)) * SIGMA
        # 2. Run all 500 rollouts in parallel
        vmap_rollout = vmap(self._rollout_fn, in_axes=(None, None, None, 0))
        costs = vmap_rollout(q, dq, self.u_plan, noise)
        # 3. Softmax weighting
        weights = jax.nn.softmax(-costs / LAMBDA)
        # 4. Update the mean control sequence
        self.u_plan = self.u_plan + jnp.sum(weights[:, None, None] * noise, axis=0)
        # 5. Extract first action and shift the horizon
        best_u = self.u_plan[0]
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0)
        self.u_plan = self.u_plan.at[-1].set(0)
        return best_u
def run_simulation():
    xml_path = "assets/fr3_on_table.xml" 
    controller = MPPIController(xml_path)
    print("Compiling JAX kernels... (First step will be slow)")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            tic = time.time()
            # Get current state from CPU simulation
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            # Compute action on GPU
            action = controller.update(q, dq)
            # Apply to CPU simulation
            controller.data.ctrl[:] = np.array(action)
            mujoco.mj_step(controller.model, controller.data)
            viewer.sync()
            # Maintain frequency
            toc = time.time() - tic
            if toc < DT:
                time.sleep(DT - toc)
if __name__ == "__main__":
    run_simulation()