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
K = 500           # Number of parallel samples (Ghosts)
H = 30            # Planning Horizon (steps)
LAMBDA = 0.1      # MPPI Temperature
SIGMA = 1.0       # Exploration Noise (Torque Nm)
DT = 0.01         # Time step
class MPPIController:
    def __init__(self, xml_path):
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"XML file not found at {xml_path}")
        # 1. Load CPU Model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        # --- THE FIX: STRIP COLLISIONS FOR MJX ---
        # This prevents the NotImplementedError by disabling the collision engine
        for i in range(self.model.ngeom):
            self.model.geom_contype[i] = 0
            self.model.geom_conaffinity[i] = 0
        self.data = mujoco.MjData(self.model)
        # 2. Transfer to GPU (MJX)
        self.mjx_model = mjx.put_model(self.model)
        # nv: Degrees of Freedom (Internal state size)
        # nu: Number of Actuators (Input size) - Crucial for shape compatibility
        self.nv = self.model.nv
        self.nu = self.model.nu
        # 3. Initialize MPPI State
        # The control plan must match the number of actuators (nu)
        self.u_plan = jnp.zeros((H, self.nu))
        self.key = jax.random.PRNGKey(42)
        # Target Position (Adjust based on your workspace)
        self.target_pos = mujoco.mj_body.("redblock").xpos
        self.target_pos = jnp.array([0.5, 0.2, 0.4])
    @partial(jax.jit, static_argnums=(0,))
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq):
        """Simulates one sample trajectory on the GPU."""
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            # Action = Mean Plan + Sampled Noise
            ctrl = u_nom + epsilon
            d = d.replace(ctrl=ctrl)
            # Step Physics (Forward Kinematics happen here)
            d = mjx.step(self.mjx_model, d)
            # --- COST FUNCTION ---
            # Distance from the first site (End Effector) to target
            ee_pos = d.site_xpos[0] 
            dist_sq = jnp.sum(jnp.square(ee_pos - self.target_pos))
            # Control Effort Penalty
            effort = jnp.sum(jnp.square(ctrl))
            # Total step cost
            step_cost = (dist_sq * 1500.0) + (effort * 0.01)
            return (d, total_cost + step_cost), None
        # Reset GPU 'Ghost' to current real robot state
        d_init = mjx.make_data(self.mjx_model)
        d_init = d_init.replace(qpos=init_q, qvel=init_dq)
        # Run rollout through time horizon
        (d_final, total_cost), _ = lax.scan(step_fn, (d_init, 0.0), (control_seq, noise_seq))
        return total_cost
    def update(self, q, dq):
        """Standard MPPI update logic."""
        self.key, subkey = jax.random.split(self.key)
        # Generate noise for all actuators across the horizon
        noise = jax.random.normal(subkey, (K, H, self.nu)) * SIGMA
        # Parallel-execute 500 samples on GPU
        vmap_rollout = vmap(self._rollout_fn, in_axes=(None, None, None, 0))
        costs = vmap_rollout(q, dq, self.u_plan, noise)
        # Compute weights based on rollout performance
        weights = jax.nn.softmax(-costs / LAMBDA)
        # Update mean control plan
        weighted_noise = jnp.sum(weights[:, None, None] * noise, axis=0)
        self.u_plan = self.u_plan + weighted_noise
        # Take the first action from the plan
        best_u = self.u_plan[0]
        # Warm-start: shift plan forward for next step
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0)
        self.u_plan = self.u_plan.at[-1].set(0)
        return best_u
def run_simulation():
    xml_path = "assets/fr3_on_table.xml" 
    controller = MPPIController(xml_path)
    print(f"Controller Initialized. NV: {controller.nv}, NU: {controller.nu}")
    print("Compiling JAX kernels... Please wait.")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            step_start = time.time()
            # 1. Sync GPU state with current Real world state
            q = jnp.array(controller.data.qpos)
            dq = jnp.array(controller.data.qvel)
            # 2. Optimization Step (GPU)
            action = controller.update(q, dq)
            # 3. Execution Step (CPU)
            controller.data.ctrl[:] = np.array(action)
            mujoco.mj_step(controller.model, controller.data)
            # 4. Visualization Update
            viewer.sync()
            # Real-time synchronization
            elapsed = time.time() - step_start
            if elapsed < DT:
                time.sleep(DT - elapsed)
if __name__ == "__main__":
    run_simulation()