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
SIGMA = 1.5       
DT = 0.01         
class MPPIController:
    def __init__(self, xml_path):
        # 1. Load CPU Model
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        # --- CRITICAL FIX ---
        self.model.geom_margin[:] = 0.0
        self.model.geom_gap[:] = 0.0
        # -------------------
        self.data = mujoco.MjData(self.model)
        self.mjx_model = mjx.put_model(self.model)
        self.nv = self.model.nv
        self.u_plan = jnp.zeros((H, self.nv))
        self.key = jax.random.PRNGKey(0)
        self.target_pos = jnp.array([0.5, 0.0, 0.5])
    @partial(jax.jit, static_argnums=(0,))
    def _rollout_fn(self, init_q, init_dq, control_seq, noise_seq):
        def step_fn(carry, inputs):
            d, total_cost = carry
            u_nom, epsilon = inputs
            d = d.replace(ctrl=u_nom + epsilon)
            d = mjx.step(self.mjx_model, d)
            # Simple Distance Cost
            ee_pos = d.site_xpos[0] 
            dist_sq = jnp.sum(jnp.square(ee_pos - self.target_pos))
            return (d, total_cost + dist_sq), None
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
        self.u_plan = self.u_plan + jnp.sum(weights[:, None, None] * noise, axis=0)
        output_control = self.u_plan[0]
        self.u_plan = jnp.roll(self.u_plan, -1, axis=0).at[-1].set(0)
        return output_control
def run_simulation():
    xml_path = "assets/fr3_on_table.xml" 
    controller = MPPIController(xml_path)
    print("Running... (JIT compiling first step)")
    with mujoco.viewer.launch_passive(controller.model, controller.data) as viewer:
        while viewer.is_running():
            start = time.time()
            q, dq = jnp.array(controller.data.qpos), jnp.array(controller.data.qvel)
            action = controller.update(q, dq)
            controller.data.ctrl[:] = np.array(action)
            mujoco.mj_step(controller.model, controller.data)
            viewer.sync()
            while time.time() - start < DT: pass
if __name__ == "__main__":
    run_simulation()