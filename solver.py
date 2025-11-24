import torch

class XPBDSolver:
    def __init__(self, mesh, constraints, damping=0.99):
        self.mesh = mesh
        self.constraints = constraints
        self.damping = damping

    def step(self, dt, iterations=5, gravity=torch.tensor([0, -9.8, 0])):
        p = self.mesh.particles

        gravity = gravity.to(p.position.device)

        # External Force integration (semi-implicit Euler)
        v = (p.position - p.prev_position) * self.damping
        v = v + dt * gravity
        new_pos = p.position + v * dt
        p.prev_position = p.position.clone()
        p.position = new_pos

        # XPBD constraints solver
        for _ in range(iterations):
            for constraint in self.constraints:
                idx1, corr1, idx2, corr2 = constraint.project(p.position, p.inv_mass)
                # 병렬 인덱스 수정
                p.position[:, idx1] += corr1
                p.position[:, idx2] += corr2