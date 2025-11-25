import torch
from datastructure import ClothMesh, Particle

class XPBDSolver:
    def __init__(self, mesh: ClothMesh, constraints, damping=0.99):
        self.mesh = mesh
        self.constraints = constraints
        self.damping = damping

    def step(self, dt, iterations=5, gravity=torch.tensor([0.0, -9.8, 0.0])):
        gravity = gravity.to(self.mesh.device)

        # 0) 현재 상태 pack
        pos, prev, vel, inv = self.mesh.pack_state()  # pos: [1,N,3], vel: [N,3], inv: [1,N,1]
        w = inv[0, :, 0]                               # [N]  (0: fixed, >0: free)
        free_mask = (w > 0.0).float().unsqueeze(-1)    # [N,1]

        # 1) 외력/중력 integration (semi-implicit)
        #    고정점(inv_mass=0)은 속도/위치를 업데이트하지 않음
        vel = vel * self.damping + gravity * dt        # [N,3]
        vel = vel * free_mask                          # fixed particle -> vel=0

        new_pos = pos.clone()
        new_pos[0] = pos[0] + vel * dt                 # [1,N,3]
        # fixed particle는 아예 이전 위치 유지
        new_pos[0, w == 0.0] = pos[0, w == 0.0]

        prev = pos.clone()
        pos = new_pos

        # 2) XPBD constraints 반복
        for _ in range(iterations):
            for constraint in self.constraints:
                idxs, corrs = constraint.project(pos, inv)
                if idxs is None:
                    continue
                for idx, corr in zip(idxs, corrs):
                    if idx is None:
                        continue
                    # pos: [1,N,3], corr: [M,3], idx: [M]
                    pos[:, idx] += corr

        # 3) velocity 업데이트
        vel = (pos[0] - prev[0]) / dt          # [N,3]
        vel = vel * free_mask                  # fixed particle는 vel=0 유지

        # 4) Particle 리스트에 다시 반영
        self.mesh.unpack_state(pos, prev, vel)
