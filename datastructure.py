import torch


class Particle:
    def __init__(self, position: torch.Tensor, inv_mass: float = 1.0):
        """
        position: [3] tensor (device 포함)
        inv_mass: float (0.0 = fixed, 1.0 = free)
        """
        self.position = position.clone()           # [3]
        self.prev_position = position.clone()      # [3]
        self.velocity = torch.zeros_like(position) # [3]
        self.inv_mass = float(inv_mass)

class ClothMesh:
    def __init__(self, particles, edges, triangles=None, bending_quads=None, device="cuda"):
        """
        particles: list[Particle]
        edges: list[[i, j]]
        triangles: list[[i, j, k]]
        bending_quads: list[[i0, i1, k, l]]
        """
        self.particles = particles
        self.edges = edges
        self.triangles = triangles or []
        self.bending_quads = bending_quads or []
        self.device = device

    # ---- XPBD용 텐서 pack/unpack 도우미 ----
    def pack_state(self):
        """
        positions:   [1, N, 3]
        prev_pos:    [1, N, 3]
        velocities:  [N, 3]
        inv_mass:    [1, N, 1]
        """
        pos = torch.stack([p.position for p in self.particles], dim=0).unsqueeze(0)
        prev = torch.stack([p.prev_position for p in self.particles], dim=0).unsqueeze(0)
        vel = torch.stack([p.velocity for p in self.particles], dim=0)
        inv = torch.tensor(
            [[p.inv_mass for p in self.particles]], dtype=torch.float32, device=pos.device
        ).unsqueeze(-1)  # [1, N, 1]
        return pos, prev, vel, inv

    def unpack_state(self, pos, prev, vel):
        """
        pos:  [1, N, 3]
        prev: [1, N, 3]
        vel:  [N, 3]
        """
        N = len(self.particles)
        for i in range(N):
            self.particles[i].position = pos[0, i].clone()
            self.particles[i].prev_position = prev[0, i].clone()
            self.particles[i].velocity = vel[i].clone()