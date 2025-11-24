import torch

class DistanceConstraint:
    def __init__(self, mesh, compliance=0.0):
        # mesh.edges: [[i,j], ...], mesh.particles.position: tensor
        self.p1_idx = torch.tensor([e[0] for e in mesh.edges], dtype=torch.long, device=mesh.particles.position.device)  # [num_edges]
        self.p2_idx = torch.tensor([e[1] for e in mesh.edges], dtype=torch.long, device=mesh.particles.position.device)  # [num_edges]
        self.rest_lengths = torch.norm(
            mesh.particles.position[:, self.p1_idx] - mesh.particles.position[:, self.p2_idx], dim=-1
        )[0]  # [num_edges]
        self.compliance = compliance

    def project(self, positions, inv_mass):
        # positions: [batch, N, 3], inv_mass: [batch, N, 1]
        p1 = positions[:, self.p1_idx]    # [batch, num_edges, 3]
        p2 = positions[:, self.p2_idx]    # [batch, num_edges, 3]
        delta = p2 - p1                   # [batch, num_edges, 3]
        dist = torch.norm(delta, dim=-1, keepdim=True)         # [batch, num_edges, 1]
        constraint = dist - self.rest_lengths[None, :, None]   # [batch, num_edges, 1]
        direction = delta / (dist + 1e-8)                      # [batch, num_edges, 3]
        constraint = constraint.expand(-1, -1, 3)              # [batch, num_edges, 3]
        w1 = inv_mass[:, self.p1_idx]                          # [batch, num_edges, 1]
        w2 = inv_mass[:, self.p2_idx]                          # [batch, num_edges, 1]
        w_sum = w1 + w2 + self.compliance
        w_sum = w_sum.expand(-1, -1, 3)                        # [batch, num_edges, 3]
        dp = constraint * direction / (w_sum + 1e-8)
        correction1 = w1.expand(-1, -1, 3) / (w_sum + 1e-8) * dp
        correction2 = -w2.expand(-1, -1, 3) / (w_sum + 1e-8) * dp
        return self.p1_idx, correction1, self.p2_idx, correction2