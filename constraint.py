import torch
from datastructure import ClothMesh

class DistanceConstraint:
    """
    XPBD distance constraint:
    C = ||p2 - p1|| - rest_length
    """

    def __init__(self, mesh: ClothMesh, dt, compliance=0.0):
        device = mesh.device
        pos, _, _, inv = mesh.pack_state()    # pos: [1,N,3]
        p0 = pos[0]                            # [N,3]

        self.p1_idx = torch.tensor(
            [e[0] for e in mesh.edges], dtype=torch.long, device=device
        )  # [E]
        self.p2_idx = torch.tensor(
            [e[1] for e in mesh.edges], dtype=torch.long, device=device
        )  # [E]

        p1_0 = p0[self.p1_idx]  # [E,3]
        p2_0 = p0[self.p2_idx]  # [E,3]
        self.rest_lengths = torch.norm(p2_0 - p1_0, dim=-1)  # [E]

        self.dt = float(dt)
        self.compliance = float(compliance)
        self.alpha_tilde = self.compliance / (self.dt * self.dt + 1e-8)

        self.lambdas = torch.zeros_like(self.rest_lengths, dtype=torch.float32, device=device)

    def project(self, positions, inv_mass):
        if self.p1_idx.numel() == 0:
            return [None, None]

        p = positions[0]          # [N,3]
        w_all = inv_mass[0][:, 0] # [N]

        p1 = p[self.p1_idx]       # [E,3]
        p2 = p[self.p2_idx]       # [E,3]

        w1 = w_all[self.p1_idx]   # [E]
        w2 = w_all[self.p2_idx]   # [E]

        delta = p2 - p1                      # [E,3]
        dist = torch.norm(delta, dim=-1)     # [E]
        dist_safe = dist.clamp_min(1e-8)     # [E]

        n = delta / dist_safe[:, None]       # [E,3]
        C = dist - self.rest_lengths         # [E]

        valid = (dist > 1e-6) & ((w1 + w2) > 0)

        grad1 = -n
        grad2 =  n

        g1 = (grad1 ** 2).sum(-1)            # [E]
        g2 = (grad2 ** 2).sum(-1)            # [E]

        denom = w1 * g1 + w2 * g2 + self.alpha_tilde
        denom = torch.where(denom < 1e-8, torch.ones_like(denom), denom)

        C_eff = torch.where(valid, C, torch.zeros_like(C))

        delta_lambda = (C_eff - self.alpha_tilde * self.lambdas) / denom  # [E]
        self.lambdas = self.lambdas + delta_lambda

        

        dl = delta_lambda[:, None]  # [E,1]
        w1_exp = w1[:, None]
        w2_exp = w2[:, None]

        corr1 = -w1_exp * dl * grad1
        corr2 = -w2_exp * dl * grad2

        corr1[~valid] = 0.0
        corr2[~valid] = 0.0
        corr1[torch.isnan(corr1)] = 0.0
        corr2[torch.isnan(corr2)] = 0.0

        return [self.p1_idx, self.p2_idx], [corr1, corr2]


class BendingConstraint:
    """
    XPBD distance-based bending.
    bending_quads[q] = [i0, i1, k, l]
    제약: C = ||p_k - p_l|| - rest_length
    """

    def __init__(self, mesh: ClothMesh, dt, compliance=0.0):
        if not (hasattr(mesh, "bending_quads") and mesh.bending_quads):
            self.p1_idx = None
            return

        device = mesh.device
        pos, _, _, _ = mesh.pack_state()
        p0 = pos[0]  # [N,3]

        quads = torch.tensor(mesh.bending_quads,
                             dtype=torch.long,
                             device=device)  # [Q,4]

        self.p1_idx = quads[:, 2].clone()  # k
        self.p2_idx = quads[:, 3].clone()  # l

        p1_0 = p0[self.p1_idx]  # [Q,3]
        p2_0 = p0[self.p2_idx]  # [Q,3]
        self.rest_lengths = torch.norm(p2_0 - p1_0, dim=-1)  # [Q]

        self.dt = float(dt)
        self.compliance = float(compliance)
        self.alpha_tilde = self.compliance / (self.dt * self.dt + 1e-8)

        self.lambdas = torch.zeros_like(self.rest_lengths,
                                        dtype=torch.float32,
                                        device=device)

    def project(self, positions, inv_mass):
        if self.p1_idx is None:
            return [None, None]

        p = positions[0]          # [N,3]
        w_all = inv_mass[0][:, 0] # [N]

        p1 = p[self.p1_idx]       # [Q,3]
        p2 = p[self.p2_idx]       # [Q,3]

        w1 = w_all[self.p1_idx]   # [Q]
        w2 = w_all[self.p2_idx]   # [Q]

        delta = p2 - p1                      # [Q,3]
        dist = torch.norm(delta, dim=-1)     # [Q]
        dist_safe = dist.clamp_min(1e-8)     # [Q]

        n = delta / dist_safe[:, None]       # [Q,3]
        C = dist - self.rest_lengths         # [Q]

        valid = (dist > 1e-6) & ((w1 + w2) > 0)

        grad1 = -n
        grad2 =  n

        g1 = (grad1 ** 2).sum(-1)
        g2 = (grad2 ** 2).sum(-1)

        denom = w1 * g1 + w2 * g2 + self.alpha_tilde
        denom = torch.where(denom < 1e-8, torch.ones_like(denom), denom)

        C_eff = torch.where(valid, C, torch.zeros_like(C))

        delta_lambda = (C_eff - self.alpha_tilde * self.lambdas) / denom
        self.lambdas = self.lambdas + delta_lambda

        # print("delta_lambda:", self.lambdas)

        dl = delta_lambda[:, None]
        w1_exp = w1[:, None]
        w2_exp = w2[:, None]

        corr1 = -w1_exp * dl * grad1
        corr2 = -w2_exp * dl * grad2

        corr1[~valid] = 0.0
        corr2[~valid] = 0.0
        corr1[torch.isnan(corr1)] = 0.0
        corr2[torch.isnan(corr2)] = 0.0

        return [self.p1_idx, self.p2_idx], [corr1, corr2]

# class BendingConstraint:
#     """
#     XPBD 스타일의 디헤드럴 각 기반 bending constraint.
#     - 제약 함수: C = phi - phi0
#     - XPBD 업데이트: Δλ = ( -C - α_tilde * λ ) / (sum_i w_i ||∇C_i||^2 + α_tilde)
#     - Δx_i = -w_i * Δλ * ∇C_i
#     """

#     def __init__(self, mesh, dt, compliance=0.0):
#         """
#         mesh.bending_quads: [[i,j,k,l], ...]  (i-j 공유 edge, (i,j,k), (i,j,l))
#         mesh.particles.position: [batch, N, 3]
#         """
#         if not (hasattr(mesh, "bending_quads") and mesh.bending_quads):
#             self.idxs = None
#             return

#         device = mesh.particles.position.device
#         p0 = mesh.particles.position[0]  # [N,3] (rest pose)

#         # [Q,4]
#         self.idxs = torch.tensor(mesh.bending_quads,
#                                  dtype=torch.long,
#                                  device=device)

#         self.compliance = float(compliance)
#         self.dt = float(dt)
#         # XPBD: alpha_tilde = alpha / dt^2
#         self.alpha_tilde = self.compliance / (self.dt * self.dt + 1e-8)

#         # 각 quad마다 total λ (XPBD의 "total Lagrange multiplier") 저장
#         self.lambdas = torch.zeros(self.idxs.shape[0],
#                                    dtype=torch.float32,
#                                    device=device)

#         # rest dihedral angle 계산
#         i, j, k, l = self.idxs[:, 0], self.idxs[:, 1], self.idxs[:, 2], self.idxs[:, 3]
#         vi, vj, vk, vl = p0[i], p0[j], p0[k], p0[l]

#         # 공유 edge e = vj - vi
#         e = vj - vi  # [Q,3]

#         n1 = torch.cross(e, vk - vi)   # triangle (i,j,k)
#         n2 = torch.cross(vl - vi, e)   # triangle (i,j,l)

#         n1_norm = torch.norm(n1, dim=-1, keepdim=True)
#         n2_norm = torch.norm(n2, dim=-1, keepdim=True)

#         n1_unit = n1 / (n1_norm + 1e-8)
#         n2_unit = n2 / (n2_norm + 1e-8)

#         dot = (n1_unit * n2_unit).sum(-1).clamp(-1.0, 1.0)
#         self.rest_angle = torch.acos(dot)  # [Q]

#         # degenerate quad 정리
#         invalid = (n1_norm[:, 0] < 1e-8) | (n2_norm[:, 0] < 1e-8)
#         self.rest_angle[invalid] = 0.0
#         self.lambdas[invalid] = 0.0

#     def project(self, positions, inv_mass):
#         """
#         positions: [batch, N, 3]
#         inv_mass:  [batch, N, 1]
#         반환: (index_list, correction_list)
#         - index_list: [idx_i, idx_j, idx_k, idx_l]
#         - correction_list: [corr_i, corr_j, corr_k, corr_l], 각각 [Q,3]
#         """
#         if self.idxs is None:
#             return [None, None]

#         # batch=1 가정
#         p = positions[0]              # [N,3]
#         w_all = inv_mass[0][:, 0]     # [N]

#         idx = self.idxs               # [Q,4]
#         qi = p[idx[:, 0]]
#         qj = p[idx[:, 1]]
#         qk = p[idx[:, 2]]
#         ql = p[idx[:, 3]]

#         wi = w_all[idx[:, 0]]
#         wj = w_all[idx[:, 1]]
#         wk = w_all[idx[:, 2]]
#         wl = w_all[idx[:, 3]]

#         # 공유 edge
#         e = qj - qi  # [Q,3]
#         len_e = torch.norm(e, dim=-1, keepdim=True)  # [Q,1]

#         # 두 triangle의 normal
#         n1 = torch.cross(e, qk - qi)
#         n2 = torch.cross(ql - qi, e)

#         n1_len = torch.norm(n1, dim=-1, keepdim=True)
#         n2_len = torch.norm(n2, dim=-1, keepdim=True)

#         # unit normal들
#         n1_unit = n1 / (n1_len + 1e-8)
#         n2_unit = n2 / (n2_len + 1e-8)

#         # 현재 dihedral angle
#         dot = (n1_unit * n2_unit).sum(-1).clamp(-1.0 + 1e-5, 1.0 - 1e-5)
#         phi = torch.acos(dot)  # [Q]

#         C = phi - self.rest_angle  # [Q]  (C(x) = phi - phi0)
#         C[torch.isnan(C)] = 0.0

#         # 디헤드럴 각 gradient (PBD 스타일 수식 기반)
#         e_normal = e / (len_e + 1e-8)     # [Q,3]

#         # n1, n2가 너무 작으면 그냥 스킵
#         valid = (len_e[:, 0] > 1e-8) & (n1_len[:, 0] > 1e-8) & (n2_len[:, 0] > 1e-8)

#         # 기본 grad_k, grad_l (Müller 계열 수식 구조)
#         grad_k = (len_e / (n1_len * n1_len)) * torch.cross(n1, e_normal)
#         grad_l = -(len_e / (n2_len * n2_len)) * torch.cross(n2, e_normal)

#         # 나머지 두 점은 "edge end" 에 해당 (i, j)
#         # 여기서는 대칭성을 위해 나머지 두 grad를 edge 방향과 일치하게 보정
#         grad_i = -grad_k - grad_l
#         grad_j = -grad_i - grad_k - grad_l  # 이렇게 하면 네 점의 grad 합이 0이 됨

#         grads = torch.stack([grad_i, grad_j, grad_k, grad_l], dim=1)  # [Q,4,3]
#         grads[torch.isnan(grads)] = 0.0

#         # 다시 한 번 per-quad 평균을 빼서 Σ grad = 0 (모멘텀 보존) 보장
#         grads = grads - grads.mean(dim=1, keepdim=True)

#         # inverse mass
#         invm = torch.stack([wi, wj, wk, wl], dim=1)  # [Q,4]
#         invm = invm.clamp(min=0.0)

#         # sum_i w_i ||∇C_i||^2
#         grad_norm2 = (grads ** 2).sum(dim=-1)    # [Q,4]
#         denom = (invm * grad_norm2).sum(dim=1)   # [Q]

#         # XPBD: α_tilde 추가
#         denom = denom + self.alpha_tilde
#         denom = torch.where(denom < 1e-8, torch.ones_like(denom), denom)

#         # invalid quad는 0 update
#         C_eff = torch.where(valid, C, torch.zeros_like(C))

#         # XPBD Δλ
#         delta_lambda = (-C_eff - self.alpha_tilde * self.lambdas) / denom  # [Q]

#         # λ 업데이트
#         self.lambdas = self.lambdas + delta_lambda

#         # Δx_i = - w_i * Δλ * ∇C_i
#         delta_lambda_exp = delta_lambda.view(-1, 1, 1)  # [Q,1,1]
#         invm_exp = invm.unsqueeze(-1)                   # [Q,4,1]

#         corrections = -delta_lambda_exp * invm_exp * grads  # [Q,4,3]
#         corrections[~valid] = 0.0
#         corrections[torch.isnan(corrections)] = 0.0

#         # solver 인터페이스에 맞게 분해해서 반환
#         idxs_out = [self.idxs[:, 0], self.idxs[:, 1], self.idxs[:, 2], self.idxs[:, 3]]
#         correction_list = [corrections[:, i, :] for i in range(4)]

#         return idxs_out, correction_list

class AreaConstraint:
    """
    XPBD area constraint on triangles:
    C = A(p_i, p_j, p_k) - A0

    A = 0.5 * || (p_j - p_i) x (p_k - p_i) ||
    """

    def __init__(self, mesh, dt, compliance=0.0):
        """
        mesh.triangles: [[i,j,k], ...]
        mesh.particles.position: [batch, N, 3]
        """
        if not hasattr(mesh, "triangles") or mesh.triangles is None or len(mesh.triangles) == 0:
            self.idx = None
            return

        device = mesh.particles.position.device
        p0 = mesh.particles.position[0]  # [N,3]

        self.idx = torch.tensor(mesh.triangles,
                                dtype=torch.long,
                                device=device)  # [T,3]

        self.dt = float(dt)
        self.compliance = float(compliance)
        self.alpha_tilde = self.compliance / (self.dt * self.dt + 1e-8)

        # rest area
        i, j, k = self.idx[:, 0], self.idx[:, 1], self.idx[:, 2]
        pi0, pj0, pk0 = p0[i], p0[j], p0[k]
        v1_0 = pj0 - pi0
        v2_0 = pk0 - pi0
        cross0 = torch.cross(v1_0, v2_0, dim=-1)
        self.rest_area = 0.5 * torch.norm(cross0, dim=-1)  # [T]

        # per-triangle λ
        self.lambdas = torch.zeros_like(self.rest_area, dtype=torch.float32, device=device)

    def project(self, positions, inv_mass):
        """
        positions: [1, N, 3]
        inv_mass:  [1, N, 1]

        return:
          idxs_out = [i, j, k]
          correction_list = [corr_i, corr_j, corr_k]  # 각 [T,3]
        """
        if self.idx is None:
            return [None, None]

        p = positions[0]            # [N,3]
        w_all = inv_mass[0][:, 0]   # [N]

        i, j, k = self.idx[:, 0], self.idx[:, 1], self.idx[:, 2]  # [T]
        pi, pj, pk = p[i], p[j], p[k]

        wi, wj, wk = w_all[i], w_all[j], w_all[k]  # [T]

        v1 = pj - pi  # [T,3]
        v2 = pk - pi  # [T,3]

        cross = torch.cross(v1, v2, dim=-1)      # [T,3]
        norm_cross = torch.norm(cross, dim=-1)   # [T]
        norm_safe = norm_cross.clamp_min(1e-8)

        # area
        area = 0.5 * norm_cross                  # [T]

        # unit normal
        n_hat = cross / norm_safe[:, None]       # [T,3]

        # constraint value C = A - A0
        C = area - self.rest_area                # [T]
        C[torch.isnan(C)] = 0.0

        # degenerate or fully fixed ⇒ skip
        valid = (area > 1e-8) & ((wi + wj + wk) > 0)

        # 정확한 gradient (검증 완료):
        # grad_i = 0.5 * ((pj - pk) x n_hat)
        # grad_j = 0.5 * ((pk - pi) x n_hat)
        # grad_k = 0.5 * ((pi - pj) x n_hat)
        grad_i = 0.5 * torch.cross(pj - pk, n_hat, dim=-1)  # [T,3]
        grad_j = 0.5 * torch.cross(pk - pi, n_hat, dim=-1)
        grad_k = 0.5 * torch.cross(pi - pj, n_hat, dim=-1)

        grads = torch.stack([grad_i, grad_j, grad_k], dim=1)  # [T,3,3]
        grads[torch.isnan(grads)] = 0.0

        # Σ grad = 0 (모멘텀 보존) 확인용 (필요하면 assert로 체크 가능)
        # grads_sum = grads.sum(dim=1)  # [T,3]

        invm = torch.stack([wi, wj, wk], dim=1)  # [T,3]
        invm = invm.clamp(min=0.0)

        grad_norm2 = (grads ** 2).sum(dim=-1)   # [T,3]
        denom = (invm * grad_norm2).sum(dim=1)  # [T]

        denom = denom + self.alpha_tilde
        denom = torch.where(denom < 1e-8,
                            torch.ones_like(denom),
                            denom)

        C_eff = torch.where(valid, C, torch.zeros_like(C))

        # XPBD: Δλ
        delta_lambda = (C_eff - self.alpha_tilde * self.lambdas) / denom  # [T]

        # λ 업데이트
        self.lambdas = self.lambdas + delta_lambda

        # Δx_i = - w_i * Δλ * ∇C_i
        dl = delta_lambda[:, None, None]   # [T,1,1]
        w_exp = invm.unsqueeze(-1)         # [T,3,1]

        corrections = -dl * w_exp * grads  # [T,3,3]
        corrections[~valid] = 0.0
        corrections[torch.isnan(corrections)] = 0.0

        corr_i = corrections[:, 0, :]  # [T,3]
        corr_j = corrections[:, 1, :]
        corr_k = corrections[:, 2, :]

        idxs_out = [i, j, k]
        correction_list = [corr_i, corr_j, corr_k]
        return idxs_out, correction_list

class FixedPointConstraint:
    def __init__(self, fixed_indices, fixed_positions, dt, compliance=0.0):
        self.fixed_indices = torch.tensor(fixed_indices, dtype=torch.long, device=fixed_positions.device)
        # fixed_positions: [batch, num_fixed, 3] 라고 가정
        self.fixed_positions = fixed_positions
        self.compliance = compliance  # (지금 구조에서는 사실상 사용 안 함)

    def project(self, positions, inv_mass):
        idx = self.fixed_indices
        # 단순히 목표 위치 - 현재 위치
        correction = self.fixed_positions - positions[:, idx]
        return [idx], [correction]