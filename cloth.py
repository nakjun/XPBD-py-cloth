from datastructure import ClothMesh, Particle
from constraint import DistanceConstraint, BendingConstraint, AreaConstraint
from solver import XPBDSolver
import torch, os
from tqdm import tqdm

def create_cloth(n=4, device="cuda"):
    particles = []
    edges = []
    triangles = []

    # 1) particle 생성
    for i in range(n):
        for j in range(n):
            pos = torch.tensor([float(i), float(j), 0.0], dtype=torch.float32, device=device)
            inv_mass = 1.0
            # 예: 위쪽 두 점 고정하고 싶으면
            # if (i == 0 or i == n -1) and j == 0:
            if j == n - 1 and (i == 0 or i == n - 1):
                inv_mass = 0.0
            particles.append(Particle(pos, inv_mass))

            print(i, j, pos)

    # 2) edges
    for i in range(n):
        for j in range(n):
            curr = i * n + j
            if j < n - 1:
                edges.append([curr, curr + 1])
            if i < n - 1:
                edges.append([curr, curr + n])

    # 3) triangles
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = a + 1
            c = a + n
            d = c + 1
            triangles.append([a, b, c])
            triangles.append([b, d, c])

    # 4) bending_quads
    def build_bending_quads_from_triangles(tris):
        edge2tris = {}
        for ti, tri in enumerate(tris):
            a, b, c = tri
            for e in [(a, b), (b, c), (c, a)]:
                e_sorted = tuple(sorted(e))
                edge2tris.setdefault(e_sorted, []).append(ti)

        quads = []
        for (i0, i1), tlist in edge2tris.items():
            if len(tlist) != 2:
                continue
            t0, t1 = tlist
            a0, b0, c0 = tris[t0]
            a1, b1, c1 = tris[t1]
            k_candidates = [v for v in (a0, b0, c0) if v not in (i0, i1)]
            l_candidates = [v for v in (a1, b1, c1) if v not in (i0, i1)]
            if len(k_candidates) != 1 or len(l_candidates) != 1:
                continue
            k = k_candidates[0]
            l = l_candidates[0]
            quads.append([i0, i1, k, l])
        return quads

    bending_quads = build_bending_quads_from_triangles(triangles)

    mesh = ClothMesh(particles, edges, triangles=triangles, bending_quads=bending_quads, device=device)
    return mesh

def save_obj(folder, filename, particles, n):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, filename), "w") as f:
        # vertices
        for p in particles:
            v = p.position
            f.write(f"v {v[0].item()} {v[1].item()} {v[2].item()}\n")
        # faces (triangles)
        for i in range(n - 1):
            for j in range(n - 1):
                a = i * n + j + 1
                b = a + 1
                c = a + n
                d = c + 1
                f.write(f"f {a} {b} {c}\n")
                f.write(f"f {b} {d} {c}\n")

# ====== 메인 루프 ======
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    n = 8
    mesh = create_cloth(n, device=device)   # -> ClothMesh(particles=list[Particle], ...)
    internal_dt = 0.01
    num_frames = 300
    substeps_per_frame = 4

    # --- 제약 조건 생성 ---
    # 아래 코드처럼 하면 Distance, Bending 제약 모두 생성됨. 맞음!
    constraints = []
    constraints.append(DistanceConstraint(mesh, dt=internal_dt, compliance=0.0))
    print("Distance lambdas:", constraints[-1].lambdas)

    if mesh.bending_quads:
        constraints.append(BendingConstraint(mesh, dt=internal_dt, compliance=0.0))
        print("Bending lambdas:", constraints[-1].lambdas)

    # AreaConstraint도 사용하려면 아래처럼 추가하면 됨(주석 참고)
    # if mesh.triangles:
    #     constraints.append(AreaConstraint(mesh, dt=internal_dt, compliance=0.0001))

    solver = XPBDSolver(mesh, constraints, damping=0.2)

    total_elapsed_time = 0
    particles_snapshots = []
    pbar = tqdm(range(num_frames), desc="Simulating")
    for frame in pbar:
        import time
        start = time.perf_counter_ns()
        for _ in range(substeps_per_frame):
            solver.step(dt=internal_dt, iterations=10)
        end = time.perf_counter_ns()
        elapsed = end - start
        total_elapsed_time += elapsed

        fps = 1_000_000_000 / elapsed if elapsed > 0 else 0.0
        pbar.set_postfix({"FPS": f"{fps:.1f}"})

        # 현재 Particle 리스트의 스냅샷 저장
        # (깊은 복사: position/velocity는 tensor clone)
        snapshot = []
        for p in mesh.particles:
            q = Particle(p.position.clone(), inv_mass=p.inv_mass)
            q.prev_position = p.prev_position.clone()
            q.velocity = p.velocity.clone()
            snapshot.append(q)
        particles_snapshots.append(snapshot)
    pbar.close()

    # OBJ 저장
    for frame in tqdm(range(num_frames), desc="Saving OBJs"):
        save_obj("output_v2", f"cloth_{frame:04d}.obj", particles_snapshots[frame], n)

    avg_time_ns = total_elapsed_time / num_frames
    avg_time_ms = avg_time_ns / 1_000_000
    avg_fps = 1_000_000_000 / avg_time_ns if avg_time_ns > 0 else 0.0
    print(f"Average frame time: {avg_time_ms:.3f} ms  ({avg_time_ns:.0f} ns),  FPS: {avg_fps:.1f}")

