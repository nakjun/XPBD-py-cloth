from datastructure import ClothMesh
from constraint import DistanceConstraint
from solver import XPBDSolver
import torch
import os
def create_cloth(n=4,device="cuda"):
    verts = []
    inv_mass = []

    for i in range(n):
        for j in range(n):
            verts.append([i, 0.0, j])
            inv_mass.append([1.0])
    verts = torch.tensor(verts, dtype=torch.float32, device=device).unsqueeze(0)      # [1, 16, 3]
    inv_mass = torch.tensor(inv_mass, dtype=torch.float32, device=device).unsqueeze(0)  # [1, 16, 1]

    # 고정점 지정 (0행0열, 0행3열)
    inv_mass[0, 0, 0] = 0.0      # (0,0)
    inv_mass[0, 3, 0] = 0.0      # (0,3)

    # Edge 생성 (가로, 세로)
    edges = []
    for i in range(n):
        for j in range(n):
            curr = i * n + j
            if j < n - 1:
                edges.append([curr, curr + 1])
            if i < n - 1:
                edges.append([curr, curr + n])
    return verts, inv_mass, edges

# ====== obj 저장 함수 ======
def save_obj(folder, filename, vertices, n):    
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, filename), "w") as f:
        for v in vertices:
            f.write(f"v {v[0].item()} {v[1].item()} {v[2].item()}\n")
        for i in range(n - 1):
            for j in range(n - 1):
                a = i * n + j + 1
                b = a + 1
                c = a + n
                d = c + 1
                f.write(f"f {a} {b} {d} {c}\n")

# ====== 메인 루프 ======
if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = 256
    verts, inv_mass, edges = create_cloth(n, device=device)
    mesh = ClothMesh(verts, inv_mass, edges)
    constraint = DistanceConstraint(mesh, compliance=0.001)
    solver = XPBDSolver(mesh, [constraint], damping=0.99)
    num_frames = 300

    import time
    from tqdm import tqdm
    pbar = tqdm(range(num_frames), desc="Computing frames")
    total_elapsed_time = 0.0
    for frame in pbar:
        start_time = time.perf_counter_ns()
        solver.step(dt=0.033, iterations=10)
        # 고정점 다시 강제 적용 (moveable하지 않게)
        mesh.particles.position[:, 0, :] = mesh.particles.prev_position[:, 0, :]
        mesh.particles.position[:, 3, :] = mesh.particles.prev_position[:, 3, :]
        end_time = time.perf_counter_ns()
        elapsed = end_time - start_time  # ns
        total_elapsed_time += elapsed
        pbar.set_postfix({"FPS": f"{1_000_000_000 / elapsed:.3f}"})
        save_obj("output", f"cloth_{frame:04d}.obj", mesh.particles.position[0].detach().cpu(), n)
    pbar.close()
    avg_time_ns = total_elapsed_time / num_frames
    avg_time_ms = avg_time_ns / 1_000_000
    fps = 1_000_000_000 / avg_time_ns if avg_time_ns > 0 else 0
    print(f"Average frame compute time: {avg_time_ms:.3f} ms ({avg_time_ns:.3f} ns), FPS: {fps:.3f}")