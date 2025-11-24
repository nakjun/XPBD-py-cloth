import torch

class Particle:
    def __init__(self, position, inv_mass):
        # position: [batch, N, 3] / inv_mass: [batch, N, 1]
        self.position = position           # torch tensor, device: cuda
        self.prev_position = position.clone()
        self.inv_mass = inv_mass           # inverse mass for each particle

class ClothMesh:
    def __init__(self, vertices, inv_mass, edges):
        self.particles = Particle(vertices, inv_mass)
        self.edges = edges                 # [[i, j], ...] 형태로 particle 인덱스 연결