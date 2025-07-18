import numpy as np
from .constant import tau
from .utils import divide_image_into_blocks, create_random_indices
from .block import Block
from .converter import thetas_x_to_thetas_y

from .compilation import state_to_qc, circuit_curry, cost_curry
import pennylane as qml
import numpy as np
from memqoop import compilation
import typing
class Point:
    def __init__(self, vec):
        self.vec: np.ndarray = vec
        self.thetas = None
        self.cost = None
        self.is_transfered = False
        self.num_steps = 0
        self.min_steps = 0
        

    def find_thetas(self, init_thetas, num_layers):
        costs, thetass, num_steps = compilation.compilation(
            self.vec, 
            thetas = init_thetas,
            num_layers = num_layers,
            steps = 200)
        self.num_steps = num_steps
        self.cost = np.min(costs)
        self.min_steps = np.argmin(costs)
        self.thetas = thetass[np.argmin(costs)]
        
        
def thetas_x_to_thetas_y(y, thetas_x, num_layers):
	# Convert prepare_y to quantum circuit
	num_qubits = int(np.log2(y.shape[0]))
	circuit_at_y = circuit_curry(num_qubits, num_layers)
	cost_func_at_y = cost_curry(y, circuit_at_y)
	grad_func_at_y = qml.grad(cost_func_at_y)

	grad_theta_at_thetas_x_of_y = grad_func_at_y(thetas_x)
	norm2_grad_theta_at_thetas_x_of_y = np.linalg.norm(grad_theta_at_thetas_x_of_y)**2
	cost_at_thetas_x_of_y = cost_func_at_y(thetas_x)

	thetas_y = thetas_x - grad_theta_at_thetas_x_of_y * cost_at_thetas_x_of_y / norm2_grad_theta_at_thetas_x_of_y
	return thetas_y, cost_func_at_y(thetas_y)

class Space:
    def __init__(self, old_points: typing.List[Point], new_points: typing.List[Point]):
        self.old_points = old_points
        self.new_points = new_points
        return

    def append_old_points(self, new_points: typing.List[Point]):
        self.old_points.extend(new_points)
        return
    def append_new_points(self, new_points: typing.List[Point]):
        self.new_points.extend(new_points)
        return
    def find_thetas_naive(self, num_layers):
        for point in self.new_points:
            point.find_thetas(None, num_layers)


    def find_thetas_at_i(
        self, i, num_layers, is_optimize_even_thetas_not_none=True
    ):
        # Consider the point i, if any neighbor has thetas, approximating thetas of the block at (i,j)
        # by thetas of the neighbor
        neighbors = self.get_neighbor_blocks(i, j)
        current_cost_func_at_y_by_thetas_y = 1
        init_thetas = None
        if len(neighbors) != 0:
            for neighbor in neighbors:
                y = self.blocks[i][j].to_state()
                thetas_y, cost_func_at_y_by_thetas_y = thetas_x_to_thetas_y(
                    y, neighbor.thetas, num_layers
                )
                if cost_func_at_y_by_thetas_y < current_cost_func_at_y_by_thetas_y:
                    current_cost_func_at_y_by_thetas_y = cost_func_at_y_by_thetas_y
                    init_thetas = thetas_y
        if  init_thetas is not None:
            print(f"Block at ({i},{j}) is transfered")
            self.blocks[i][j].thetas = init_thetas
            self.blocks[i][j].cost = current_cost_func_at_y_by_thetas_y
            self.blocks[i][j].is_transfered = True
            if current_cost_func_at_y_by_thetas_y > tau:
                self.blocks[i][j].find_thetas(init_thetas, num_layers)
            else:
                print(f"Cost is less than tau, Block at ({i},{j}) is no need to finding thetas")
        else:
            print(f"Block at ({i},{j}) is finding thetas by itself")
            self.blocks[i][j].find_thetas(init_thetas, num_layers)
        return

    def get_neighbor_blocks(self, i, j):
        neighbors = []
        for x in range(max(0, i - 1), min(len(self.blocks), i + 2)):
            for y in range(max(0, j - 1), min(len(self.blocks[0]), j + 2)):
                if x == i and y == j:
                    continue
                if self.blocks[x][y].thetas is not None:
                    neighbors.append(self.blocks[x][y])
        return neighbors
    def get_min_stepss(self):
        min_stepss = []
        for i in range(self.blocks.shape[0]):
            for j in range(self.blocks.shape[1]):
                min_stepss.append(self.blocks[i][j].min_steps)
        return np.array(min_stepss)
    def get_costs(self):
        costs = []
        for i in range(self.blocks.shape[0]):
            for j in range(self.blocks.shape[1]):
                costs.append(self.blocks[i][j].cost)
        return np.array(costs)
    def get_num_transfered(self):
        num_transfered = 0
        for i in range(self.blocks.shape[0]):
            for j in range(self.blocks.shape[1]):
                if self.blocks[i][j].is_transfered:
                    num_transfered += 1
        return num_transfered