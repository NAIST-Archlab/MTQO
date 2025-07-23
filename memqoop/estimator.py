
from .constant import tau
from .compilation import circuit_curry, cost_curry
import pennylane as qml, numpy as np
from memqoop import compilation
import typing

def gen_points(d, k):
    vecs = np.random.randn(k, d)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return [Point(vec) for vec in vecs]

class Point:
    def __init__(self, vec):
        self.vec: np.ndarray = vec
        self.thetas = None
        self.cost = None
        self.is_optimized = False
        self.num_steps = 0
        self.min_steps = 0
        

    def find_thetas(self, init_thetas, num_layers):
        costs, thetass, num_steps = compilation.compilation(
            self.vec,
            thetas=init_thetas,
            num_layers=num_layers,
            steps=200)
        self.num_steps = num_steps
        self.cost = np.min(costs)
        self.min_steps = np.argmin(costs)
        self.thetas = thetass[np.argmin(costs)]
        
def gen_points(k, num_qubits):
    vecs = np.random.randn(k, 2**num_qubits)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    return [Point(vec) for vec in vecs]      

class EstimatorCompiler:
    def __init__(self, old_points, new_points):
        self.old_points: typing.List[Point] = old_points
        self.new_points: typing.List[Point] = new_points
        return

    def append_old_points(self, new_points: typing.List[Point]):
        self.old_points.extend(new_points)
        return
    def append_new_points(self, new_points: typing.List[Point]):
        self.new_points.extend(new_points)
        return
    def find_thetass_naive(self, num_layers):
        for _ in range(len(self.new_points)):
            self.new_points[0].find_thetas(None, num_layers)
            self.old_points.append(self.new_points[0])
            self.new_points[0].is_optimized = True
            self.new_points.remove(self.new_points[0])
        return
    def thetas_x_to_thetas_y(self, y, thetas_x, num_layers):
        num_qubits = int(np.log2(y.shape[0]))
        circuit_at_y = circuit_curry(num_qubits, num_layers)
        cost_func_at_y = cost_curry(y, circuit_at_y)
        grad_func_at_y = qml.grad(cost_func_at_y)

        grad_theta_at_thetas_x_of_y = grad_func_at_y(thetas_x)
        norm2_grad_theta_at_thetas_x_of_y = np.linalg.norm(grad_theta_at_thetas_x_of_y)**2
        cost_at_thetas_x_of_y = cost_func_at_y(thetas_x)

        thetas_y = thetas_x - grad_theta_at_thetas_x_of_y * cost_at_thetas_x_of_y / norm2_grad_theta_at_thetas_x_of_y
        return thetas_y, cost_func_at_y(thetas_y)

    def find_thetass_with_estimator(self, num_layers):
        for _ in range(len(self.new_points)):
            self.find_thetas_with_estimator(num_layers)
    def find_thetas_with_estimator(
        self, num_layers, is_optimize_even_thetas_not_none=True
    ):
        if len(self.new_points) == 0:
            raise ValueError("No new points to find thetas for.")
        current_cost_func_at_y_by_thetas_y = 1
        init_thetas = None
        if len(self.old_points) != 0:
            # Find five old points nearest to new_points[0]
            y = self.new_points[0].vec
            old_vecs = [p.vec for p in self.old_points]
            dists = [np.linalg.norm(y - v) for v in old_vecs]
            nearest_indices = np.argsort(dists)[:5]
            nearest_neighbors = [self.old_points[idx] for idx in nearest_indices]
            for neighbor in nearest_neighbors:
                thetas_y, cost_func_at_y_by_thetas_y = self.thetas_x_to_thetas_y(
                    y, neighbor.thetas, num_layers
                )
                if cost_func_at_y_by_thetas_y < current_cost_func_at_y_by_thetas_y:
                    current_cost_func_at_y_by_thetas_y = cost_func_at_y_by_thetas_y
                    init_thetas = thetas_y
        if  init_thetas is not None:
            print(f"Point is transfered")
            self.new_points[0].thetas = init_thetas
            self.new_points[0].cost = current_cost_func_at_y_by_thetas_y
            self.new_points[0].is_optimized = True
            
            if current_cost_func_at_y_by_thetas_y > tau:
                self.new_points[0].find_thetas(init_thetas, num_layers)
            else:
                print(f"Cost is less than tau, Point is no need to finding thetas")
        else:
            print(f"Point is finding thetas by itself")
            self.new_points[0].find_thetas(init_thetas, num_layers)
        self.new_points[0].is_optimized = True
        self.old_points.append(self.new_points[0])
        self.new_points.remove(self.new_points[0])
        return

    def get_min_stepss(self):
        min_stepss = []
        for i in range(len(self.old_points)):
            min_stepss.append(self.old_points[i].min_steps)
        return min_stepss
    def get_costs(self):
        costs = []
        for i in range(len(self.old_points)):
            costs.append(self.old_points[i].cost)
        return costs
