from memqoop import estimator
import numpy as np
import pandas as pd
import os
print("Starting compilation tests..., type num_qubits:")
num_qubits = int(input())

costs_with_estimator = []
costs_without_estimator = []
is_with_estimator = []
is_without_estimator = []

for k in range(10,105,5):

	points = estimator.gen_points(k, num_qubits)
	points2 = points.copy()
	estimator_pool = estimator.EstimatorCompiler([], new_points=points)


	print(f"num_qubits: {num_qubits}, k: {k}")

	print("Finding thetas without estimator...")
	estimator_pool.find_thetass_naive(num_qubits)
	costs_without_estimator = estimator_pool.get_costs()
	# costs_without_estimator.append(np.mean(costs).item())
	is_without_estimator = estimator_pool.get_min_stepss()
	# is_without_estimator.append(np.mean(i).item())
	print("Finding thetas with estimator...")
	estimator_pool2 = estimator.EstimatorCompiler([], new_points=points2)
	estimator_pool2.find_thetass_with_estimator(num_qubits)
	costs_with_estimator = estimator_pool2.get_costs()
	# costs_with_estimator.append(np.mean(costs).item())
	is_with_estimator = estimator_pool2.get_min_stepss()
	# is_with_estimator.append(np.mean(i).item())

	records = {
		"num_qubits": num_qubits,
		"k": k,
		"cost_with_estimator": np.mean(costs_with_estimator).item(),
		"cost_without_estimator": np.mean(costs_without_estimator).item(),
		"is_with_estimator": np.mean(is_with_estimator).item(),
		"is_without_estimator": np.mean(is_without_estimator).item()	
	}

	file_name = rf"./data/records_numqubit={num_qubits}_estimator.csv"
	if os.path.exists(file_name):
		df = pd.read_csv(file_name)
		df = df[df['k'] != k]  # Remove rows with the same k
		df = pd.concat([df, pd.DataFrame([records])], ignore_index=True)
		df.to_csv(file_name, index=False)
	else:
		pd.DataFrame([records]).to_csv(file_name, index=False)
