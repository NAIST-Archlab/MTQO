from memqoop import estimator
import numpy as np
import pandas as pd
import os
num_qubits = 2

costs_with_estimator = []
costs_without_estimator = []
is_with_estimator = []
is_without_estimator = []

for k in range(2,5):

	points = estimator.gen_points(k, num_qubits)
	points2 = points.copy()
	estimator_pool = estimator.EstimatorCompiler([], new_points=points)


	print(f"num_qubits: {num_qubits}, k: {k}")

	print("Finding thetas without estimator...")
	estimator_pool.find_thetass_naive(num_qubits)
	costs = estimator_pool.get_costs()
	costs_without_estimator.append(np.mean(costs))
	i = estimator_pool.get_min_stepss()
	is_without_estimator.append(np.mean(i))
	print("Finding thetas with estimator...")
	estimator_pool2 = estimator.EstimatorCompiler([], new_points=points2)
	estimator_pool2.find_thetass_with_estimator(num_qubits)
	costs = estimator_pool2.get_costs()
	costs_with_estimator.append(np.mean(costs))
	i = estimator_pool2.get_min_stepss()
	is_with_estimator.append(np.mean(i))






	# records = {
	# 	"num_qubits": num_qubits,
	# 	"k": k,
	# 	"cost_with_estimator": (costs_with_estimator),
	# 	"cost_without_estimator": (costs_without_estimator),
	# 	"is_with_estimator": (is_with_estimator),
	# 	"is_without_estimator": (is_without_estimator)
	# }
	# file_name = rf"./data/records_numqubit={num_qubits}_estimator.csv"
	# if os.path.exists(file_name):
	# 	pd.DataFrame([records]).to_csv(file_name, mode='a', header=False, index=False)
	# else:
	# 	pd.DataFrame([records]).to_csv(file_name, index=False)