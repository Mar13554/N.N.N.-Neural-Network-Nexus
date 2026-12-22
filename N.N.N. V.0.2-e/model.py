# NNN V.0.2-e
import numpy as np, random, copy, secrets
from numpy.typing import NDArray

global_seed = secrets.randbits(64); numpy_rng = np.random.default_rng(seed=global_seed); global_random = random.Random(global_seed)
def set_global_seed(seed_num: int):
    global global_seed, numpy_rng, global_random
    global_seed = seed_num
    numpy_rng = np.random.default_rng(seed=seed_num)
    global_random = random.Random(seed_num)

def MSE(expected_output: NDArray[np.float64], real_output: NDArray[np.float64]) -> float:
    if expected_output.shape != real_output.shape: raise Exception(f"MSE, {expected_output.shape} != {real_output.shape}")
    return float(np.mean((expected_output - real_output)**2))
def MAE(expected_output: NDArray[np.float64], real_output: NDArray[np.float64]) -> float:
    if expected_output.shape != real_output.shape: raise Exception(f"MAE, {expected_output.shape} != {real_output.shape}")
    return float(np.mean(np.abs(expected_output - real_output)))
def SCORE(errors: list[float]) -> NDArray[np.float64]:
    NP_errors = np.array(errors)
    d = max(NP_errors) - min(NP_errors)
    if d == 0: d = 1
    return 100*(1 - (NP_errors - min(NP_errors))/d)
Functions = {"MSE": MSE, "MAE": MAE, "SCORE": SCORE}

def random_sparse_matrix(rows: int, cols: int, chance):
  values = numpy_rng.random(size=(rows, cols))
  mask = numpy_rng.random(size=(rows, cols)) < chance
  return (values-0.5) * mask

def random_picker(I, P):
    CI = copy.copy(I)
    if not CI: raise Exception("Error: Items list is empty")
    if len(CI) != len(P): raise Exception(f"Error: Items Length {len(CI)} != 'Probabilities' Length {len(P)}")
    if len(CI) == 1:
        while True: yield I[0]
    while True:
        yield global_random.choices(CI, weights=P, k=1)[0]

class Layer:
    def __init__(self, weights, nodes):
        self.weight_shape = (weights, nodes); self.bias_shape = nodes
        self.weight_matrix = numpy_rng.random(size=(weights, nodes))
        self.bias_matrix = numpy_rng.random(size=nodes)
        self.input_result = None; self.output_result = None
    def calc(self, inputs):
        self.input_result = inputs @ self.weight_matrix + self.bias_matrix
        self.output_result = self.input_result

class Model:
    def __init__(self, layer_amount: list[int]):
        #Format of layers_amount: [input, ..., ..., output]
        self.Layers = [] #Excluding input
        self.input_length = layer_amount[0]; self.output_length = layer_amount[-1]
        for i in range(1, len(layer_amount)):
            temp_layer = Layer(layer_amount[i-1], layer_amount[i])
            self.Layers.append(temp_layer)
        self.length_l = len(self.Layers)
        self.layer_structure = layer_amount

    def forward_pass(self, inputs: NDArray[np.float64]):
        if len(inputs[0]) != self.input_length: raise Exception(f"Input size doesn't match input nodes {len(inputs[0])} != {self.input_length}")
        self.Layers[0].calc(inputs)
        for i in range(1, self.length_l):
            self.Layers[i].calc(self.Layers[i-1].output_result)
        return self.Layers[-1].output_result

    # "Learning" (Mutation)
    def mutate(self, chance: float, magnitude: float):
        for layer in self.Layers:
            layer.weight_matrix += random_sparse_matrix(*layer.weight_shape, chance)*magnitude
            layer.bias_matrix += random_sparse_matrix(1, layer.bias_shape, chance).flatten()*magnitude

    def clear_out(self):
        for layer_select in self.Layers:
            layer_select.input_result = None
            layer_select.output_result = None

    def show(self):
        if max(self.layer_structure) <= 10:
            for i in self.Layers:
                print("Weight Matrix: \n", i.weight_matrix, "\n", "Bias Matrix: \n", i.bias_matrix, "\n","Input Result: \n", i.input_result, "\n", "Output Result: \n", i.output_result, "\n")
        else:
            print(f"Layer 0 (input layer): Nodes: {self.input_length}")
            for idx in range(1, self.length_l+1):
                print(f"Layer: {idx}, Nodes: {self.Layers[idx-1].bias_matrix.size}, Weights amount: {self.Layers[idx-1].weight_matrix.size}")

class Group:
    def __init__(self, num: int, layers: list[Layer]):
        self.group = [Model(layers) for _ in range(num)]

    def sort(self, scores):
        if len(self.group) != len(scores): raise Exception(f"Group size {len(self.group)} != Score size {len(scores)}")
        pairs = sorted(zip(self.group, scores.tolist()), key=lambda x: x[1], reverse=True)
        tuple_group, ordered_scores = zip(*pairs)
        self.group = list(tuple_group)
        return ordered_scores

    def next(self, ratio_removed: float, chance: float, magnitude: float):
        if 1 < ratio_removed < 100: R = ratio_removed/100
        elif 0 < ratio_removed < 1: R = ratio_removed
        else: raise Exception("No.")
        n = round(len(self.group) * R) # Number Removed
        N = len(self.group)-n
        # Asymptotic Formula of y^(x+1)-2y+1=0 from geometric series = 1
        R = 1/2 + 1/2**(N+2) + (N+1)/2**(2*N+3) + (N+1)*(3*N+2)/(2**(3*N+5))
        P = [round(R**i, 6) for i in range(1, N+1)]
        self.group = self.group[:N]
        Gen = random_picker(self.group, P)
        for _ in range(n):
            model = copy.deepcopy(next(Gen))
            model.mutate(chance, magnitude)
            self.group.append(model)

    def selection(self, error_function, ratio_removed: float, chance: float, magnitude: float):
        errors = [error_function(model) for model in self.group]
        MAX = max(errors); MIN = min(errors) # This is on purpose to get the inverse
        d = (MAX - MIN if MAX - MIN != 0 else 1)
        scores = Functions["SCORE"](errors)
        ordered_score = self.sort(scores)
        self.next(ratio_removed, chance, magnitude)
        return (1-np.array(ordered_score)/100)*d + MIN # Ordered Error
