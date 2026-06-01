import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

class HopfieldNetwork:
    def __init__(self, size=9):
        self.size = size
        self.weights = np.zeros((size, size))

    def train_step(self, pattern):
        p = pattern.flatten().reshape(-1, 1)
        self.weights += np.dot(p, p.T)
        np.fill_diagonal(self.weights, 0)

    def recover_step_by_step(self, input_vec, max_steps=4):
      
        state = input_vec.flatten().astype(float)
        history = [state.copy()] 
        
        for _ in range(max_steps):
            new_state = state.copy()
            
            for i in range(self.size):
                raw_input = np.dot(self.weights[i], state)
                new_state[i] = 1 if raw_input >= 0 else -1
            
            state = new_state.copy()
            history.append(state)
        return history

pattern_T = np.array([
     1, -1, -1,
     1,  1,  1,
     1, -1,  1
])

net = HopfieldNetwork(9)
for _ in range(8):  
    net.train_step(pattern_T)



test_input = pattern_T.copy()
test_input[0] = -1 
# test_input[3] = -1 
test_input[6] = -1 
test_input[8] = -1 

history = net.recover_step_by_step(test_input, max_steps=4)


def plot_recovery_evolution(history):
    my_cmap = ListedColormap(['#3FC1C9', '#FC5185'])
    num_steps = len(history)
    fig, axes = plt.subplots(1, num_steps, figsize=(15, 3))
    
    titles = ["Input (Damaged)"] + [f"Iteration {i}" for i in range(1, num_steps)]
    
    for i, state in enumerate(history):
        grid = state.reshape(3, 3)
        axes[i].imshow(grid, cmap=my_cmap, vmin=-1, vmax=1)
        axes[i].set_title(titles[i])
        axes[i].axis('off')
        
        
        print(f"步骤 {i} 的状态:\n{grid}\n")

    plt.tight_layout()
    plt.show()

print("开始演化过程观察...")
plot_recovery_evolution(history)
