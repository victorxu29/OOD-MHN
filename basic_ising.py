import numpy as np
import matplotlib.pyplot as plt
rng = np.random.default_rng()
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

# ising model
b = 1    # critical b = 0.5 ln(1+sqrt2) = 0.4407
grid = np.random.randint(0, 2, (50, 50))*2 -1
Lx, Ly = np.shape(grid)
initial_grid = grid.copy()

m_list = []
E_list = []
grid_list = []

E = 0
for i in range(Lx):
    for j in range(Ly):
        o1 = grid[i,j]
        sum_o2 = grid[ (i+1) % Lx, j ] + grid[ i, (j+1) % Ly ] # wrap, also only count right and down so there's no double count
        E += -1 * o1 * sum_o2

E_list.append(E)

n = 1000**2
for loop in range(n):
    m = 1/(Lx*Ly) * np.sum(grid)
    m_list.append(m)
    
    i = np.random.randint(0, Lx)
    j = np.random.randint(0, Ly)
    o1 = grid[i,j]
    sum_o2 = grid[ (i+1) % Lx, j ] + grid[ (i-1) % Lx, j ] + grid[ i, (j+1) % Ly ] + grid[ i, (j-1) % Ly ] # wrap
    dE = 2 * o1 * sum_o2
    
    # metropolis
    P = min(1, np.exp(-b*dE))  # autoflip if dE<=0, maybeflip if dE>0
    if rng.random() < P:
        grid[i,j] = -grid[i,j]
        E += dE

    '''
    alternative algorithm: heat bath
        P = 1/(1+np.exp(b*dE))  # flip with this probability regardless
        if rng.random() < P:
            grid[i,j] = -grid[i,j]
    '''
        
    E_list.append(E)
    static_grid = grid.copy()
    grid_list.append(static_grid)

fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].imshow(initial_grid, cmap="gray")
axes[0].set_title("Initial state")
axes[0].axis("off")
axes[1].imshow(grid, cmap="gray")
axes[1].set_title("After Metropolis")
axes[1].axis("off")
plt.tight_layout()
plt.show()

# observables
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
axes[0].plot(m_list)
axes[0].set_xlabel("MCMC Moves")
axes[0].set_ylabel("Magnetization")
axes[1].plot(E_list)
axes[1].set_xlabel("MCMC Moves")
axes[1].set_ylabel("Energy")
plt.tight_layout()
plt.show()

# animation which takes a long time to load
'''
squares = np.arange(1000)**2
anim_grid_list = np.array(grid_list)[squares[::10]]
fig = plt.gcf()
def get_step(n):
    plt.imshow(anim_grid_list[n], cmap="gray")

anim = FuncAnimation(fig, get_step, frames=len(anim_grid_list), interval=80)

HTML(anim.to_jshtml())
# anim.save("ising_anim.mp4", writer="ffmpeg", fps=10)    # if the above html doesn't work
'''
