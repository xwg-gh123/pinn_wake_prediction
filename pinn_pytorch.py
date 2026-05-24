"""
Physics-Informed Neural Network for Wind Farm Wake Field Prediction
PyTorch Implementation
Based on: Song et al. (2025)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, List, Dict
import matplotlib.pyplot as plt
import time


class PINN(nn.Module):
    """
    Physics-Informed Neural Network for Wake Field Prediction
    """
    
    def __init__(self, hidden_layers: int = 5, neurons: int = 90):
        super(PINN, self).__init__()
        
        # Build network layers
        layers = []
        layers.append(nn.Linear(3, neurons))  # Input: [x, y, t]
        layers.append(nn.Tanh())
        
        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(neurons, neurons))
            layers.append(nn.Tanh())
        
        layers.append(nn.Linear(neurons, 3))  # Output: [u, v, p]
        
        self.net = nn.Sequential(*layers)
        
        # Physical constants
        self.rho = 1.225  # Air density (kg/m³)
        self.nu = 1.5e-5  # Kinematic viscosity (m²/s)
        
        # Loss weights
        self.w1 = 1.0
        self.w2 = 1.0
        self.w3 = 1.0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        return self.net(x)
    
    def compute_derivatives(self, coords: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """
        Compute spatial and temporal derivatives using automatic differentiation
        
        Args:
            coords: Tensor of shape (N, 3) containing [x, y, t]
        """
        coords = coords.requires_grad_(True)
        
        outputs = self.forward(coords)
        u = outputs[:, 0:1]
        v = outputs[:, 1:2]
        p = outputs[:, 2:3]
        
        # Compute gradients
        ones = torch.ones_like(u)
        
        # First derivatives
        u_x = torch.autograd.grad(u, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
        u_y = torch.autograd.grad(u, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
        u_t = torch.autograd.grad(u, coords, grad_outputs=ones, create_graph=True)[0][:, 2:3]
        
        v_x = torch.autograd.grad(v, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
        v_y = torch.autograd.grad(v, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
        v_t = torch.autograd.grad(v, coords, grad_outputs=ones, create_graph=True)[0][:, 2:3]
        
        p_x = torch.autograd.grad(p, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
        p_y = torch.autograd.grad(p, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
        
        # Second derivatives
        u_xx = torch.autograd.grad(u_x, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
        u_yy = torch.autograd.grad(u_y, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
        
        v_xx = torch.autograd.grad(v_x, coords, grad_outputs=ones, create_graph=True)[0][:, 0:1]
        v_yy = torch.autograd.grad(v_y, coords, grad_outputs=ones, create_graph=True)[0][:, 1:2]
        
        return (u, v, p, u_x, u_y, u_t, v_x, v_y, v_t, p_x, p_y, u_xx, u_yy, v_xx, v_yy)
    
    def ns_residuals(self, coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute Navier-Stokes equation residuals
        """
        (u, v, p, u_x, u_y, u_t, v_x, v_y, v_t, p_x, p_y, 
         u_xx, u_yy, v_xx, v_yy) = self.compute_derivatives(coords)
        
        # NS equation residuals
        e_u = (u_t + u * u_x + v * u_y + (1.0/self.rho) * p_x - 
               self.nu * (u_xx + u_yy))
        
        e_v = (v_t + u * v_x + v * v_y + (1.0/self.rho) * p_y - 
               self.nu * (v_xx + v_yy))
        
        # Continuity equation
        e_div = u_x + v_y
        
        return e_u, e_v, e_div
    
    def compute_turbine_force(self, x: torch.Tensor, y: torch.Tensor,
                               x_t: float, y_t: float, u_in: float, 
                               C_T: float, gamma: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute actuator disk force
        """
        epsilon = 5.0
        delta_x = 10.0
        
        r_sq = (x - x_t)**2 + (y - y_t)**2
        
        f = (-C_T * self.rho * (u_in * np.cos(gamma))**2 / 
             (2.0 * epsilon**2 * np.pi * delta_x) * 
             torch.exp(-r_sq / epsilon**2))
        
        f_u = f * np.cos(gamma)
        f_v = f * np.sin(gamma)
        
        return f_u, f_v


class CosineAnnealingLR:
    """
    Cosine Annealing Learning Rate Scheduler
    """
    
    def __init__(self, optimizer, initial_lr: float, T_max: int, eta_min: float = 1e-6):
        self.optimizer = optimizer
        self.initial_lr = initial_lr
        self.T_max = T_max
        self.eta_min = eta_min
        self.current_epoch = 0
        
    def step(self):
        """Update learning rate"""
        lr = self.eta_min + (self.initial_lr - self.eta_min) * \
             (1 + np.cos(np.pi * self.current_epoch / self.T_max)) / 2
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        self.current_epoch += 1
        return lr


class DynamicWeightAdjuster:
    """
    Dynamic weight adjustment for loss function
    """
    
    def __init__(self, update_freq: int = 100, alpha: float = 0.9):
        self.update_freq = update_freq
        self.alpha = alpha
        self.w1, self.w2, self.w3 = 1.0, 1.0, 1.0
        self.prev_losses = None
        
    def update(self, epoch: int, L_lidar: float, L_ns: float, L_adm: float):
        """Update weights based on gradient information"""
        if epoch % self.update_freq == 0 and epoch > 0 and self.prev_losses is not None:
            grads = np.abs(np.array([L_lidar, L_ns, L_adm]) - self.prev_losses)
            total_grad = np.sum(grads) + 1e-8
            
            new_w = grads / total_grad
            
            self.w1 = self.alpha * self.w1 + (1 - self.alpha) * new_w[0]
            self.w2 = self.alpha * self.w2 + (1 - self.alpha) * new_w[1]
            self.w3 = self.alpha * self.w3 + (1 - self.alpha) * new_w[2]
        
        self.prev_losses = np.array([L_lidar, L_ns, L_adm])
        return self.w1, self.w2, self.w3


def generate_training_data(n_lidar: int = 500, n_collocation: int = 1000,
                          t_start: float = 401, t_end: float = 700,
                          wind_speed: float = 10.0, 
                          turbulence_intensity: float = 0.06) -> Dict:
    """
    Generate synthetic training data
    """
    np.random.seed(42)
    
    # Domain
    x_domain = (0, 2610)
    y_domain = (0, 1100)
    
    # Turbine positions (6 NREL 5MW)
    D = 126.4
    turbine_x = [5*D, 5*D, 10*D, 10*D, 15*D, 15*D]
    turbine_y = [1.5*D, 4.5*D, 1.5*D, 4.5*D, 1.5*D, 4.5*D]
    
    # LiDAR measurement points
    x_lidar = np.random.uniform(x_domain[0], x_domain[1], n_lidar)
    y_lidar = np.random.uniform(y_domain[0], y_domain[1], n_lidar)
    t_lidar = np.random.uniform(t_start, t_end, n_lidar)
    
    coords_lidar = np.column_stack([x_lidar, y_lidar, t_lidar])
    
    # Generate wind field with wake effect
    u = wind_speed * np.ones(n_lidar)
    v = np.zeros(n_lidar)
    
    for i in range(n_lidar):
        for tx, ty in zip(turbine_x, turbine_y):
            if x_lidar[i] > tx:
                dx = x_lidar[i] - tx
                dy = y_lidar[i] - ty
                
                # Gaussian wake model
                deficit = 0.4 * wind_speed * np.exp(-dx / (10*D)) * \
                         np.exp(-dy**2 / (3*D)**2)
                u[i] -= deficit
    
    # Add turbulence
    u += turbulence_intensity * wind_speed * np.random.randn(n_lidar)
    v += turbulence_intensity * wind_speed * 0.3 * np.random.randn(n_lidar)
    
    # Line-of-sight projection
    theta = 0.3
    u_los = u * np.cos(theta) - v * np.sin(theta)
    
    # Collocation points for NS equations
    x_ns = np.random.uniform(x_domain[0], x_domain[1], n_collocation)
    y_ns = np.random.uniform(y_domain[0], y_domain[1], n_collocation)
    t_ns = np.random.uniform(t_start, t_end, n_collocation)
    coords_ns = np.column_stack([x_ns, y_ns, t_ns])
    
    # Collocation points for ADM
    coords_adm_list = []
    for tx, ty in zip(turbine_x, turbine_y):
        n_per_turbine = 50
        x_adm = np.random.uniform(tx - D, tx + D, n_per_turbine)
        y_adm = np.random.uniform(ty - D, ty + D, n_per_turbine)
        t_adm = np.random.uniform(t_start, t_end, n_per_turbine)
        coords_adm_list.append(np.column_stack([x_adm, y_adm, t_adm]))
    
    coords_adm = np.vstack(coords_adm_list)
    
    # Turbine parameters
    turbine_params = [
        {'x_pos': tx, 'y_pos': ty, 'u_in': wind_speed, 'C_T': 0.8, 'gamma': 0.0}
        for tx, ty in zip(turbine_x, turbine_y)
    ]
    
    return {
        'coords_lidar': torch.FloatTensor(coords_lidar),
        'u_los_true': torch.FloatTensor(u_los.reshape(-1, 1)),
        'theta': theta,
        'coords_ns': torch.FloatTensor(coords_ns),
        'coords_adm': torch.FloatTensor(coords_adm),
        'turbine_params': turbine_params,
        'u_true': u,
        'v_true': v
    }


def compute_loss(pinn: PINN, data: Dict, device: torch.device) -> Tuple[torch.Tensor, ...]:
    """
    Compute total loss
    """
    coords_lidar = data['coords_lidar'].to(device)
    u_los_true = data['u_los_true'].to(device)
    theta = data['theta']
    coords_ns = data['coords_ns'].to(device)
    coords_adm = data['coords_adm'].to(device)
    turbine_params = data['turbine_params']
    
    # LiDAR loss
    outputs = pinn(coords_lidar)
    u = outputs[:, 0:1]
    v = outputs[:, 1:2]
    u_los_pred = u * np.cos(theta) - v * np.sin(theta)
    L_lidar = torch.mean((u_los_pred - u_los_true)**2)
    
    # NS loss
    e_u, e_v, e_div = pinn.ns_residuals(coords_ns)
    L_ns = (torch.mean(e_u**2) + torch.mean(e_v**2) + torch.mean(e_div**2))
    
    # ADM loss
    e_u_adm, e_v_adm, e_div_adm = pinn.ns_residuals(coords_adm)
    
    x = coords_adm[:, 0:1]
    y = coords_adm[:, 1:2]
    
    f_u_total = torch.zeros_like(x)
    f_v_total = torch.zeros_like(x)
    
    for params in turbine_params:
        f_u, f_v = pinn.compute_turbine_force(
            x, y,
            params['x_pos'], params['y_pos'],
            params['u_in'], params['C_T'], params['gamma']
        )
        f_u_total += f_u
        f_v_total += f_v
    
    e_u_modified = e_u_adm - f_u_total / pinn.rho
    e_v_modified = e_v_adm - f_v_total / pinn.rho
    
    L_adm = (torch.mean(e_u_modified**2) + torch.mean(e_v_modified**2) + 
             torch.mean(e_div_adm**2))
    
    total_loss = pinn.w1 * L_lidar + pinn.w2 * L_ns + pinn.w3 * L_adm
    
    return total_loss, L_lidar, L_ns, L_adm


def train_baseline(pinn: PINN, data: Dict, device: torch.device, 
                   epochs: int = 2000, verbose: int = 500) -> Dict:
    """
    Train baseline PINN (fixed learning rate)
    """
    optimizer = optim.Adam(pinn.parameters(), lr=0.001)
    
    history = {'loss': [], 'loss_lidar': [], 'loss_ns': [], 'loss_adm': []}
    
    start_time = time.time()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        total, L_lidar, L_ns, L_adm = compute_loss(pinn, data, device)
        
        total.backward()
        optimizer.step()
        
        history['loss'].append(float(total.item()))
        history['loss_lidar'].append(float(L_lidar.item()))
        history['loss_ns'].append(float(L_ns.item()))
        history['loss_adm'].append(float(L_adm.item()))
        
        if verbose > 0 and (epoch + 1) % verbose == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total.item():.6e}")
    
    training_time = time.time() - start_time
    
    return {
        'history': history,
        'training_time': training_time,
        'final_loss': history['loss'][-1]
    }


def train_with_cosine_annealing(pinn: PINN, data: Dict, device: torch.device,
                                 epochs: int = 2000, verbose: int = 500) -> Dict:
    """
    Train PINN with cosine annealing learning rate
    """
    optimizer = optim.Adam(pinn.parameters(), lr=0.001)
    scheduler = CosineAnnealingLR(optimizer, initial_lr=0.001, T_max=epochs, eta_min=1e-6)
    
    history = {'loss': [], 'lr': []}
    
    start_time = time.time()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        total, _, _, _ = compute_loss(pinn, data, device)
        
        total.backward()
        optimizer.step()
        
        lr = scheduler.step()
        
        history['loss'].append(float(total.item()))
        history['lr'].append(lr)
        
        if verbose > 0 and (epoch + 1) % verbose == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total.item():.6e}, LR: {lr:.6e}")
    
    training_time = time.time() - start_time
    
    return {
        'history': history,
        'training_time': training_time,
        'final_loss': history['loss'][-1]
    }


def train_with_dynamic_weights(pinn: PINN, data: Dict, device: torch.device,
                                epochs: int = 2000, verbose: int = 500) -> Dict:
    """
    Train PINN with dynamic weight adjustment
    """
    optimizer = optim.Adam(pinn.parameters(), lr=0.001)
    weight_adjuster = DynamicWeightAdjuster(update_freq=100, alpha=0.9)
    
    history = {'loss': [], 'weights': []}
    
    start_time = time.time()
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        total, L_lidar, L_ns, L_adm = compute_loss(pinn, data, device)
        
        total.backward()
        optimizer.step()
        
        # Update weights
        w1, w2, w3 = weight_adjuster.update(
            epoch, 
            float(L_lidar.item()), 
            float(L_ns.item()), 
            float(L_adm.item())
        )
        pinn.w1, pinn.w2, pinn.w3 = w1, w2, w3
        
        history['loss'].append(float(total.item()))
        history['weights'].append((w1, w2, w3))
        
        if verbose > 0 and (epoch + 1) % verbose == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {total.item():.6e}, "
                  f"Weights: ({w1:.3f}, {w2:.3f}, {w3:.3f})")
    
    training_time = time.time() - start_time
    
    return {
        'history': history,
        'training_time': training_time,
        'final_loss': history['loss'][-1]
    }


def train_step_by_step(pinn: PINN, data_generator, device: torch.device,
                       time_windows: List[Tuple[float, float]],
                       epochs_per_window: int = 700, verbose: int = 200) -> Dict:
    """
    Train PINN using step-by-step strategy
    """
    optimizer = optim.Adam(pinn.parameters(), lr=0.001)
    
    history = {'loss': [], 'window_epochs': []}
    
    start_time = time.time()
    
    for i, (t_start, t_end) in enumerate(time_windows):
        print(f"\n{'='*60}")
        print(f"Window {i+1}/{len(time_windows)}: t = [{t_start:.1f}, {t_end:.1f}] s")
        print(f"{'='*60}")
        
        # Generate data for this window
        data = data_generator(t_start=t_start, t_end=t_end, n_lidar=300, n_collocation=500)
        
        window_losses = []
        
        for epoch in range(epochs_per_window):
            optimizer.zero_grad()
            
            total, _, _, _ = compute_loss(pinn, data, device)
            
            total.backward()
            optimizer.step()
            
            window_losses.append(float(total.item()))
            history['loss'].append(float(total.item()))
            
            if verbose > 0 and (epoch + 1) % verbose == 0:
                print(f"  Epoch {epoch+1}/{epochs_per_window}, Loss: {total.item():.6e}")
        
        history['window_epochs'].append(len(window_losses))
        print(f"Window {i+1} completed. Final loss: {window_losses[-1]:.6e}")
    
    training_time = time.time() - start_time
    
    return {
        'history': history,
        'training_time': training_time,
        'final_loss': history['loss'][-1]
    }


def visualize_results(pinn: PINN, device: torch.device,
                      x_range: Tuple[float, float] = (0, 2610),
                      y_range: Tuple[float, float] = (0, 1100),
                      t_eval: float = 500,
                      resolution: int = 50):
    """
    Visualize predicted wake field
    """
    pinn.eval()
    
    # Create grid
    x = np.linspace(x_range[0], x_range[1], resolution)
    y = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x, y)
    
    coords = np.column_stack([
        X.flatten(),
        Y.flatten(),
        np.full(X.size, t_eval)
    ])
    
    with torch.no_grad():
        coords_tensor = torch.FloatTensor(coords).to(device)
        outputs = pinn(coords_tensor).cpu().numpy()
    
    u = outputs[:, 0].reshape(resolution, resolution)
    v = outputs[:, 1].reshape(resolution, resolution)
    
    speed = np.sqrt(u**2 + v**2)
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Velocity magnitude
    im1 = axes[0].contourf(X, Y, speed, levels=20, cmap='viridis')
    axes[0].set_xlabel('x (m)')
    axes[0].set_ylabel('y (m)')
    axes[0].set_title(f'Wind Speed Magnitude at t={t_eval}s')
    plt.colorbar(im1, ax=axes[0], label='Speed (m/s)')
    
    # Mark turbine positions
    D = 126.4
    turbine_x = [5*D, 5*D, 10*D, 10*D, 15*D, 15*D]
    turbine_y = [1.5*D, 4.5*D, 1.5*D, 4.5*D, 1.5*D, 4.5*D]
    axes[0].scatter(turbine_x, turbine_y, c='red', s=100, marker='s', label='Turbines')
    axes[0].legend()
    
    # Streamlines
    axes[1].streamplot(x, y, u, v, density=1.5, color=speed, cmap='viridis')
    axes[1].set_xlabel('x (m)')
    axes[1].set_ylabel('y (m)')
    axes[1].set_title('Velocity Streamlines')
    axes[1].scatter(turbine_x, turbine_y, c='red', s=100, marker='s')
    
    plt.tight_layout()
    plt.savefig('wake_field_prediction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("Visualization saved to 'wake_field_prediction.png'")


def run_comparison():
    """
    Run comparison study between different strategies
    """
    print("="*70)
    print("PINN Performance Improvement Strategies Comparison")
    print("Based on: Song et al. (2025)")
    print("="*70)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Generate training data
    print("\nGenerating training data...")
    data = generate_training_data(n_lidar=500, n_collocation=1000)
    
    results = {}
    
    # Test 1: Baseline
    print("\n" + "="*70)
    print("Test 1: Baseline PINN (Fixed LR, Fixed Weights)")
    print("="*70)
    
    pinn1 = PINN(hidden_layers=5, neurons=90).to(device)
    result1 = train_baseline(pinn1, data, device, epochs=2000, verbose=500)
    results['Baseline'] = result1
    
    # Test 2: Cosine Annealing
    print("\n" + "="*70)
    print("Test 2: PINN with Cosine Annealing")
    print("="*70)
    
    pinn2 = PINN(hidden_layers=5, neurons=90).to(device)
    result2 = train_with_cosine_annealing(pinn2, data, device, epochs=2000, verbose=500)
    results['Cosine Annealing'] = result2
    
    # Test 3: Dynamic Weights
    print("\n" + "="*70)
    print("Test 3: PINN with Dynamic Weight Adjustment")
    print("="*70)
    
    pinn3 = PINN(hidden_layers=5, neurons=90).to(device)
    result3 = train_with_dynamic_weights(pinn3, data, device, epochs=2000, verbose=500)
    results['Dynamic Weights'] = result3
    
    # Test 4: Step-by-Step
    print("\n" + "="*70)
    print("Test 4: Step-by-Step Training Strategy")
    print("="*70)
    
    pinn4 = PINN(hidden_layers=5, neurons=90).to(device)
    time_windows = [(401, 500), (500, 600), (600, 700)]
    result4 = train_step_by_step(
        pinn4, generate_training_data, device,
        time_windows=time_windows,
        epochs_per_window=700,
        verbose=200
    )
    results['Step-by-Step'] = result4
    
    # Summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    
    print(f"\n{'Strategy':<25} {'Final Loss':<15} {'Time (s)':<12}")
    print("-"*60)
    
    for name, res in results.items():
        print(f"{name:<25} {res['final_loss']:<15.6e} {res['training_time']:<12.1f}")
    
    # Plot comparison
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    for name, res in results.items():
        plt.plot(res['history']['loss'], label=name)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss Comparison')
    plt.legend()
    plt.yscale('log')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    names = list(results.keys())
    final_losses = [results[n]['final_loss'] for n in names]
    times = [results[n]['training_time'] for n in names]
    
    x = np.arange(len(names))
    width = 0.35
    
    ax1 = plt.gca()
    ax2 = ax1.twinx()
    
    bars1 = ax1.bar(x - width/2, final_losses, width, label='Final Loss', color='steelblue')
    bars2 = ax2.bar(x + width/2, times, width, label='Time (s)', color='coral')
    
    ax1.set_ylabel('Final Loss', color='steelblue')
    ax2.set_ylabel('Time (s)', color='coral')
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=15, ha='right', fontsize=9)
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.title('Performance Comparison')
    
    plt.tight_layout()
    plt.savefig('strategy_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nComparison plot saved to 'strategy_comparison.png'")
    
    # Visualize wake field
    print("\n" + "="*70)
    print("Visualizing Predicted Wake Field")
    print("="*70)
    
    visualize_results(pinn2, device, t_eval=500, resolution=30)
    
    return results


if __name__ == "__main__":
    results = run_comparison()
