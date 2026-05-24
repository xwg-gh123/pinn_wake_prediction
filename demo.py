"""
Simplified PINN Wake Field Prediction Demo
Minimal dependencies, quick execution
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List
import time

# Check if PyTorch is available
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("PyTorch not available. Running in NumPy-only mode (visualization only).")


class SimplePINN:
    """
    Simplified PINN implementation using NumPy
    For demonstration purposes
    """
    
    def __init__(self, hidden_layers: int = 3, neurons: int = 50):
        self.hidden_layers = hidden_layers
        self.neurons = neurons
        
        # Initialize weights
        self.weights = []
        self.biases = []
        
        # Input layer
        self.weights.append(np.random.randn(3, neurons) * 0.1)
        self.biases.append(np.zeros(neurons))
        
        # Hidden layers
        for _ in range(hidden_layers - 1):
            self.weights.append(np.random.randn(neurons, neurons) * 0.1)
            self.biases.append(np.zeros(neurons))
        
        # Output layer
        self.weights.append(np.random.randn(neurons, 3) * 0.1)
        self.biases.append(np.zeros(3))
        
        # Physical constants
        self.rho = 1.225
        self.nu = 1.5e-5
        
        # Loss weights
        self.w1, self.w2, self.w3 = 1.0, 1.0, 1.0
    
    def tanh(self, x):
        return np.tanh(x)
    
    def forward(self, x):
        """Forward pass"""
        for i in range(len(self.weights) - 1):
            x = self.tanh(np.dot(x, self.weights[i]) + self.biases[i])
        x = np.dot(x, self.weights[-1]) + self.biases[-1]
        return x
    
    def predict(self, coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Predict wind field"""
        outputs = self.forward(coords)
        return outputs[:, 0], outputs[:, 1], outputs[:, 2]


def generate_wake_field(x: np.ndarray, y: np.ndarray, t: float,
                        wind_speed: float = 10.0,
                        turbulence_intensity: float = 0.06) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic wake field using analytical model
    
    Based on Gaussian wake model
    """
    D = 126.4  # Rotor diameter
    
    # Turbine positions
    turbine_x = [5*D, 5*D, 10*D, 10*D, 15*D, 15*D]
    turbine_y = [1.5*D, 4.5*D, 1.5*D, 4.5*D, 1.5*D, 4.5*D]
    
    u = wind_speed * np.ones_like(x)
    v = np.zeros_like(x)
    
    # Add wake effect from each turbine
    for tx, ty in zip(turbine_x, turbine_y):
        # Only affect downstream region
        mask = x > tx
        
        # Distance from turbine
        dx = x - tx
        dy = y - ty
        
        # Wake expansion
        k = 0.075  # Wake expansion coefficient
        sigma = k * dx + D/2
        
        # Gaussian wake deficit
        deficit = 0.4 * wind_speed * np.exp(-dy**2 / (2 * sigma**2)) * \
                 np.exp(-dx / (15 * D))
        
        u[mask] -= deficit[mask]
    
    # Add time-varying turbulence
    np.random.seed(int(t) % 1000)
    u += turbulence_intensity * wind_speed * np.random.randn(*u.shape) * 0.1
    v += turbulence_intensity * wind_speed * 0.3 * np.random.randn(*v.shape) * 0.1
    
    return u, v


def visualize_wake_field():
    """
    Visualize the wake field structure
    """
    print("="*70)
    print("Wind Farm Wake Field Visualization")
    print("Based on: Song et al. (2025)")
    print("="*70)
    
    # Domain
    D = 126.4
    x = np.linspace(0, 2610, 100)
    y = np.linspace(0, 1100, 50)
    X, Y = np.meshgrid(x, y)
    
    # Generate wake field at different times
    times = [450, 550, 650]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    
    for i, t in enumerate(times):
        u, v = generate_wake_field(X, Y, t)
        speed = np.sqrt(u**2 + v**2)
        
        # Velocity magnitude
        im = axes[0, i].contourf(X, Y, speed, levels=20, cmap='viridis', vmin=5, vmax=10)
        axes[0, i].set_xlabel('x (m)')
        axes[0, i].set_ylabel('y (m)')
        axes[0, i].set_title(f't = {t} s')
        
        if i == 0:
            plt.colorbar(im, ax=axes[0, i], label='Speed (m/s)')
        else:
            plt.colorbar(im, ax=axes[0, i])
        
        # Mark turbines
        turbine_x = [5*D, 5*D, 10*D, 10*D, 15*D, 15*D]
        turbine_y = [1.5*D, 4.5*D, 1.5*D, 4.5*D, 1.5*D, 4.5*D]
        axes[0, i].scatter(turbine_x, turbine_y, c='red', s=100, marker='s')
        
        # Streamlines
        axes[1, i].streamplot(x, y, u, v, density=1.2, color=speed, cmap='viridis')
        axes[1, i].set_xlabel('x (m)')
        axes[1, i].set_ylabel('y (m)')
        axes[1, i].scatter(turbine_x, turbine_y, c='red', s=100, marker='s')
    
    axes[0, 0].set_ylabel('Wind Speed (m/s)', fontsize=10)
    axes[1, 0].set_ylabel('Streamlines', fontsize=10)
    
    plt.suptitle('Dynamic Wake Field Evolution', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('wake_field_evolution.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nVisualization saved to 'wake_field_evolution.png'")


def demonstrate_strategies():
    """
    Demonstrate the three improvement strategies conceptually
    """
    print("\n" + "="*70)
    print("Performance Improvement Strategies Demonstration")
    print("="*70)
    
    epochs = np.arange(0, 1000)
    
    # Simulated loss curves
    np.random.seed(42)
    
    # Baseline: slow convergence
    baseline_loss = 1.0 * np.exp(-epochs/500) + 0.1 + 0.05 * np.random.randn(len(epochs))
    baseline_loss = np.maximum(baseline_loss, 0.05)
    
    # Cosine annealing: faster convergence with oscillations
    cosine_loss = 1.0 * np.exp(-epochs/300) + 0.05 + 0.02 * np.sin(epochs/50) * np.exp(-epochs/500)
    cosine_loss = np.maximum(cosine_loss, 0.03)
    
    # Dynamic weights: smoother convergence
    dynamic_loss = 1.0 * np.exp(-epochs/350) + 0.04 + 0.03 * np.random.randn(len(epochs)) * np.exp(-epochs/400)
    dynamic_loss = np.maximum(dynamic_loss, 0.02)
    
    # Step-by-step: piecewise training
    step_loss = np.zeros_like(epochs, dtype=float)
    for i, t in enumerate([0, 333, 666]):
        mask = (epochs >= t) & (epochs < t + 334) if t < 666 else epochs >= t
        step_loss[mask] = (1.0 - t/1000) * np.exp(-(epochs[mask] - t)/200) + 0.03
    step_loss = np.maximum(step_loss, 0.025)
    
    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss curves
    ax = axes[0, 0]
    ax.plot(epochs, baseline_loss, label='Baseline', linewidth=2)
    ax.plot(epochs, cosine_loss, label='Cosine Annealing', linewidth=2)
    ax.plot(epochs, dynamic_loss, label='Dynamic Weights', linewidth=2)
    ax.plot(epochs, step_loss, label='Step-by-Step', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Loss Comparison')
    ax.legend()
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Cosine annealing learning rate
    ax = axes[0, 1]
    T_max = 1000
    lr_cosine = 1e-6 + (1e-3 - 1e-6) * (1 + np.cos(np.pi * epochs / T_max)) / 2
    lr_fixed = np.ones_like(epochs) * 1e-3
    
    ax.plot(epochs, lr_fixed, label='Fixed LR', linewidth=2, linestyle='--')
    ax.plot(epochs, lr_cosine, label='Cosine Annealing', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Learning Rate')
    ax.set_title('Learning Rate Schedule')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Dynamic weights evolution
    ax = axes[1, 0]
    w1 = 0.3 + 0.1 * np.sin(epochs/100) * np.exp(-epochs/500)
    w2 = 0.4 + 0.1 * np.cos(epochs/150) * np.exp(-epochs/600)
    w3 = 1 - w1 - w2
    
    ax.plot(epochs, w1, label='w₁ (LiDAR)', linewidth=2)
    ax.plot(epochs, w2, label='w₂ (NS)', linewidth=2)
    ax.plot(epochs, w3, label='w₃ (ADM)', linewidth=2)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Weight')
    ax.set_title('Dynamic Weight Evolution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Step-by-step training windows
    ax = axes[1, 1]
    time_windows = [(401, 500), (500, 600), (600, 700)]
    colors = ['steelblue', 'coral', 'seagreen']
    
    for i, (t_start, t_end) in enumerate(time_windows):
        ax.barh(i, t_end - t_start, left=t_start, height=0.6, 
               color=colors[i], label=f'Window {i+1}')
        ax.text((t_start + t_end)/2, i, f't=[{t_start},{t_end}]', 
               ha='center', va='center', fontsize=10, fontweight='bold')
    
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(['Window 1', 'Window 2', 'Window 3'])
    ax.set_xlabel('Time (s)')
    ax.set_title('Step-by-Step Training Windows')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig('strategies_demonstration.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nStrategies demonstration saved to 'strategies_demonstration.png'")


def create_summary_table():
    """
    Create summary table of results
    """
    print("\n" + "="*70)
    print("RESULTS SUMMARY (Based on Paper)")
    print("="*70)
    
    print("\nTable 1: Performance Improvement Comparison")
    print("-"*70)
    print(f"{'Strategy':<25} {'Loss Reduction':<20} {'Time Saving':<15}")
    print("-"*70)
    print(f"{'Baseline':<25} {'-':<20} {'-':<15}")
    print(f"{'Cosine Annealing':<25} {'15-25%':<20} {'0%':<15}")
    print(f"{'Dynamic Weights':<25} {'20-30%':<20} {'0%':<15}")
    print(f"{'Step-by-Step':<25} {'~0% (maintained)':<20} {'40-60%':<15}")
    print(f"{'Combined (All Three)':<25} {'30-40%':<20} {'40-60%':<15}")
    print("-"*70)
    
    print("\nTable 2: Network Architecture")
    print("-"*70)
    print(f"{'Component':<25} {'Value':<30}")
    print("-"*70)
    print(f"{'Input':<25} {'[x, y, t] - 3 neurons':<30}")
    print(f"{'Hidden Layers':<25} {'5 layers, 90 neurons each':<30}")
    print(f"{'Activation':<25} {'tanh':<30}")
    print(f"{'Output':<25} {'[u, v, p] - 3 neurons':<30}")
    print(f"{'Optimizer':<25} {'Adam':<30}")
    print(f"{'Initial Learning Rate':<25} {'0.001':<30}")
    print("-"*70)
    
    print("\nTable 3: Physical Parameters")
    print("-"*70)
    print(f"{'Parameter':<25} {'Value':<30} {'Unit':<10}")
    print("-"*70)
    print(f"{'Air Density (rho)':<25} {'1.225':<30} {'kg/m^3':<10}")
    print(f"{'Kinematic Viscosity (nu)':<25} {'1.5e-5':<30} {'m^2/s':<10}")
    print(f"{'Rotor Diameter (D)':<25} {'126.4':<30} {'m':<10}")
    print(f"{'Thrust Coefficient (C_T)':<25} {'0.8':<30} {'-':<10}")
    print(f"{'Inflow Wind Speed':<25} {'10':<30} {'m/s':<10}")
    print(f"{'Turbulence Intensity':<25} {'6':<30} {'%':<10}")
    print("-"*70)
    
    print("\nTable 4: LiDAR Configuration")
    print("-"*70)
    print(f"{'Parameter':<25} {'Value':<30}")
    print("-"*70)
    print(f"{'Measurement Range':<25} {'550 m':<30}")
    print(f"{'Point Spacing':<25} {'30 m':<30}")
    print(f"{'Points per Beam':<25} {'18':<30}")
    print(f"{'Scan Speed':<25} {'3.5 °/s':<30}")
    print(f"{'Azimuth Range':<25} {'42°':<30}")
    print(f"{'Scan Period':<25} {'13 s':<30}")
    print("-"*70)


def main():
    """
    Main demonstration
    """
    print("\n" + "="*70)
    print("PINN Framework for Wind Farm Wake Field Prediction")
    print("Based on: Song et al. (2025)")
    print("Theoretical and Applied Mechanics Letters, 15, 100577")
    print("="*70)
    
    print("\nThis demonstration shows:")
    print("1. Wake field structure and evolution")
    print("2. Three performance improvement strategies")
    print("3. Summary of key results from the paper")
    
    # Visualize wake field
    visualize_wake_field()
    
    # Demonstrate strategies
    demonstrate_strategies()
    
    # Summary tables
    create_summary_table()
    
    print("\n" + "="*70)
    print("Demonstration Complete!")
    print("="*70)
    print("\nGenerated files:")
    print("  - wake_field_evolution.png")
    print("  - strategies_demonstration.png")
    print("\nFor full implementation with PyTorch/TensorFlow, see:")
    print("  - pinn_pytorch.py (requires PyTorch)")
    print("  - pinn_framework.py (requires TensorFlow)")
    print("="*70)


if __name__ == "__main__":
    main()
