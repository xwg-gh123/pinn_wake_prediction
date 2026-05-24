"""
Physics-Informed Neural Network for Wind Farm Wake Field Prediction
Based on: Song et al. (2025) - Wake field prediction of a wind farm based on a physics-informed neural network
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
import time


class PINNWakePrediction:
    """
    PINN framework for dynamic wake field prediction
    """
    
    def __init__(self, 
                 hidden_layers: int = 5,
                 neurons_per_layer: int = 90,
                 learning_rate: float = 0.001,
                 activation: str = 'tanh'):
        """
        Initialize PINN framework
        
        Args:
            hidden_layers: Number of hidden layers
            neurons_per_layer: Number of neurons per hidden layer
            learning_rate: Initial learning rate
            activation: Activation function
        """
        self.hidden_layers = hidden_layers
        self.neurons_per_layer = neurons_per_layer
        self.learning_rate = learning_rate
        self.activation = activation
        self.model = None
        self.optimizer = None
        
        # Physical constants
        self.rho = 1.225  # Air density (kg/m³)
        self.nu = 1.5e-5  # Kinematic viscosity (m²/s)
        
        # Loss weights
        self.w1 = 1.0  # LiDAR loss weight
        self.w2 = 1.0  # NS equation loss weight
        self.w3 = 1.0  # ADM loss weight
        
    def build_network(self):
        """
        Build the neural network architecture
        Input: [x, y, t]
        Output: [u, v, p]
        """
        inputs = keras.Input(shape=(3,), name='spatiotemporal_coords')
        
        x = inputs
        for i in range(self.hidden_layers):
            x = layers.Dense(self.neurons_per_layer, 
                           activation=self.activation,
                           name=f'hidden_{i+1}')(x)
        
        # Output layer: u, v, p
        outputs = layers.Dense(3, activation=None, name='output')(x)
        
        self.model = keras.Model(inputs=inputs, outputs=outputs, name='PINN_Wake')
        
        # Use Adam optimizer
        self.optimizer = keras.optimizers.Adam(learning_rate=self.learning_rate)
        
        return self.model
    
    def compute_derivatives(self, inputs: tf.Tensor) -> Tuple[tf.Tensor, ...]:
        """
        Compute spatial and temporal derivatives using automatic differentiation
        
        Args:
            inputs: Tensor of shape (N, 3) containing [x, y, t]
            
        Returns:
            Tuple of derivatives needed for NS equations
        """
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch(inputs)
            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch(inputs)
                outputs = self.model(inputs)
                u = outputs[:, 0:1]
                v = outputs[:, 1:2]
                p = outputs[:, 2:3]
            
            # First derivatives
            u_x = tape1.gradient(u, inputs)[:, 0:1]
            u_y = tape1.gradient(u, inputs)[:, 1:2]
            u_t = tape1.gradient(u, inputs)[:, 2:3]
            
            v_x = tape1.gradient(v, inputs)[:, 0:1]
            v_y = tape1.gradient(v, inputs)[:, 1:2]
            v_t = tape1.gradient(v, inputs)[:, 2:3]
            
            p_x = tape1.gradient(p, inputs)[:, 0:1]
            p_y = tape1.gradient(p, inputs)[:, 1:2]
        
        # Second derivatives
        u_xx = tape2.gradient(u_x, inputs)[:, 0:1]
        u_yy = tape2.gradient(u_y, inputs)[:, 1:2]
        
        v_xx = tape2.gradient(v_x, inputs)[:, 0:1]
        v_yy = tape2.gradient(v_y, inputs)[:, 1:2]
        
        del tape1, tape2
        
        return (u, v, p, u_x, u_y, u_t, v_x, v_y, v_t, p_x, p_y, u_xx, u_yy, v_xx, v_yy)
    
    def ns_residuals(self, inputs: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Compute Navier-Stokes equation residuals
        
        Args:
            inputs: Tensor of shape (N, 3) containing [x, y, t]
            
        Returns:
            Tuple of (e_u, e_v, e_div) residuals
        """
        (u, v, p, u_x, u_y, u_t, v_x, v_y, v_t, p_x, p_y, 
         u_xx, u_yy, v_xx, v_yy) = self.compute_derivatives(inputs)
        
        # NS equation residuals
        e_u = (u_t + u * u_x + v * u_y + (1/self.rho) * p_x - 
               self.nu * (u_xx + u_yy))
        
        e_v = (v_t + u * v_x + v * v_y + (1/self.rho) * p_y - 
               self.nu * (v_xx + v_yy))
        
        # Continuity equation
        e_div = u_x + v_y
        
        return e_u, e_v, e_div
    
    def compute_adm_force(self, x: tf.Tensor, y: tf.Tensor, 
                          x_turbine: float, y_turbine: float,
                          u_in: float, C_T: float, 
                          gamma: float = 0.0) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Compute actuator disk model force
        
        Args:
            x, y: Coordinate tensors
            x_turbine, y_turbine: Turbine position
            u_in: Inflow velocity
            C_T: Thrust coefficient
            gamma: Yaw angle (radians)
            
        Returns:
            Tuple of (f_u, f_v) force components
        """
        # Gaussian kernel parameters
        epsilon = 5.0  # Smoothing parameter
        delta_x = 10.0  # Disk thickness
        
        # Distance from turbine
        r_x = x - x_turbine
        r_y = y - y_turbine
        r_sq = tf.square(r_x) + tf.square(r_y)
        
        # Volumetric force
        f = (-C_T * self.rho * tf.square(u_in * tf.cos(gamma)) / 
             (2 * epsilon**2 * np.pi * delta_x) * 
             tf.exp(-r_sq / epsilon**2))
        
        # Project to x and y directions
        f_u = f * tf.cos(gamma)
        f_v = f * tf.sin(gamma)
        
        return f_u, f_v
    
    def loss_lidar(self, coords: tf.Tensor, u_los_true: tf.Tensor, 
                   theta: float) -> tf.Tensor:
        """
        Compute LiDAR measurement loss
        
        Args:
            coords: Spatiotemporal coordinates [x, y, t]
            u_los_true: True line-of-sight wind speed
            theta: LiDAR beam azimuth angle
            
        Returns:
            LiDAR loss value
        """
        outputs = self.model(coords)
        u = outputs[:, 0:1]
        v = outputs[:, 1:2]
        
        # Project to line-of-sight direction
        u_los_pred = u * tf.cos(theta) - v * tf.sin(theta)
        
        # MSE loss
        loss = tf.reduce_mean(tf.square(u_los_pred - u_los_true))
        
        return loss
    
    def loss_ns(self, coords: tf.Tensor) -> tf.Tensor:
        """
        Compute NS equation loss
        
        Args:
            coords: Collocation points [x, y, t]
            
        Returns:
            NS equation loss value
        """
        e_u, e_v, e_div = self.ns_residuals(coords)
        
        loss = (tf.reduce_mean(tf.square(e_u)) + 
                tf.reduce_mean(tf.square(e_v)) + 
                tf.reduce_mean(tf.square(e_div)))
        
        return loss
    
    def loss_adm(self, coords: tf.Tensor, turbine_positions: List[Tuple[float, float]],
                 u_in: float, C_T: float, gamma: float = 0.0) -> tf.Tensor:
        """
        Compute actuator disk model loss
        
        Args:
            coords: Collocation points near turbines [x, y, t]
            turbine_positions: List of (x, y) turbine positions
            u_in: Inflow velocity
            C_T: Thrust coefficient
            gamma: Yaw angle
            
        Returns:
            ADM loss value
        """
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        
        # Compute NS residuals
        e_u, e_v, e_div = self.ns_residuals(coords)
        
        # Add ADM force for each turbine
        f_u_total = tf.zeros_like(x)
        f_v_total = tf.zeros_like(x)
        
        for x_t, y_t in turbine_positions:
            f_u, f_v = self.compute_adm_force(x, y, x_t, y_t, u_in, C_T, gamma)
            f_u_total += f_u
            f_v_total += f_v
        
        # Modified residuals with ADM
        e_u_adm = e_u - f_u_total / self.rho
        e_v_adm = e_v - f_v_total / self.rho
        
        loss = (tf.reduce_mean(tf.square(e_u_adm)) + 
                tf.reduce_mean(tf.square(e_v_adm)) + 
                tf.reduce_mean(tf.square(e_div)))
        
        return loss
    
    def total_loss(self, coords_lidar: tf.Tensor, u_los_true: tf.Tensor, theta: float,
                   coords_ns: tf.Tensor, coords_adm: tf.Tensor,
                   turbine_positions: List[Tuple[float, float]],
                   u_in: float, C_T: float, gamma: float = 0.0) -> tf.Tensor:
        """
        Compute total loss function
        
        Args:
            coords_lidar: LiDAR measurement points
            u_los_true: True LiDAR measurements
            theta: LiDAR beam angle
            coords_ns: NS equation collocation points
            coords_adm: ADM collocation points
            turbine_positions: Turbine positions
            u_in: Inflow velocity
            C_T: Thrust coefficient
            gamma: Yaw angle
            
        Returns:
            Total loss value
        """
        L_lidar = self.loss_lidar(coords_lidar, u_los_true, theta)
        L_ns = self.loss_ns(coords_ns)
        L_adm = self.loss_adm(coords_adm, turbine_positions, u_in, C_T, gamma)
        
        return self.w1 * L_lidar + self.w2 * L_ns + self.w3 * L_adm
    
    @tf.function
    def train_step(self, coords_lidar, u_los_true, theta, 
                   coords_ns, coords_adm, turbine_positions, u_in, C_T, gamma):
        """
        Single training step
        """
        with tf.GradientTape() as tape:
            loss = self.total_loss(coords_lidar, u_los_true, theta,
                                   coords_ns, coords_adm, turbine_positions,
                                   u_in, C_T, gamma)
        
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        
        return loss
    
    def train(self, train_data: Dict, epochs: int = 10000, 
              verbose: int = 100) -> List[float]:
        """
        Train the PINN model
        
        Args:
            train_data: Dictionary containing training data
            epochs: Number of training epochs
            verbose: Print frequency
            
        Returns:
            List of loss values
        """
        losses = []
        
        for epoch in range(epochs):
            loss = self.train_step(**train_data)
            loss_value = float(loss)
            losses.append(loss_value)
            
            if verbose > 0 and (epoch + 1) % verbose == 0:
                print(f"Epoch {epoch+1}/{epochs}, Loss: {loss_value:.6e}")
        
        return losses
    
    def predict(self, coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict wind field at given coordinates
        
        Args:
            coords: Array of shape (N, 3) containing [x, y, t]
            
        Returns:
            Tuple of (u, v, p) predictions
        """
        coords_tf = tf.convert_to_tensor(coords, dtype=tf.float32)
        outputs = self.model(coords_tf)
        
        u = outputs[:, 0].numpy()
        v = outputs[:, 1].numpy()
        p = outputs[:, 2].numpy()
        
        return u, v, p


class CosineAnnealingScheduler(keras.optimizers.schedules.LearningRateSchedule):
    """
    Cosine annealing learning rate scheduler
    """
    
    def __init__(self, initial_lr: float, T_max: int, eta_min: float = 0.0):
        """
        Args:
            initial_lr: Initial learning rate
            T_max: Maximum number of iterations
            eta_min: Minimum learning rate
        """
        self.initial_lr = initial_lr
        self.T_max = T_max
        self.eta_min = eta_min
        
    def __call__(self, step: int) -> float:
        lr = self.eta_min + (self.initial_lr - self.eta_min) * \
             (1 + tf.cos(tf.constant(np.pi) * step / self.T_max)) / 2
        return lr


class DynamicWeightStrategy:
    """
    Dynamic weight adjustment for loss function terms
    """
    
    def __init__(self, initial_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 update_freq: int = 100, alpha: float = 0.9):
        """
        Args:
            initial_weights: Initial weights (w1, w2, w3)
            update_freq: Update frequency (epochs)
            alpha: Smoothing factor for gradient-based update
        """
        self.w1, self.w2, self.w3 = initial_weights
        self.update_freq = update_freq
        self.alpha = alpha
        self.prev_losses = {}
        
    def update_weights(self, epoch: int, L_lidar: float, L_ns: float, L_adm: float):
        """
        Update loss weights based on gradient information
        """
        if epoch % self.update_freq == 0 and epoch > 0:
            # Compute relative gradients
            if 'lidar' in self.prev_losses:
                grad_lidar = abs(L_lidar - self.prev_losses['lidar'])
                grad_ns = abs(L_ns - self.prev_losses['ns'])
                grad_adm = abs(L_adm - self.prev_losses['adm'])
                
                # Normalize and update weights
                total_grad = grad_lidar + grad_ns + grad_adm + 1e-8
                
                self.w1 = self.alpha * self.w1 + (1 - self.alpha) * (grad_lidar / total_grad)
                self.w2 = self.alpha * self.w2 + (1 - self.alpha) * (grad_ns / total_grad)
                self.w3 = self.alpha * self.w3 + (1 - self.alpha) * (grad_adm / total_grad)
            
            self.prev_losses['lidar'] = L_lidar
            self.prev_losses['ns'] = L_ns
            self.prev_losses['adm'] = L_adm
        
        return self.w1, self.w2, self.w3


class StepByStepTraining:
    """
    Step-by-step training strategy for time saving
    """
    
    def __init__(self, pinn: PINNWakePrediction, 
                 time_windows: List[Tuple[float, float]],
                 epochs_per_window: int = 5000):
        """
        Args:
            pinn: PINN model
            time_windows: List of (t_start, t_end) for each window
            epochs_per_window: Training epochs per time window
        """
        self.pinn = pinn
        self.time_windows = time_windows
        self.epochs_per_window = epochs_per_window
        
    def train_sequentially(self, train_data_func, verbose: int = 100):
        """
        Train the model step by step across time windows
        
        Args:
            train_data_func: Function that generates training data for a time window
            verbose: Print frequency
        """
        total_losses = []
        
        for i, (t_start, t_end) in enumerate(self.time_windows):
            print(f"\n=== Training Window {i+1}/{len(self.time_windows)}: t=[{t_start}, {t_end}] ===")
            
            # Generate training data for this time window
            train_data = train_data_func(t_start, t_end)
            
            # Train for this window
            losses = self.pinn.train(train_data, epochs=self.epochs_per_window, verbose=verbose)
            total_losses.extend(losses)
            
            print(f"Window {i+1} completed. Final loss: {losses[-1]:.6e}")
        
        return total_losses


def generate_synthetic_lidar_data(n_points: int = 1000, 
                                   wind_speed: float = 10.0,
                                   turbulence_intensity: float = 0.06) -> Dict:
    """
    Generate synthetic LiDAR measurement data for testing
    
    Args:
        n_points: Number of measurement points
        wind_speed: Mean wind speed
        turbulence_intensity: Turbulence intensity
        
    Returns:
        Dictionary with synthetic data
    """
    np.random.seed(42)
    
    # Generate random spatiotemporal coordinates
    x = np.random.uniform(0, 2610, n_points)
    y = np.random.uniform(0, 1100, n_points)
    t = np.random.uniform(401, 700, n_points)
    
    coords = np.column_stack([x, y, t])
    
    # Generate synthetic wind speed with wake deficit
    u = wind_speed * np.ones(n_points)
    v = np.zeros(n_points)
    
    # Add wake effect (simplified)
    for i in range(n_points):
        # Check if point is in wake region
        if 100 < x[i] < 2000:
            wake_deficit = 0.3 * wind_speed * np.exp(-(x[i] - 500)**2 / 50000)
            u[i] -= wake_deficit * np.exp(-(y[i] - 550)**2 / 10000)
    
    # Add turbulence
    u += turbulence_intensity * wind_speed * np.random.randn(n_points)
    v += turbulence_intensity * wind_speed * 0.5 * np.random.randn(n_points)
    
    # LiDAR beam angle
    theta = np.random.uniform(0, np.pi/4, n_points)
    
    # Line-of-sight wind speed
    u_los = u * np.cos(theta) - v * np.sin(theta)
    
    return {
        'coords': coords.astype(np.float32),
        'u_los': u_los.reshape(-1, 1).astype(np.float32),
        'theta': theta.astype(np.float32),
        'u_true': u,
        'v_true': v
    }


def visualize_results(pinn: PINNWakePrediction, 
                      x_range: Tuple[float, float] = (0, 2610),
                      y_range: Tuple[float, float] = (0, 1100),
                      t_eval: float = 500,
                      resolution: int = 50):
    """
    Visualize predicted wake field
    
    Args:
        pinn: Trained PINN model
        x_range, y_range: Spatial domain
        t_eval: Time for evaluation
        resolution: Grid resolution
    """
    # Create evaluation grid
    x = np.linspace(x_range[0], x_range[1], resolution)
    y = np.linspace(y_range[0], y_range[1], resolution)
    X, Y = np.meshgrid(x, y)
    
    coords = np.column_stack([
        X.flatten(),
        Y.flatten(),
        np.full(X.size, t_eval)
    ])
    
    # Predict
    u, v, p = pinn.predict(coords)
    
    U = u.reshape(resolution, resolution)
    V = v.reshape(resolution, resolution)
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Velocity magnitude
    speed = np.sqrt(U**2 + V**2)
    im1 = axes[0].contourf(X, Y, speed, levels=20, cmap='viridis')
    axes[0].set_xlabel('x (m)')
    axes[0].set_ylabel('y (m)')
    axes[0].set_title(f'Wind Speed Magnitude at t={t_eval}s')
    plt.colorbar(im1, ax=axes[0], label='Speed (m/s)')
    
    # Streamlines
    axes[1].streamplot(x, y, U, V, density=1.5, color=speed, cmap='viridis')
    axes[1].set_xlabel('x (m)')
    axes[1].set_ylabel('y (m)')
    axes[1].set_title('Velocity Streamlines')
    
    plt.tight_layout()
    plt.savefig('wake_field_prediction.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("Visualization saved to 'wake_field_prediction.png'")


# Main execution
if __name__ == "__main__":
    print("=" * 60)
    print("PINN Framework for Wind Farm Wake Field Prediction")
    print("Based on: Song et al. (2025)")
    print("=" * 60)
    
    # Initialize PINN
    print("\n[1] Building PINN architecture...")
    pinn = PINNWakePrediction(
        hidden_layers=5,
        neurons_per_layer=90,
        learning_rate=0.001,
        activation='tanh'
    )
    pinn.build_network()
    print(f"Network architecture: {pinn.model.summary()}")
    
    # Generate synthetic data
    print("\n[2] Generating synthetic LiDAR data...")
    data = generate_synthetic_lidar_data(n_points=500)
    print(f"Generated {len(data['coords'])} measurement points")
    
    # Turbine positions (6 NREL 5MW turbines)
    D = 126.4  # Rotor diameter
    turbine_positions = [
        (5*D, 1.5*D),   # Turbine 1
        (5*D, 4.5*D),   # Turbine 2
        (10*D, 1.5*D),  # Turbine 3
        (10*D, 4.5*D),  # Turbine 4
        (15*D, 1.5*D),  # Turbine 5
        (15*D, 4.5*D),  # Turbine 6
    ]
    
    # Prepare training data
    print("\n[3] Preparing training data...")
    train_data = {
        'coords_lidar': tf.convert_to_tensor(data['coords'], dtype=tf.float32),
        'u_los_true': tf.convert_to_tensor(data['u_los'], dtype=tf.float32),
        'theta': 0.3,  # Average beam angle
        'coords_ns': tf.convert_to_tensor(data['coords'][:200], dtype=tf.float32),
        'coords_adm': tf.convert_to_tensor(data['coords'][:100], dtype=tf.float32),
        'turbine_positions': turbine_positions,
        'u_in': 10.0,
        'C_T': 0.8,
        'gamma': 0.0
    }
    
    # Train with cosine annealing
    print("\n[4] Training with cosine annealing scheduler...")
    T_max = 5000
    lr_schedule = CosineAnnealingScheduler(
        initial_lr=0.001,
        T_max=T_max,
        eta_min=1e-6
    )
    pinn.optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)
    
    losses = pinn.train(train_data, epochs=1000, verbose=100)
    
    # Visualize results
    print("\n[5] Visualizing wake field prediction...")
    visualize_results(pinn, t_eval=500, resolution=30)
    
    print("\n" + "=" * 60)
    print("Training completed successfully!")
    print("=" * 60)
