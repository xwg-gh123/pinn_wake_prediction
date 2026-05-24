"""
Enhanced PINN with Performance Improvement Strategies
Implements: Cosine Annealing, Dynamic Weight, Step-by-Step Training
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict, Optional
import json
from datetime import datetime


class EnhancedPINN:
    """
    Enhanced PINN with three performance improvement strategies:
    1. Cosine Annealing Algorithm
    2. Dynamic Weight of Loss Function
    3. Step-by-Step Training Strategy
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize Enhanced PINN
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or self.default_config()
        
        # Network parameters
        self.hidden_layers = self.config['network']['hidden_layers']
        self.neurons_per_layer = self.config['network']['neurons_per_layer']
        self.activation = self.config['network']['activation']
        
        # Physical constants
        self.rho = self.config['physics']['rho']  # Air density
        self.nu = self.config['physics']['nu']    # Kinematic viscosity
        
        # Loss weights
        self.w1 = self.config['loss']['w1']
        self.w2 = self.config['loss']['w2']
        self.w3 = self.config['loss']['w3']
        
        # Build network
        self.model = self._build_network()
        self.optimizer = None
        
        # Training history
        self.history = {
            'loss': [],
            'loss_lidar': [],
            'loss_ns': [],
            'loss_adm': [],
            'lr': [],
            'weights': []
        }
        
    @staticmethod
    def default_config() -> Dict:
        """Default configuration"""
        return {
            'network': {
                'hidden_layers': 5,
                'neurons_per_layer': 90,
                'activation': 'tanh'
            },
            'physics': {
                'rho': 1.225,      # kg/m³
                'nu': 1.5e-5       # m²/s
            },
            'loss': {
                'w1': 1.0,
                'w2': 1.0,
                'w3': 1.0
            },
            'training': {
                'initial_lr': 0.001,
                'epochs': 10000,
                'batch_size': None
            }
        }
    
    def _build_network(self) -> keras.Model:
        """Build neural network architecture"""
        inputs = keras.Input(shape=(3,), name='coords')
        
        x = inputs
        for i in range(self.hidden_layers):
            x = layers.Dense(
                self.neurons_per_layer,
                activation=self.activation,
                kernel_initializer='glorot_normal',
                name=f'dense_{i+1}'
            )(x)
        
        # Output: u, v, p
        outputs = layers.Dense(3, activation=None, name='output')(x)
        
        return keras.Model(inputs=inputs, outputs=outputs)
    
    def compute_ns_residuals(self, coords: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Compute Navier-Stokes equation residuals using automatic differentiation
        
        Args:
            coords: Input coordinates [x, y, t]
            
        Returns:
            Tuple of (e_u, e_v, e_div) residuals
        """
        with tf.GradientTape(persistent=True) as tape2:
            tape2.watch(coords)
            
            with tf.GradientTape(persistent=True) as tape1:
                tape1.watch(coords)
                outputs = self.model(coords)
                u = outputs[:, 0:1]
                v = outputs[:, 1:2]
                p = outputs[:, 2:3]
            
            # First-order derivatives
            grad_u = tape1.gradient(u, coords)
            grad_v = tape1.gradient(v, coords)
            grad_p = tape1.gradient(p, coords)
            
            u_x = grad_u[:, 0:1]
            u_y = grad_u[:, 1:2]
            u_t = grad_u[:, 2:3]
            
            v_x = grad_v[:, 0:1]
            v_y = grad_v[:, 1:2]
            v_t = grad_v[:, 2:3]
            
            p_x = grad_p[:, 0:1]
            p_y = grad_p[:, 1:2]
        
        # Second-order derivatives
        grad_u_x = tape2.gradient(u_x, coords)
        grad_u_y = tape2.gradient(u_y, coords)
        grad_v_x = tape2.gradient(v_x, coords)
        grad_v_y = tape2.gradient(v_y, coords)
        
        u_xx = grad_u_x[:, 0:1]
        u_yy = grad_u_y[:, 1:2]
        v_xx = grad_v_x[:, 0:1]
        v_yy = grad_v_y[:, 1:2]
        
        del tape1, tape2
        
        # NS equation residuals
        # e_u = ∂u/∂t + u·∂u/∂x + v·∂u/∂y + (1/ρ)·∂p/∂x - ν·∇²u
        e_u = (u_t + u * u_x + v * u_y + 
               (1.0 / self.rho) * p_x - 
               self.nu * (u_xx + u_yy))
        
        # e_v = ∂v/∂t + u·∂v/∂x + v·∂v/∂y + (1/ρ)·∂p/∂y - ν·∇²v
        e_v = (v_t + u * v_x + v * v_y + 
               (1.0 / self.rho) * p_y - 
               self.nu * (v_xx + v_yy))
        
        # Continuity: ∂u/∂x + ∂v/∂y = 0
        e_div = u_x + v_y
        
        return e_u, e_v, e_div
    
    def compute_lidar_loss(self, coords: tf.Tensor, u_los_true: tf.Tensor, 
                           theta: float) -> tf.Tensor:
        """
        Compute LiDAR measurement loss
        
        Args:
            coords: Measurement point coordinates
            u_los_true: True line-of-sight wind speed
            theta: LiDAR beam azimuth angle
            
        Returns:
            LiDAR loss
        """
        outputs = self.model(coords)
        u = outputs[:, 0:1]
        v = outputs[:, 1:2]
        
        # Project to line-of-sight: u_los = u·cos(θ) - v·sin(θ)
        u_los_pred = u * tf.cos(theta) - v * tf.sin(theta)
        
        # Mean squared error
        loss = tf.reduce_mean(tf.square(u_los_pred - u_los_true))
        
        return loss
    
    def compute_ns_loss(self, coords: tf.Tensor) -> tf.Tensor:
        """
        Compute NS equation loss
        
        Args:
            coords: Collocation points
            
        Returns:
            NS loss
        """
        e_u, e_v, e_div = self.compute_ns_residuals(coords)
        
        loss = (tf.reduce_mean(tf.square(e_u)) + 
                tf.reduce_mean(tf.square(e_v)) + 
                tf.reduce_mean(tf.square(e_div)))
        
        return loss
    
    def compute_adm_loss(self, coords: tf.Tensor, 
                         turbine_params: List[Dict]) -> tf.Tensor:
        """
        Compute Actuator Disk Model loss
        
        Args:
            coords: Collocation points near turbines
            turbine_params: List of turbine parameters
            
        Returns:
            ADM loss
        """
        e_u, e_v, e_div = self.compute_ns_residuals(coords)
        
        x = coords[:, 0:1]
        y = coords[:, 1:2]
        
        # Sum forces from all turbines
        f_u_total = tf.zeros_like(x)
        f_v_total = tf.zeros_like(x)
        
        for params in turbine_params:
            f_u, f_v = self._compute_turbine_force(
                x, y,
                params['x_pos'], params['y_pos'],
                params['u_in'], params['C_T'], params['gamma']
            )
            f_u_total += f_u
            f_v_total += f_v
        
        # Modified residuals
        e_u_adm = e_u - f_u_total / self.rho
        e_v_adm = e_v - f_v_total / self.rho
        
        loss = (tf.reduce_mean(tf.square(e_u_adm)) + 
                tf.reduce_mean(tf.square(e_v_adm)) + 
                tf.reduce_mean(tf.square(e_div)))
        
        return loss
    
    def _compute_turbine_force(self, x: tf.Tensor, y: tf.Tensor,
                                x_t: float, y_t: float,
                                u_in: float, C_T: float, 
                                gamma: float) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Compute volumetric force from actuator disk
        
        Args:
            x, y: Coordinate tensors
            x_t, y_t: Turbine position
            u_in: Inflow velocity
            C_T: Thrust coefficient
            gamma: Yaw angle
            
        Returns:
            Force components (f_u, f_v)
        """
        epsilon = 5.0   # Gaussian smoothing parameter
        delta_x = 10.0  # Disk thickness
        
        # Distance from turbine
        r_sq = tf.square(x - x_t) + tf.square(y - y_t)
        
        # Volumetric force with Gaussian kernel
        f = (-C_T * self.rho * tf.square(u_in * tf.cos(gamma)) / 
             (2.0 * epsilon**2 * np.pi * delta_x) * 
             tf.exp(-r_sq / epsilon**2))
        
        # Project to x and y directions
        f_u = f * tf.cos(gamma)
        f_v = f * tf.sin(gamma)
        
        return f_u, f_v
    
    def total_loss(self, data: Dict) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]:
        """
        Compute total loss
        
        Args:
            data: Training data dictionary
            
        Returns:
            Tuple of (total_loss, L_lidar, L_ns, L_adm)
        """
        L_lidar = self.compute_lidar_loss(
            data['coords_lidar'], 
            data['u_los_true'], 
            data['theta']
        )
        
        L_ns = self.compute_ns_loss(data['coords_ns'])
        
        L_adm = self.compute_adm_loss(
            data['coords_adm'], 
            data['turbine_params']
        )
        
        total = self.w1 * L_lidar + self.w2 * L_ns + self.w3 * L_adm
        
        return total, L_lidar, L_ns, L_adm


class CosineAnnealingScheduler(tf.keras.optimizers.schedules.LearningRateSchedule):
    """
    Cosine Annealing Learning Rate Scheduler
    
    lr(t) = η_min + (η_max - η_min) · (1 + cos(πt/T_max)) / 2
    
    where:
        η_max: initial learning rate
        η_min: minimum learning rate
        T_max: maximum iterations
    """
    
    def __init__(self, initial_lr: float, T_max: int, 
                 eta_min: float = 1e-6, warmup_epochs: int = 0):
        """
        Args:
            initial_lr: Initial (maximum) learning rate
            T_max: Maximum number of iterations for one cycle
            eta_min: Minimum learning rate
            warmup_epochs: Number of warmup epochs
        """
        super().__init__()
        self.initial_lr = initial_lr
        self.T_max = T_max
        self.eta_min = eta_min
        self.warmup_epochs = warmup_epochs
        
    def __call__(self, step: int) -> tf.Tensor:
        step = tf.cast(step, tf.float32)
        
        # Warmup phase
        if self.warmup_epochs > 0:
            warmup_steps = tf.cast(self.warmup_epochs, tf.float32)
            warmup_lr = self.initial_lr * step / warmup_steps
            is_warmup = step < warmup_steps
            
            # Cosine annealing after warmup
            T_max = tf.cast(self.T_max, tf.float32)
            cosine_lr = self.eta_min + (self.initial_lr - self.eta_min) * \
                       (1.0 + tf.cos(np.pi * step / T_max)) / 2.0
            
            return tf.where(is_warmup, warmup_lr, cosine_lr)
        else:
            T_max = tf.cast(self.T_max, tf.float32)
            return self.eta_min + (self.initial_lr - self.eta_min) * \
                   (1.0 + tf.cos(np.pi * step / T_max)) / 2.0
    
    def get_config(self) -> Dict:
        return {
            'initial_lr': self.initial_lr,
            'T_max': self.T_max,
            'eta_min': self.eta_min,
            'warmup_epochs': self.warmup_epochs
        }


class DynamicWeightAdjuster:
    """
    Dynamic Weight Adjustment Strategy for Loss Function
    
    Adjusts weights based on the relative magnitudes of loss gradients
    to balance the contribution of each loss term.
    """
    
    def __init__(self, initial_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                 update_freq: int = 100, alpha: float = 0.9,
                 method: str = 'gradient'):
        """
        Args:
            initial_weights: Initial (w1, w2, w3)
            update_freq: Update frequency in epochs
            alpha: Smoothing factor (0-1)
            method: 'gradient' or 'magnitude'
        """
        self.w1, self.w2, self.w3 = initial_weights
        self.update_freq = update_freq
        self.alpha = alpha
        self.method = method
        
        self.prev_losses = None
        self.prev_grads = None
        
    def update(self, epoch: int, L_lidar: float, L_ns: float, L_adm: float) -> Tuple[float, float, float]:
        """
        Update weights based on current losses
        
        Args:
            epoch: Current epoch
            L_lidar, L_ns, L_adm: Current loss values
            
        Returns:
            Updated (w1, w2, w3)
        """
        if epoch % self.update_freq != 0 or epoch == 0:
            return self.w1, self.w2, self.w3
        
        current_losses = np.array([L_lidar, L_ns, L_adm])
        
        if self.prev_losses is not None:
            if self.method == 'gradient':
                # Gradient-based: weight inversely proportional to gradient magnitude
                grads = np.abs(current_losses - self.prev_losses)
                
                if self.prev_grads is not None:
                    grads = self.alpha * self.prev_grads + (1 - self.alpha) * grads
                
                self.prev_grads = grads
                
                # Normalize gradients
                total_grad = np.sum(grads) + 1e-8
                new_weights = grads / total_grad
                
            elif self.method == 'magnitude':
                # Magnitude-based: weight inversely proportional to loss magnitude
                total_loss = np.sum(current_losses) + 1e-8
                new_weights = current_losses / total_loss
            
            else:
                new_weights = np.array([self.w1, self.w2, self.w3])
            
            # Apply smoothing
            self.w1 = self.alpha * self.w1 + (1 - self.alpha) * new_weights[0]
            self.w2 = self.alpha * self.w2 + (1 - self.alpha) * new_weights[1]
            self.w3 = self.alpha * self.w3 + (1 - self.alpha) * new_weights[2]
        
        self.prev_losses = current_losses.copy()
        
        return self.w1, self.w2, self.w3


class StepByStepTrainer:
    """
    Step-by-Step Training Strategy
    
    Trains the model in sequential time windows to reduce total training time
    while maintaining prediction accuracy.
    """
    
    def __init__(self, pinn: EnhancedPINN, 
                 time_windows: List[Tuple[float, float]],
                 epochs_per_window: int = 2000,
                 transfer_learning: bool = True):
        """
        Args:
            pinn: Enhanced PINN model
            time_windows: List of (t_start, t_end) for each window
            epochs_per_window: Training epochs per window
            transfer_learning: Whether to use transfer learning between windows
        """
        self.pinn = pinn
        self.time_windows = time_windows
        self.epochs_per_window = epochs_per_window
        self.transfer_learning = transfer_learning
        
        self.window_histories = []
        
    def train(self, data_generator, verbose: int = 100) -> Dict:
        """
        Execute step-by-step training
        
        Args:
            data_generator: Function to generate training data for each window
                           Signature: data_generator(t_start, t_end) -> Dict
            verbose: Print frequency
            
        Returns:
            Training history
        """
        total_start_time = time.time()
        
        for i, (t_start, t_end) in enumerate(self.time_windows):
            print(f"\n{'='*60}")
            print(f"Window {i+1}/{len(self.time_windows)}: t = [{t_start:.1f}, {t_end:.1f}] s")
            print(f"{'='*60}")
            
            # Generate data for this window
            window_data = data_generator(t_start, t_end)
            
            # Train for this window
            window_history = self._train_window(
                window_data, 
                window_idx=i,
                verbose=verbose
            )
            
            self.window_histories.append(window_history)
            
            print(f"Window {i+1} completed. Final loss: {window_history['loss'][-1]:.6e}")
        
        total_time = time.time() - total_start_time
        
        # Aggregate history
        combined_history = self._combine_histories()
        combined_history['total_time'] = total_time
        
        print(f"\n{'='*60}")
        print(f"Training completed in {total_time:.1f} seconds")
        print(f"{'='*60}")
        
        return combined_history
    
    def _train_window(self, data: Dict, window_idx: int, verbose: int) -> Dict:
        """Train for a single time window"""
        history = {'loss': [], 'loss_lidar': [], 'loss_ns': [], 'loss_adm': []}
        
        @tf.function
        def train_step():
            with tf.GradientTape() as tape:
                total, L_lidar, L_ns, L_adm = self.pinn.total_loss(data)
            
            grads = tape.gradient(total, self.pinn.model.trainable_variables)
            self.pinn.optimizer.apply_gradients(
                zip(grads, self.pinn.model.trainable_variables)
            )
            
            return total, L_lidar, L_ns, L_adm
        
        for epoch in range(self.epochs_per_window):
            total, L_lidar, L_ns, L_adm = train_step()
            
            history['loss'].append(float(total))
            history['loss_lidar'].append(float(L_lidar))
            history['loss_ns'].append(float(L_ns))
            history['loss_adm'].append(float(L_adm))
            
            if verbose > 0 and (epoch + 1) % verbose == 0:
                print(f"  Epoch {epoch+1}/{self.epochs_per_window}, "
                      f"Loss: {float(total):.6e}")
        
        return history
    
    def _combine_histories(self) -> Dict:
        """Combine histories from all windows"""
        combined = {
            'loss': [],
            'loss_lidar': [],
            'loss_ns': [],
            'loss_adm': [],
            'window_epochs': []
        }
        
        for i, wh in enumerate(self.window_histories):
            combined['loss'].extend(wh['loss'])
            combined['loss_lidar'].extend(wh['loss_lidar'])
            combined['loss_ns'].extend(wh['loss_ns'])
            combined['loss_adm'].extend(wh['loss_adm'])
            combined['window_epochs'].append(len(wh['loss']))
        
        return combined


def create_training_data(t_start: float, t_end: float, 
                         n_lidar: int = 500,
                         n_collocation: int = 1000,
                         wind_speed: float = 10.0,
                         turbulence_intensity: float = 0.06) -> Dict:
    """
    Generate training data for a time window
    
    Args:
        t_start, t_end: Time window
        n_lidar: Number of LiDAR measurement points
        n_collocation: Number of collocation points
        wind_speed: Mean wind speed
        turbulence_intensity: Turbulence intensity
        
    Returns:
        Training data dictionary
    """
    np.random.seed(int(t_start * 100) % 2**31)
    
    # Domain: 2610m × 1100m (from paper)
    x_domain = (0, 2610)
    y_domain = (0, 1100)
    
    # LiDAR measurement points
    x_lidar = np.random.uniform(x_domain[0], x_domain[1], n_lidar)
    y_lidar = np.random.uniform(y_domain[0], y_domain[1], n_lidar)
    t_lidar = np.random.uniform(t_start, t_end, n_lidar)
    
    coords_lidar = np.column_stack([x_lidar, y_lidar, t_lidar]).astype(np.float32)
    
    # Generate synthetic wind field with wake effect
    u = wind_speed * np.ones(n_lidar)
    v = np.zeros(n_lidar)
    
    D = 126.4  # Rotor diameter
    turbine_x = [5*D, 5*D, 10*D, 10*D, 15*D, 15*D]
    turbine_y = [1.5*D, 4.5*D, 1.5*D, 4.5*D, 1.5*D, 4.5*D]
    
    for i in range(n_lidar):
        for tx, ty in zip(turbine_x, turbine_y):
            if x_lidar[i] > tx:
                # Wake deficit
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
    theta = 0.3  # LiDAR beam angle
    u_los = (u * np.cos(theta) - v * np.sin(theta)).reshape(-1, 1).astype(np.float32)
    
    # Collocation points for NS equations
    x_ns = np.random.uniform(x_domain[0], x_domain[1], n_collocation)
    y_ns = np.random.uniform(y_domain[0], y_domain[1], n_collocation)
    t_ns = np.random.uniform(t_start, t_end, n_collocation)
    coords_ns = np.column_stack([x_ns, y_ns, t_ns]).astype(np.float32)
    
    # Collocation points for ADM (near turbines)
    n_adm = 200
    coords_adm_list = []
    for tx, ty in zip(turbine_x, turbine_y):
        x_adm = np.random.uniform(tx - D, tx + D, n_adm // len(turbine_x))
        y_adm = np.random.uniform(ty - D, ty + D, n_adm // len(turbine_x))
        t_adm = np.random.uniform(t_start, t_end, n_adm // len(turbine_x))
        coords_adm_list.append(np.column_stack([x_adm, y_adm, t_adm]))
    
    coords_adm = np.vstack(coords_adm_list).astype(np.float32)
    
    # Turbine parameters
    turbine_params = [
        {'x_pos': tx, 'y_pos': ty, 'u_in': wind_speed, 'C_T': 0.8, 'gamma': 0.0}
        for tx, ty in zip(turbine_x, turbine_y)
    ]
    
    return {
        'coords_lidar': tf.convert_to_tensor(coords_lidar),
        'u_los_true': tf.convert_to_tensor(u_los),
        'theta': theta,
        'coords_ns': tf.convert_to_tensor(coords_ns),
        'coords_adm': tf.convert_to_tensor(coords_adm),
        'turbine_params': turbine_params
    }


def run_comparison_study():
    """
    Run comparison study between different strategies
    """
    print("="*70)
    print("PINN Performance Improvement Strategies Comparison")
    print("Based on: Song et al. (2025)")
    print("="*70)
    
    results = {}
    
    # Configuration
    config = EnhancedPINN.default_config()
    config['training']['epochs'] = 2000
    
    # Test 1: Baseline PINN (no improvement strategies)
    print("\n" + "="*70)
    print("Test 1: Baseline PINN (Fixed LR, Fixed Weights)")
    print("="*70)
    
    pinn_baseline = EnhancedPINN(config)
    pinn_baseline.optimizer = keras.optimizers.Adam(learning_rate=0.001)
    
    data = create_training_data(401, 700, n_lidar=300, n_collocation=500)
    
    @tf.function
    def train_step_baseline():
        with tf.GradientTape() as tape:
            total, _, _, _ = pinn_baseline.total_loss(data)
        grads = tape.gradient(total, pinn_baseline.model.trainable_variables)
        pinn_baseline.optimizer.apply_gradients(
            zip(grads, pinn_baseline.model.trainable_variables)
        )
        return total
    
    baseline_losses = []
    start_time = time.time()
    for epoch in range(2000):
        loss = train_step_baseline()
        baseline_losses.append(float(loss))
        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch+1}, Loss: {float(loss):.6e}")
    
    baseline_time = time.time() - start_time
    results['baseline'] = {
        'final_loss': baseline_losses[-1],
        'training_time': baseline_time,
        'losses': baseline_losses
    }
    print(f"Training time: {baseline_time:.1f}s")
    
    # Test 2: PINN with Cosine Annealing
    print("\n" + "="*70)
    print("Test 2: PINN with Cosine Annealing")
    print("="*70)
    
    pinn_cosine = EnhancedPINN(config)
    lr_schedule = CosineAnnealingScheduler(
        initial_lr=0.001,
        T_max=2000,
        eta_min=1e-6
    )
    pinn_cosine.optimizer = keras.optimizers.Adam(learning_rate=lr_schedule)
    
    @tf.function
    def train_step_cosine():
        with tf.GradientTape() as tape:
            total, _, _, _ = pinn_cosine.total_loss(data)
        grads = tape.gradient(total, pinn_cosine.model.trainable_variables)
        pinn_cosine.optimizer.apply_gradients(
            zip(grads, pinn_cosine.model.trainable_variables)
        )
        return total
    
    cosine_losses = []
    start_time = time.time()
    for epoch in range(2000):
        loss = train_step_cosine()
        cosine_losses.append(float(loss))
        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch+1}, Loss: {float(loss):.6e}")
    
    cosine_time = time.time() - start_time
    results['cosine_annealing'] = {
        'final_loss': cosine_losses[-1],
        'training_time': cosine_time,
        'losses': cosine_losses
    }
    print(f"Training time: {cosine_time:.1f}s")
    
    # Test 3: PINN with Dynamic Weights
    print("\n" + "="*70)
    print("Test 3: PINN with Dynamic Weight Adjustment")
    print("="*70)
    
    pinn_dynamic = EnhancedPINN(config)
    pinn_dynamic.optimizer = keras.optimizers.Adam(learning_rate=0.001)
    weight_adjuster = DynamicWeightAdjuster(
        initial_weights=(1.0, 1.0, 1.0),
        update_freq=100,
        alpha=0.9,
        method='gradient'
    )
    
    @tf.function
    def train_step_dynamic():
        with tf.GradientTape() as tape:
            total, L_lidar, L_ns, L_adm = pinn_dynamic.total_loss(data)
        grads = tape.gradient(total, pinn_dynamic.model.trainable_variables)
        pinn_dynamic.optimizer.apply_gradients(
            zip(grads, pinn_dynamic.model.trainable_variables)
        )
        return total, L_lidar, L_ns, L_adm
    
    dynamic_losses = []
    start_time = time.time()
    for epoch in range(2000):
        total, L_lidar, L_ns, L_adm = train_step_dynamic()
        dynamic_losses.append(float(total))
        
        # Update weights
        w1, w2, w3 = weight_adjuster.update(
            epoch, float(L_lidar), float(L_ns), float(L_adm)
        )
        pinn_dynamic.w1, pinn_dynamic.w2, pinn_dynamic.w3 = w1, w2, w3
        
        if (epoch + 1) % 500 == 0:
            print(f"Epoch {epoch+1}, Loss: {float(total):.6e}, "
                  f"Weights: ({w1:.3f}, {w2:.3f}, {w3:.3f})")
    
    dynamic_time = time.time() - start_time
    results['dynamic_weight'] = {
        'final_loss': dynamic_losses[-1],
        'training_time': dynamic_time,
        'losses': dynamic_losses
    }
    print(f"Training time: {dynamic_time:.1f}s")
    
    # Test 4: Step-by-Step Training
    print("\n" + "="*70)
    print("Test 4: Step-by-Step Training Strategy")
    print("="*70)
    
    pinn_step = EnhancedPINN(config)
    pinn_step.optimizer = keras.optimizers.Adam(learning_rate=0.001)
    
    time_windows = [(401, 500), (500, 600), (600, 700)]
    
    trainer = StepByStepTrainer(
        pinn_step,
        time_windows=time_windows,
        epochs_per_window=700  # Total: 2100 epochs
    )
    
    start_time = time.time()
    step_history = trainer.train(create_training_data, verbose=200)
    step_time = time.time() - start_time
    
    results['step_by_step'] = {
        'final_loss': step_history['loss'][-1],
        'training_time': step_time,
        'losses': step_history['loss']
    }
    print(f"Training time: {step_time:.1f}s")
    
    # Summary
    print("\n" + "="*70)
    print("RESULTS SUMMARY")
    print("="*70)
    print(f"\n{'Strategy':<25} {'Final Loss':<15} {'Time (s)':<12} {'Improvement'}")
    print("-"*70)
    
    baseline_loss = results['baseline']['final_loss']
    baseline_time = results['baseline']['training_time']
    
    for name, res in results.items():
        loss_improve = (baseline_loss - res['final_loss']) / baseline_loss * 100
        time_improve = (baseline_time - res['training_time']) / baseline_time * 100
        
        print(f"{name:<25} {res['final_loss']:<15.6e} {res['training_time']:<12.1f} "
              f"Loss: {loss_improve:+.1f}%, Time: {time_improve:+.1f}%")
    
    # Plot comparison
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    for name, res in results.items():
        plt.plot(res['losses'], label=name.replace('_', ' ').title())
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
    ax1.set_xticklabels([n.replace('_', '\n') for n in names], fontsize=8)
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.title('Performance Comparison')
    
    plt.tight_layout()
    plt.savefig('strategy_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\nComparison plot saved to 'strategy_comparison.png'")
    
    return results


if __name__ == "__main__":
    results = run_comparison_study()
