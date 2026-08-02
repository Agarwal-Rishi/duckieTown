from pathlib import Path

# simulator
map_name = "loop_empty"
seed = 123
max_steps = 500
data_collection_steps = 5000
camera_width = 160
camera_height = 120

# randomization
domain_randomization = False
camera_randomization = False
dynamics_randomization = False
distortion = False

# expert driver
expert_speed = 0.3
steering_position_gain = 10.0
steering_angle_gain = 1.0

# training
training_episodes = 20
steps_per_episode = 500
epochs = 20
batch_size = 32
learning_rate = 0.0003

# saved model
project_dir = Path(__file__).resolve().parent
model_path = project_dir / "models" / "driver.pt"

# autonomous driving
drive_episodes = 3
render = True

#data splits
train_split = 0.75
val_split = 0.15
test_split = 0.10

# important hyperparameters
gamma = 0.99
tau = 0.005