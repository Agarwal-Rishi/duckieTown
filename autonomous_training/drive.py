import config
import numpy as np
import pyglet
import torch
from gym_duckietown.envs import DuckietownEnv
from train import Actor
import train

def convert_images(image):
    image_tensor = torch.tensor(image, dtype=torch.float32)

    image_tensor = image_tensor.permute(2, 0, 1)
    image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor / 255.0
    image_tensor = (image_tensor - 0.5) / 0.5

    return image_tensor



environment = DuckietownEnv(
    map_name=config.map_name,
    seed=config.seed,
    max_steps=config.max_steps,
    camera_width=config.camera_width,
    camera_height=config.camera_height,
    domain_rand=config.domain_randomization,
    camera_rand=config.camera_randomization,
    dynamics_rand=config.dynamics_randomization,
    distortion=config.distortion,
)

actor = Actor()

actor.load_state_dict(torch.load(config.model_path, map_location = "cpu"))

actor.eval()

state = environment.reset()
environment.render()

def update_environment(dt):
    global state

    image_tensor = convert_images(state)
    with torch.no_grad():
        predicted_action = actor(image_tensor)
    action = predicted_action.squeeze(0).cpu().numpy()
    next_state, reward, done, info = environment.step(action)
    environment.render()

    if done:
        state = environment.reset()
        environment.render()
    else:
        state = next_state

pyglet.clock.schedule_interval(update_environment, 1.0 / environment.unwrapped.frame_rate)

try:
    pyglet.app.run()
finally:
    environment.close()