import config
import numpy as np
import pyglet

from gym_duckietown.envs import DuckietownEnv
from pyglet.window import key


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

current_image = environment.reset()
environment.render()

key_handler = key.KeyStateHandler()
environment.unwrapped.window.push_handlers(key_handler)

images = []
actions = []
rewards = []
next_images = []
dones = []

recorded_steps = 0


def update(dt):
    global current_image, recorded_steps

    throttle = 0.0
    steering = 0.0

    if key_handler[key.UP]:
        throttle = 0.44
    if key_handler[key.DOWN]:
        throttle = -0.44
    if key_handler[key.LEFT]:
        steering = 1.0
    if key_handler[key.RIGHT]:
        steering = -1.0

    current_action = [throttle, steering]

    next_image, reward, done, info = environment.step(current_action)

    images.append(current_image.copy())
    actions.append(current_action.copy())
    rewards.append(reward)
    next_images.append(next_image.copy())
    dones.append(done)

    recorded_steps += 1

    print(recorded_steps, current_action, reward)

    if done:
        current_image = environment.reset()
    else:
        current_image = next_image

    environment.render()

    if recorded_steps >= config.data_collection_steps:
        pyglet.app.exit()


pyglet.clock.schedule_interval(
    update,
    1.0 / environment.unwrapped.frame_rate,
)

pyglet.app.run()

images = np.array(images)
actions = np.array(actions)
rewards = np.array(rewards)
next_images = np.array(next_images)
dones = np.array(dones)

print("images:", images.shape)
print("actions:", actions.shape)

