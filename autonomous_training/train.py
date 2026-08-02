import config
import numpy as np
import pyglet
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
import torch.optim as optim
from gym_duckietown.envs import DuckietownEnv
from pyglet.window import key
import copy


class Actor(nn.Module):
    def __init__(self):
        super(Actor, self).__init__()

        self.fc = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),

            nn.Flatten(),
            nn.Linear(128 * 30 * 40, 2),
            nn.Tanh(),
        )

    def forward(self, x):
        return self.fc(x)


if __name__ == "__main__":
    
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

        next_image, reward, done, info = environment.step(
            current_action
        )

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

    data_size = len(images)

    train_end = int(data_size * config.train_split)
    val_end = train_end + int(data_size * config.val_split)
    test_end = val_end + int(data_size * config.test_split)

    train_images = images[:train_end]
    train_actions = actions[:train_end]
    train_rewards = rewards[:train_end]
    train_next_images = next_images[:train_end]
    train_dones = dones[:train_end]

    val_images = images[train_end:val_end]
    val_actions = actions[train_end:val_end]
    val_rewards = rewards[train_end:val_end]
    val_next_images = next_images[train_end:val_end]
    val_dones = dones[train_end:val_end]

    test_images = images[val_end:test_end]
    test_actions = actions[val_end:test_end]
    test_rewards = rewards[val_end:test_end]
    test_next_images = next_images[val_end:test_end]
    test_dones = dones[val_end:test_end]


    def convert_images(image_array):
        image_tensor = torch.tensor(
            image_array,
            dtype=torch.float32,
        )

        image_tensor = image_tensor.permute(0, 3, 1, 2)
        image_tensor = image_tensor / 255.0
        image_tensor = (image_tensor - 0.5) / 0.5

        return image_tensor


    # Convert camera images
    train_images = convert_images(train_images)
    train_next_images = convert_images(train_next_images)

    val_images = convert_images(val_images)
    val_next_images = convert_images(val_next_images)

    test_images = convert_images(test_images)
    test_next_images = convert_images(test_next_images)

    # Convert actions, rewards, and dones
    train_actions = torch.tensor(
        train_actions,
        dtype=torch.float32,
    )

    train_rewards = torch.tensor(
        train_rewards,
        dtype=torch.float32,
    ).unsqueeze(1)

    train_dones = torch.tensor(
        train_dones,
        dtype=torch.float32,
    ).unsqueeze(1)

    val_actions = torch.tensor(
        val_actions,
        dtype=torch.float32,
    )

    val_rewards = torch.tensor(
        val_rewards,
        dtype=torch.float32,
    ).unsqueeze(1)

    val_dones = torch.tensor(
        val_dones,
        dtype=torch.float32,
    ).unsqueeze(1)

    test_actions = torch.tensor(
        test_actions,
        dtype=torch.float32,
    )

    test_rewards = torch.tensor(
        test_rewards,
        dtype=torch.float32,
    ).unsqueeze(1)

    test_dones = torch.tensor(
        test_dones,
        dtype=torch.float32,
    ).unsqueeze(1)

    print("train_images:", train_images.shape)
    print("train_actions:", train_actions.shape)
    print("train_rewards:", train_rewards.shape)
    print("train_next_images:", train_next_images.shape)
    print("train_dones:", train_dones.shape)

    print("val_images:", val_images.shape)
    print("val_actions:", val_actions.shape)
    print("val_rewards:", val_rewards.shape)
    print("val_next_images:", val_next_images.shape)
    print("val_dones:", val_dones.shape)

    print("test_images:", test_images.shape)
    print("test_actions:", test_actions.shape)
    print("test_rewards:", test_rewards.shape)
    print("test_next_images:", test_next_images.shape)
    print("test_dones:", test_dones.shape)

    train_dataset = TensorDataset(
        train_images,
        train_actions,
        train_rewards,
        train_next_images,
        train_dones,
    )

    val_dataset = TensorDataset(
        val_images,
        val_actions,
        val_rewards,
        val_next_images,
        val_dones,
    )

    test_dataset = TensorDataset(
        test_images,
        test_actions,
        test_rewards,
        test_next_images,
        test_dones,
    )


    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )

    print("train_loader:", len(train_loader))
    print("val_loader:", len(val_loader))
    print("test_loader:", len(test_loader))


    class Critic(nn.Module):
        def __init__(self):
            super().__init__()

            self.image_layers = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(),

                nn.Conv2d(16, 32, 3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(32, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.MaxPool2d(2),

                nn.Flatten(),
            )

            self.output = nn.Linear(
                128 * 15 * 20 + 2,
                1,
            )

        def forward(self, images, actions):
            image_features = self.image_layers(images)

            combined = torch.cat(
                [image_features, actions],
                dim=1,
            )

            return self.output(combined)


    actor = Actor()
    critic = Critic()

    target_actor = copy.deepcopy(actor)
    target_critic = copy.deepcopy(critic)

    actor_optimizer = optim.Adam(
        actor.parameters(),
        lr=config.learning_rate,
    )

    critic_optimizer = optim.Adam(
        critic.parameters(),
        lr=config.learning_rate,
    )


    def update_target(model, target_model):
        for param, target_param in zip(
            model.parameters(),
            target_model.parameters(),
        ):
            target_param.data.copy_(
                param.data * config.tau
                + target_param.data * (1 - config.tau)
            )


    for epoch in range(config.epochs):
        actor.train()
        critic.train()

        # Train actor and critic
        for images, actions, rewards, next_images, dones in train_loader:
            # Train actor
            predicted_actions = actor(images)

            actor_loss = -critic(
                images,
                predicted_actions,
            ).mean()

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            # Train critic
            with torch.no_grad():
                next_actions = target_actor(next_images)

                future_q_values = target_critic(
                    next_images,
                    next_actions,
                )

                target_q_values = (
                    rewards
                    + config.gamma
                    * (1 - dones)
                    * future_q_values
                )

            current_q_values = critic(
                images,
                actions,
            )

            critic_loss = nn.functional.mse_loss(
                current_q_values,
                target_q_values,
            )

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            # Train target actor and critic
            update_target(actor, target_actor)
            update_target(critic, target_critic)

        # Evaluate
        actor.eval()
        critic.eval()

        with torch.no_grad():
            for (
                images,
                actions,
                rewards,
                next_images,
                dones,
            ) in val_loader:
                predicted_actions = actor(images)

                critic_loss = nn.functional.mse_loss(
                    critic(images, actions),
                    rewards
                    + config.gamma
                    * (1 - dones)
                    * critic(next_images, predicted_actions),
                )

                print(
                    f"Epoch {epoch}, "
                    f"Critic Loss: {critic_loss.item()}"
                )

                print(
                    f"Epoch {epoch}, "
                    f"Actor Loss: {actor_loss.item()}"
                )


    # Save only the actor because the critic is not used for inference
    config.model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        actor.state_dict(),
        config.model_path,
    )