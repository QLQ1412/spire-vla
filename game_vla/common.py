import json
from pathlib import Path

import gymnasium as gym
import minigrid  # noqa: F401 - registers environments
import numpy as np
from minigrid.core.grid import Grid
from minigrid.wrappers import RGBImgObsWrapper, RGBImgPartialObsWrapper

ENV_ID = "BabyAI-Unlock-v0"
ACTION_NAMES = ("left", "right", "forward", "pickup", "drop", "toggle", "done")
PROMPT = "Mission: {mission}\nChoose the next action. Reply with exactly one of: " + ", ".join(ACTION_NAMES) + "."


def policy_prompt(mission, history=None):
    prompt = PROMPT.format(mission=mission)
    if history is not None:
        return 'Recent actions: ' + (', '.join(history) or 'none') + '\n' + prompt
    return prompt


def action_chunk_prompt(game, mission, chunk_size, history=None):
    title = f"Game: {game}\n" if game else "Game trajectory. "
    recent = f"Recent actions: {', '.join(history) or 'none'}\n" if history is not None else ""
    return (
        f"{title}Mission: {mission}\n"
        f"{recent}"
        f"Continue with the next up to {chunk_size} actions, separated by commas."
    )


class GlobalRGBObservation(RGBImgObsWrapper):
    def __init__(self, env, tile_size):
        super().__init__(env, tile_size=tile_size)
        height, width, channels = self.observation_space['image'].shape
        self.observation_space = gym.spaces.Dict({
            **self.observation_space.spaces,
            'image': gym.spaces.Box(0, 255, (height + tile_size, width, channels), dtype=np.uint8),
        })

    def observation(self, obs):
        world = self.unwrapped
        frame = world.get_frame(highlight=False, tile_size=self.tile_size)
        inventory = np.full((self.tile_size, frame.shape[1], 3), 32, dtype=np.uint8)
        inventory[:, :self.tile_size] = Grid.render_tile(world.carrying, tile_size=self.tile_size)
        return {**obs, 'image': np.concatenate((frame, inventory), axis=0)}


def make_env(env_id=ENV_ID, *, view_size=None, tile_size=8, global_view=False):
    kwargs = {} if view_size is None else {'agent_view_size': view_size}
    wrapper = GlobalRGBObservation if global_view else RGBImgPartialObsWrapper
    return wrapper(gym.make(env_id, **kwargs), tile_size=tile_size)


def load_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def action_from_text(text):
    answer = text.strip().lower().splitlines()[0].strip(" .`\"'")
    return ACTION_NAMES.index(answer) if answer in ACTION_NAMES else None
