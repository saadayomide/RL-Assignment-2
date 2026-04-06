from gymnasium.envs.registration import register

register(
    id='Pyrace-v1',
    entry_point='gym_race.envs:RaceEnv',
    max_episode_steps=2_000,
    kwargs={"variant": "original"},
)

register(
    id='PyraceOriginal-v1',
    entry_point='gym_race.envs:RaceEnv',
    max_episode_steps=2_000,
    kwargs={"variant": "original"},
)

register(
    id='PyraceShaped-v1',
    entry_point='gym_race.envs:RaceEnv',
    max_episode_steps=2_000,
    kwargs={"variant": "shaped"},
)

# Assignment suggestion compatibility alias for enhanced environment.
register(
    id='Pyrace-v3',
    entry_point='gym_race.envs:RaceEnv',
    max_episode_steps=2_000,
    kwargs={"variant": "shaped"},
)

register(
    id='Pyrace-v4',
    entry_point='gym_race.envs:RaceEnv',
    max_episode_steps=2_000,
    kwargs={"variant": "improved"},
)

register(
    id='PyraceImproved-v1',
    entry_point='gym_race.envs:RaceEnv',
    max_episode_steps=2_000,
    kwargs={"variant": "improved"},
)
