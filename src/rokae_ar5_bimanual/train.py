"""Train ROKAE AR5 tasks with mjlab's RSL-RL CLI.

Usage: rokae-ar5-train RokaeAR5-BimanualReach --env.scene.num-envs 4096
"""

from mjlab.scripts.train import main

from . import tasks  # noqa: F401  # Registers ROKAE AR5 tasks.

if __name__ == "__main__":
  main()
