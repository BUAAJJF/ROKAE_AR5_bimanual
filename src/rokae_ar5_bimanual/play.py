"""Play trained ROKAE AR5 policies with mjlab's play CLI.

Usage: rokae-ar5-play RokaeAR5-BimanualReach
"""

from mjlab.scripts.play import main

from . import tasks  # noqa: F401  # Registers ROKAE AR5 tasks.

if __name__ == "__main__":
  main()
