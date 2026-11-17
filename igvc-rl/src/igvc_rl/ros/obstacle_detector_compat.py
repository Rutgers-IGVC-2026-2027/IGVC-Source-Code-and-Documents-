#!/usr/bin/env python3
"""Legacy command name; replace this process with the installed C++ detector."""

import os
import sys
from pathlib import Path

from ament_index_python.packages import get_package_prefix


def main(args=None):
    executable = Path(get_package_prefix("igvc_blender_course")) / "lib/igvc_blender_course/obstacle_detector"
    arguments = sys.argv[1:] if args is None else args
    os.execv(str(executable), [str(executable), *arguments])

if __name__ == "__main__":
    main()
