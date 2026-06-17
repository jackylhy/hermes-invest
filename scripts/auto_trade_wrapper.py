#!/usr/bin/env python3
import subprocess, sys
sys.exit(subprocess.run(["/bin/bash", "/Users/jackyleung/hermes-invest/scripts/auto_trade.sh"] + sys.argv[1:], 
                         cwd="/Users/jackyleung/hermes-invest").returncode)
