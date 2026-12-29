"""Independent checks: branch simulator from fuzz.py, plus full joint state of bits and chosen output qubits from a random start."""
import re,numpy as np
src=open('/home/claude/fuzz.py').read()
src=src.split("def rand(rng)")[0].replace('/home/claude/repo','/home/claude/proto')
exec(src)
