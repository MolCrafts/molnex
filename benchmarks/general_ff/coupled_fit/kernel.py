"""78A changes only physical inputs. Keep 65A's fitted model and objective identical."""

from medium_fit import kernel as paired

NAME = "78A"
ARMS = paired.ARMS
MODES = paired.MODES
LEVELS = paired.LEVELS
TAU = paired.TAU
SHAPE = paired.SHAPE
HEADS = paired.HEADS
TASKS = paired.TASKS
TOTAL = paired.TOTAL
TINY_STEPS = paired.TINY_STEPS
REPORT = paired.REPORT
WARMUP = paired.WARMUP
RATE = paired.RATE
LAST = paired.LAST
CAPS = paired.CAPS
TOL = paired.TOL
CLIP = paired.CLIP
L2 = paired.L2
PROBE = paired.PROBE
DIFF = paired.DIFF
LIMITS = paired.LIMITS
forward = paired.forward
predict = paired.predict
table = paired.table
masses = paired.masses
objective = paired.objective
check_smoke = paired.check_smoke
