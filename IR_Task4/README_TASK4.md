# Task 4 evaluation folder (Webots R2023b)

Nothing needs to be added: the final ER genome is `controllers/ER_final/genome.json`.

1. Open `worlds/e-puck_Robotics_TMaze_Webots2023.wbt` in Webots 2023b.
2. In the scene tree set `GA Robot` > `controller` to `task4_evaluator`, press Reset, then Play. The e-puck stays idle at the start until you press a key (do not save the world, do not Reload World).
3. Click the 3D view and press `T` (quick test: 1 trial per maze, no heading jitter), then `A` (all three controllers, 20 trials per maze each). `1`/`2`/`3` run BBR/SNN/ER alone.
4. Results appear in `controllers/task4_evaluator/results/`. For figures: `python tools/plot_task4.py controllers/task4_evaluator/results`.
5. The SNN controller writes one CSV per launch to `controllers/epuck_python_NR/LOGS_NR/`; safe to delete after the run.

Shared protocol: same start pose, 60 s limit, 6.28 rad/s wheel limit, start heading drawn from +/-5 deg (seed 1000 + trial index), identical for every controller and maze; every controller is restarted before every trial. Optional start-position jitter: set `X_JITTER_M` in the evaluator (default 0 = off).

Folder names must stay exactly as they are (Linux is case sensitive). Controllers import `BBRbotics/`, `neurobotics/` and `ERbotics/` relative to this folder.
