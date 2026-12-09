# Shared Task 4 evaluator for BBR, SNN and ER (Webots R2023b).
#
# Runs as the controller of the "GA Robot" supervisor node. It changes which controller the
# e-puck runs (by name), places the robot and the mark, applies the same start-heading
# perturbation to every controller, and logs the same measurements for all of them.
# It never sends anything to the BBR or SNN controllers and never tunes anything.
#
# SETUP (do not save the world afterwards; the changes below are runtime-only):
#   1. Open the unchanged Lab 4 world: worlds/e-puck_Robotics_TMaze_Webots2023.wbt
#   2. In the scene tree set  GA Robot > controller  to  "task4_evaluator"
#   3. Put the final ER genotype next to this file as  ER_best.npy
#   4. Click the 3D window, then press:
#        1 = BBR   2 = SNN   3 = ER   A = all three   T = quick test (1 trial per maze, no jitter)
#
# The evaluator reads these controller folders (names are set in CONTROLLERS below):
#   BBR_final, epuck_python_NR, epuck_python - ER
# BBR_final and epuck_python_NR expect the BBRbotics/ and neurobotics/ folders next to controllers/.

import csv
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
from controller import Supervisor, Keyboard

# ---------------------------------------------------------------------------------------
# Shared protocol. Keep these identical for every controller you report.
# ---------------------------------------------------------------------------------------
TIME_STEP_MS = 32                 # must equal the world's basicTimeStep
TRIAL_LIMIT_S = 60.0              # same limit as the ER training trials
N_TRIALS = 20                     # trials per maze and controller when 1, 2, 3 or A is pressed
EVAL_SEED = 1000                  # trial i uses RandomState(EVAL_SEED + i) for every controller and maze
YAW_JITTER_DEG = 5.0              # start heading drawn uniformly from +/- this many degrees
PIN_STEPS = 4                     # steps the robot is held at the start pose after a (re)start

START_TRANS = [0.007, 0.0, 0.35]
START_ROT = [-0.5, 0.5, 0.5, 2.09]
MARK_POS = {"A": [0.01, -0.1, 0.193],      # maze A: mark hidden below the floor, correct turn = left
            "B": [0.01, -0.0249, 0.193]}   # maze B: mark on the floor, correct turn = right
CORRECT = {"A": "left", "B": "right"}

# Success / wrong-turn regions, taken from the group's branch-corridor measurements.
ZONE_X = 0.36                     # |x| >= ZONE_X inside the corridor = end of an arm (reward zone reached)
CORRIDOR_Z = (-0.212401, -0.107401)
BRANCH_X = 0.12                   # |x| >= BRANCH_X inside the corridor = the robot has committed to an arm
MOTION_ONSET_M = 0.005            # displacement from the start pose that counts as "started moving"
WHEEL_RADIUS_M = 0.0205           # e-puck wheel radius
WHEEL_LIMIT_RAD_S = 6.28          # shared wheel-speed limit of all three controllers
SPEED_LIMIT_MPS = WHEEL_LIMIT_RAD_S * WHEEL_RADIUS_M

# Walls of the supplied maze, identified by their Solid names (the mark is not in this list).
WALL_NAMES = ["red box", "red box(1)", "red box(2)", "red box(3)", "red box(4)",
              "red box(5)", "red box(6)", "red box(7)", "red box(8)"]

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")

CONTROLLERS = {
    # restart=True: the controller process is restarted before every trial, so any internal state
    # (BBR latch, SNN membrane potentials) starts fresh. The ER network is a stateless MLP, so it
    # keeps running and only receives its genotype, exactly as during evolution.
    "BBR": dict(webots_name="BBR_final", restart=True),
    "SNN": dict(webots_name="epuck_python_NR", restart=True),
    "ER": dict(webots_name="epuck_python - ER", restart=False,
               genotype=os.path.join(HERE, "ER_best.npy")),
}
RUN_ORDER = ["BBR", "SNN", "ER"]


def rotation_with_yaw(axis_angle, yaw):
    # Turn a Webots rotation (x, y, z, angle) by yaw radians about the world vertical (y) axis.
    axis = np.array(axis_angle[:3], dtype=float)
    axis = axis / np.linalg.norm(axis)
    angle = float(axis_angle[3])
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    r0 = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)
    c, s = math.cos(yaw), math.sin(yaw)
    ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    r = ry @ r0
    new_angle = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1.0) / 2.0)))
    if new_angle < 1e-9:
        return [0.0, 1.0, 0.0, 0.0]
    new_axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * math.sin(new_angle))
    return [float(new_axis[0]), float(new_axis[1]), float(new_axis[2]), float(new_angle)]


def wilson_interval(successes, n, z=1.96):
    # 95% Wilson score interval for a proportion
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def mean_std(values):
    values = [v for v in values if v == v]
    if not values:
        return (float("nan"), float("nan"))
    return (float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)


def point_of(p):
    return tuple(p.getPoint()) if hasattr(p, "getPoint") else tuple(p.point)


def node_id_of(p):
    return p.getNodeId() if hasattr(p, "getNodeId") else p.node_id


class Evaluator:
    def __init__(self):
        self.sup = Supervisor()
        self.dt = int(self.sup.getBasicTimeStep())
        if self.dt != TIME_STEP_MS:
            raise RuntimeError("world timestep is {} ms, expected {} ms".format(self.dt, TIME_STEP_MS))
        self.robot = self.sup.getFromDef("Controller")
        self.mark = self.sup.getFromDef("Mark")
        if self.robot is None or self.mark is None:
            raise RuntimeError("DEF Controller or DEF Mark not found in the world")
        self.trans = self.robot.getField("translation")
        self.rot = self.robot.getField("rotation")
        self.mark_trans = self.mark.getField("translation")
        self.controller_field = self.robot.getField("controller")
        self.original_controller = self.controller_field.getSFString()
        self.active = None                      # key of the controller currently running
        self.emitter = self.sup.getDevice("emitter")
        self.receiver = self.sup.getDevice("receiver")
        self.receiver.enable(self.dt)
        self.weights_seen = False
        self.number_weights = 0
        self.genotype_msg = ""
        self.walls = self._find_walls()
        self.contacts_ok = self.walls is not None

    # ---- Webots plumbing -----------------------------------------------------------------
    def _step(self):
        if self.sup.step(self.dt) == -1:
            raise SystemExit

    def _find_walls(self):
        try:
            children = self.sup.getRoot().getField("children")
            found = {}
            for i in range(children.getCount()):
                child = children.getMFNode(i)
                name_field = child.getField("name")
                if name_field is not None and name_field.getSFString() in WALL_NAMES:
                    found[name_field.getSFString()] = child
            if set(found) != set(WALL_NAMES):
                raise RuntimeError("missing walls: {}".format(sorted(set(WALL_NAMES) - set(found))))
            return found
        except Exception as error:
            print("Warning: wall nodes not found ({}); collisions will not be counted".format(error))
            return None

    def _wall_contact(self):
        # True if the robot is touching a maze wall this step (floor and mark contacts are ignored)
        if not self.contacts_ok:
            return None
        try:
            points = [(point_of(p), node_id_of(p)) for p in self.robot.getContactPoints(True)]
            if not points:
                return False
            ids = {wall.getId() for wall in self.walls.values()}
            if any(i in ids for _, i in points):
                return True
            for wall in self.walls.values():
                wall_points = [point_of(p) for p in wall.getContactPoints(False)]
                if any(math.dist(a, b) <= 1e-6 for a, _ in points for b in wall_points):
                    return True
            return False
        except Exception as error:
            print("Warning: contact points unavailable ({}); collisions will not be counted".format(error))
            self.contacts_ok = False
            return None

    def _handle_receiver(self):
        while self.receiver.getQueueLength() > 0:
            message = self.receiver.getString()
            if message[0:7] == "weights":
                self.number_weights = int(message[9:])
                self.weights_seen = True
            self.receiver.nextPacket()

    def _send_genotype(self):
        if self.weights_seen and self.genotype_msg:
            self.emitter.send(self.genotype_msg.encode("utf-8"))

    def _place(self, maze, yaw_deg):
        self.trans.setSFVec3f(START_TRANS)
        self.rot.setSFRotation(rotation_with_yaw(START_ROT, math.radians(yaw_deg)))
        self.robot.resetPhysics()
        self.mark_trans.setSFVec3f(MARK_POS[maze])
        self.mark.resetPhysics()

    # ---- one trial -----------------------------------------------------------------------
    def run_trial(self, key, maze, trial, yaw_deg):
        spec = CONTROLLERS[key]
        fresh = spec["restart"] or self.active != key
        if fresh:
            # stop whatever is running so it cannot act while the robot is being placed
            self.controller_field.setSFString("<none>")
            self._step()
            self.weights_seen = False
        self._place(maze, yaw_deg)
        if fresh:
            self.controller_field.setSFString(spec["webots_name"])
            self.active = key
        # hold the robot at the start pose while the controller starts up (and, for ER, receives its genotype)
        for _ in range(PIN_STEPS):
            self._place(maze, yaw_deg)
            self._step()
            self._handle_receiver()
            self._send_genotype()
        if "genotype" in spec and self.weights_seen and self.number_weights != self.genotype_length:
            raise ValueError("ER controller expects {} weights but the genotype has {}".format(
                self.number_weights, self.genotype_length))

        correct = CORRECT[maze]
        wall_start = time.time()
        # measure from where the robot actually is once the hold is over (not from the nominal pose)
        x0, _, z0 = self.trans.getSFVec3f()
        previous = np.array([x0, z0])
        start = previous.copy()
        path = peak = speed_sum = 0.0
        onset = None
        first_branch = None
        episodes = contact_steps = 0
        in_contact = False
        outcome, end_time = "timeout", float("nan")
        trajectory = []
        x, z = float(previous[0]), float(previous[1])
        n_steps = int(TRIAL_LIMIT_S * 1000 / self.dt)
        for step in range(n_steps):
            self._step()
            self._handle_receiver()
            self._send_genotype()
            x, _, z = self.trans.getSFVec3f()
            here = np.array([x, z])
            moved = float(np.linalg.norm(here - previous))
            path += moved
            speed = moved / (self.dt / 1000.0)
            peak = max(peak, speed)
            speed_sum += speed
            previous = here
            t = (step + 1) * self.dt / 1000.0
            if onset is None and float(np.linalg.norm(here - start)) > MOTION_ONSET_M:
                onset = t
            if step % 4 == 0:
                trajectory.append((round(t, 3), x, z))
            contact = self._wall_contact()
            if contact:
                contact_steps += 1
                if not in_contact:
                    episodes += 1
            in_contact = bool(contact)
            in_corridor = CORRIDOR_Z[0] < z < CORRIDOR_Z[1]
            if in_corridor and first_branch is None and abs(x) >= BRANCH_X:
                first_branch = "right" if x > 0 else "left"
            if in_corridor and abs(x) >= ZONE_X:
                outcome = "success" if (("right" if x > 0 else "left") == correct) else "wrong_turn"
                end_time = t
                break
            if first_branch is not None and first_branch != correct:
                outcome, end_time = "wrong_turn", t
                break
        steps_run = step + 1
        counted = self.contacts_ok
        return dict(outcome=outcome, time_s=end_time, motion_onset_s=onset if onset is not None else float("nan"),
                    time_since_onset_s=(end_time - onset) if (onset is not None and end_time == end_time) else float("nan"),
                    path_m=path, peak_speed_mps=peak, mean_speed_mps=speed_sum / steps_run,
                    first_branch=first_branch or "", contact_episodes=episodes if counted else "",
                    contact_s=contact_steps * self.dt / 1000.0 if counted else "",
                    final_x=float(x), final_z=float(z), wall_seconds=time.time() - wall_start,
                    trajectory=trajectory)

    # ---- full evaluation ---------------------------------------------------------------
    def _csv(self, name, header, rows):
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, name)
        new = (not os.path.exists(path)) or os.path.getsize(path) == 0
        with open(path, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(header)
            writer.writerows(rows)

    def evaluate(self, keys, n_trials, jitter_deg):
        eval_id = time.strftime("%Y%m%d_%H%M%S")
        config = dict(eval_id=eval_id, controllers={k: CONTROLLERS[k]["webots_name"] for k in keys},
                      n_trials_per_maze=n_trials, eval_seed=EVAL_SEED, yaw_jitter_deg=jitter_deg,
                      trial_limit_s=TRIAL_LIMIT_S, timestep_ms=self.dt, pin_steps=PIN_STEPS,
                      start_translation=START_TRANS, start_rotation=START_ROT, mark_positions=MARK_POS,
                      zone_x=ZONE_X, corridor_z=CORRIDOR_Z, branch_x=BRANCH_X,
                      wheel_limit_rad_s=WHEEL_LIMIT_RAD_S, speed_limit_mps=SPEED_LIMIT_MPS,
                      trial_order="interleaved: for each trial index, maze A then maze B")
        trial_header = ["eval_id", "controller", "maze", "trial", "yaw_deg", "outcome", "time_s", "motion_onset_s",
                        "time_since_onset_s", "path_m", "peak_speed_mps", "mean_speed_mps", "first_branch",
                        "contact_episodes", "contact_s", "final_x", "final_z", "wall_seconds"]
        summary_header = ["eval_id", "controller", "maze", "trials", "success", "wrong_turn", "timeout",
                          "success_rate", "ci_low", "ci_high", "time_mean_s", "time_std_s",
                          "time_since_onset_mean_s", "path_mean_m", "path_std_m", "peak_speed_max_mps",
                          "contact_episodes_mean", "trials_with_contact"]
        all_results = {}
        for key in keys:
            spec = CONTROLLERS[key]
            if "genotype" in spec:
                genotype = np.load(spec["genotype"])
                self.genotype_length = len(genotype)
                self.genotype_msg = str(genotype)
                config["er_genotype_sha256"] = hashlib.sha256(open(spec["genotype"], "rb").read()).hexdigest()
                config["er_genotype_length"] = int(self.genotype_length)
            else:
                self.genotype_msg = ""
            print("=== {} ({}): {} trials per maze, heading +/-{} deg".format(
                key, spec["webots_name"], n_trials, jitter_deg))
            results = {"A": [], "B": []}
            # interleaved order exposes any state that leaks from one trial into the next
            for i in range(n_trials):
                rng = np.random.RandomState(EVAL_SEED + i)
                yaw = float(rng.uniform(-jitter_deg, jitter_deg)) if jitter_deg > 0 else 0.0
                for maze in ("A", "B"):
                    r = self.run_trial(key, maze, i, yaw)
                    results[maze].append(r)
                    self._csv("task4_trials.csv", trial_header,
                              [[eval_id, key, maze, i, round(yaw, 3), r["outcome"], r["time_s"], r["motion_onset_s"],
                                r["time_since_onset_s"], r["path_m"], r["peak_speed_mps"], r["mean_speed_mps"],
                                r["first_branch"], r["contact_episodes"], r["contact_s"], r["final_x"],
                                r["final_z"], round(r["wall_seconds"], 2)]])
                    self._csv("task4_trajectories.csv", ["eval_id", "controller", "maze", "trial", "t_s", "x", "z"],
                              [[eval_id, key, maze, i, t, x, z] for (t, x, z) in r["trajectory"]])
                    print("  {} maze {} trial {:2d}: {:10s} t={:5.1f}s path={:.2f}m peak={:.3f}m/s contacts={}".format(
                        key, maze, i, r["outcome"], r["time_s"], r["path_m"], r["peak_speed_mps"], r["contact_episodes"]))
            results["all"] = results["A"] + results["B"]
            all_results[key] = results
            for maze in ("A", "B", "all"):
                rs = results[maze]
                n = len(rs)
                ok = sum(r["outcome"] == "success" for r in rs)
                bad = sum(r["outcome"] == "wrong_turn" for r in rs)
                late = sum(r["outcome"] == "timeout" for r in rs)
                low, high = wilson_interval(ok, n)
                t_mean, t_std = mean_std([r["time_s"] for r in rs if r["outcome"] == "success"])
                o_mean, _ = mean_std([r["time_since_onset_s"] for r in rs if r["outcome"] == "success"])
                p_mean, p_std = mean_std([r["path_m"] for r in rs if r["outcome"] == "success"])
                contacts = [r["contact_episodes"] for r in rs if r["contact_episodes"] != ""]
                c_mean = float(np.mean(contacts)) if contacts else float("nan")
                with_contact = sum(1 for c in contacts if c > 0) if contacts else ""
                self._csv("task4_summary.csv", summary_header,
                          [[eval_id, key, maze, n, ok, bad, late, ok / n if n else float("nan"), low, high,
                            t_mean, t_std, o_mean, p_mean, p_std, max(r["peak_speed_mps"] for r in rs),
                            c_mean, with_contact]])
                print("  {} maze {}: n={} success={} wrong_turn={} timeout={} rate={:.2f} (95% CI {:.2f}-{:.2f}) "
                      "time={:.1f}+/-{:.1f}s path={:.2f}+/-{:.2f}m contacts/trial={:.2f}".format(
                          key, maze, n, ok, bad, late, ok / n if n else float("nan"), low, high,
                          t_mean, t_std, p_mean, p_std, c_mean))
            peak = max(r["peak_speed_mps"] for r in results["all"])
            if peak > 1.1 * SPEED_LIMIT_MPS:
                print("  NOTE: {} peak speed {:.3f} m/s is above the {:.3f} m/s implied by the {} rad/s limit "
                      "(collisions can cause short spikes; check the trial rows)".format(
                          key, peak, SPEED_LIMIT_MPS, WHEEL_LIMIT_RAD_S))
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "task4_config_{}.json".format(eval_id)), "w") as f:
            json.dump(config, f, indent=2)
        # put the e-puck back as it was; do not save the world
        self.controller_field.setSFString(self.original_controller)
        self.active = None
        print("Results written to: {}".format(RESULTS_DIR))
        return all_results


def main():
    evaluator = Evaluator()
    keyboard = Keyboard()
    keyboard.enable(50)
    print("*" * 100)
    print("Task 4 shared evaluator. Click the 3D window, then press:")
    print("  1 = BBR   2 = SNN   3 = ER   A = all three ({} trials per maze, heading +/-{} deg)".format(
        N_TRIALS, YAW_JITTER_DEG))
    print("  T = quick test of all three (1 trial per maze, no heading jitter)")
    print("Do not save the world after running: the controller field is changed at run time.")
    print("*" * 100)
    keys = {49: ["BBR"], 50: ["SNN"], 51: ["ER"], 65: RUN_ORDER}
    while evaluator.sup.step(evaluator.dt) != -1:
        resp = keyboard.getKey()
        if resp <= 0:
            continue
        code = resp & 0xFFFF
        if code in keys:
            evaluator.evaluate(keys[code], N_TRIALS, YAW_JITTER_DEG)
            print("Press 1, 2, 3, A or T again.")
        elif code == 84:
            evaluator.evaluate(RUN_ORDER, 1, 0.0)
            print("Press 1, 2, 3, A or T again.")


if __name__ == "__main__":
    main()