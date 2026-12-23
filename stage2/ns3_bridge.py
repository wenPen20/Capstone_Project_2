"""
ns3_bridge.py
-------------
The connection between Python and the ns-3 simulator through ns3-gym (ZeroMQ). It uses ns3-gym's message protocol,
but starts the compiled simulator binary directly, waits for each message with a time limit (a stopped or silent
simulator raises NS3SimulationError instead of hanging), and closes the simulator and the port cleanly.
"""

import subprocess
import tempfile
import time

try:
    import zmq
    from ns3gym import ns3env
except ImportError:
    zmq = None
    ns3env = None

from agents import paths

NS3_ROOT = paths.NS3_ROOT


class NS3SimulationError(RuntimeError):
    """Raised when the live ns-3 simulation cannot start, stops responding, or returns bad data."""


if ns3env is not None:

    class _GuardedZmqBridge(ns3env.Ns3ZmqBridge):
        """
        Same message protocol as ns3gym's Ns3ZmqBridge (inherits its parsing / sending code), but:
          1. starts the compiled simulator binary directly (no `./ns3 run`),
          2. waits for every message in short slices, raising NS3SimulationError if the ns-3
             process has exited or nothing arrives within `timeout_s` (calls tick_fn meanwhile),
          3. closes cleanly: asks ns-3 to stop, makes sure the process is gone, frees the port.
        __init__ mirrors the attributes set by ns3gym 0.1.0's Ns3ZmqBridge.__init__.
        """

        def __init__(self, port, sim_seed, sim_args, binary, timeout_s, tick_fn=None, sim_output=None):
            self.port = int(port)
            self.startSim = True
            self.simSeed = sim_seed
            self.simArgs = sim_args
            self.envStopped = False
            self.simPid = None
            self.wafPid = None
            self.ns3Process = None
            self._action_space = None
            self._observation_space = None
            self.forceEnvStop = False
            self.obsData = None
            self.reward = 0
            self.gameOver = False
            self.gameOverReason = None
            self.extraInfo = None
            self.newStateRx = False

            self._timeout_s = float(timeout_s)
            self._tick_fn = tick_fn
            self._context = zmq.Context()
            self.socket = self._context.socket(zmq.REP)
            self.socket.setsockopt(zmq.LINGER, 0)
            try:
                self.socket.bind("tcp://*:%d" % self.port)
            except zmq.ZMQError as e:
                self.socket.close(linger=0)
                self._context.term()
                raise NS3SimulationError(f"Cannot bind tcp://*:{self.port} ({e}). Is another run still using it?")

            self.command = [binary, f"--openGymPort={self.port}"] + [f"{k}={v}" for k, v in sim_args.items()]
            # ns-3 writes its per-step NS_LOG_UNCOND lines to stderr (std::clog), errors too.
            self._scratch_log = None
            if sim_output is None:
                out = None                                       # inherit the terminal
            elif sim_output == "discard":
                # Throw-away temp file (deleted on close); its tail is quoted if ns-3 fails.
                self._scratch_log = tempfile.TemporaryFile(mode="w+")
                out = self._scratch_log
            else:
                out = sim_output                                 # an open file object
            self.ns3Process = subprocess.Popen(self.command, cwd=NS3_ROOT, stdout=out,
                                               stderr=None if out is None else subprocess.STDOUT)

        def _wait_for_message(self, what):
            poller = zmq.Poller()
            poller.register(self.socket, zmq.POLLIN)
            deadline = time.monotonic() + self._timeout_s
            while True:
                if poller.poll(100):
                    return
                if self._tick_fn is not None:
                    try:
                        self._tick_fn()
                    except Exception:
                        pass
                code = self.ns3Process.poll()
                if code is not None:
                    raise NS3SimulationError(
                        f"ns-3 process exited with code {code} while Python waited for {what}. "
                        f"Command: {' '.join(self.command)}{self._log_tail()}")
                if time.monotonic() > deadline:
                    raise NS3SimulationError(
                        f"No message from ns-3 within {self._timeout_s:.0f} s while waiting for {what}. "
                        f"Command: {' '.join(self.command)}")

        def _log_tail(self, lines=5):
            if self._scratch_log is None:
                return ""
            try:
                self._scratch_log.seek(0)
                all_lines = self._scratch_log.read().strip().splitlines()
                keywords = ("invalid", "error", "abort", "assert", "terminate", "fatal")
                tail = [l for l in all_lines if any(k in l.lower() for k in keywords)][-lines:] or all_lines[-lines:]
                return " | ns-3 output: " + " / ".join(tail) if tail else ""
            except Exception:
                return ""

        def initialize_env(self, stepInterval):
            self._wait_for_message("the simulation start message")
            return super().initialize_env(stepInterval)

        def rx_env_state(self):
            if self.newStateRx:
                return
            self._wait_for_message("the next environment state")
            super().rx_env_state()

        def close(self):
            try:
                if not self.envStopped and self.ns3Process is not None and self.ns3Process.poll() is None:
                    self.envStopped = True
                    if self.newStateRx:
                        # We hold an unanswered state message: reply "stop", so ns-3 ends by itself.
                        self.send_close_command()
                    self.ns3Process.wait(timeout=5)
            except Exception:
                pass
            finally:
                if self.ns3Process is not None and self.ns3Process.poll() is None:
                    self.ns3Process.kill()
                    try:
                        self.ns3Process.wait(timeout=5)
                    except Exception:
                        pass
                try:
                    self.socket.close(linger=0)
                    self._context.term()
                except Exception:
                    pass
                if self._scratch_log is not None:
                    self._scratch_log.close()
                    self._scratch_log = None

    class _GuardedNs3Env(ns3env.Ns3Env):
        """ns3gym's Ns3Env, but every (re)start goes through _GuardedZmqBridge."""

        def __init__(self, port, step_time, sim_seed, sim_args, binary, timeout_s, tick_fn=None, sim_output=None):
            self.stepTime = step_time
            self.port = port
            self.startSim = True
            self.simSeed = sim_seed
            self.simArgs = sim_args
            self.debug = False
            self.ns3ZmqBridge = None
            self.action_space = None
            self.observation_space = None
            self.viewer = None
            self.state = None
            self.steps_beyond_done = None
            self._binary = binary
            self._timeout_s = timeout_s
            self._tick_fn = tick_fn
            self._sim_output = sim_output
            self._start_simulation()
            self.envDirty = False
            self.seed()

        def _start_simulation(self):
            bridge = _GuardedZmqBridge(self.port, self.simSeed, self.simArgs, self._binary,
                                       self._timeout_s, self._tick_fn, self._sim_output)
            try:
                bridge.initialize_env(self.stepTime)
                self.action_space = bridge.get_action_space()
                self.observation_space = bridge.get_observation_space()
                bridge.rx_env_state()  # first observation
            except BaseException:
                bridge.close()
                raise
            self.ns3ZmqBridge = bridge

        def reset(self):
            if not self.envDirty:
                return self.ns3ZmqBridge.get_obs()
            if self.ns3ZmqBridge:
                self.ns3ZmqBridge.close()
                self.ns3ZmqBridge = None
            self.envDirty = False
            self._start_simulation()
            return self.ns3ZmqBridge.get_obs()
