"""
paths.py
--------
Where ns-3, the compiled simulator and the results are. Each path can be set with an environment variable; otherwise
it is found automatically:

| Variable         | Meaning                                  | Default                                                       |
|------------------|------------------------------------------|---------------------------------------------------------------|
| CP2_NS3_ROOT     | the ns-3.40 folder (where ./ns3 is)      | the nearest parent folder (of this repository, or else of the current folder) that holds ./ns3 |
| CP2_SIM_BINARY   | the compiled simulator program           | <ns-3>/build/scratch/<this repo>/multicell/ns3.40-multicell-sim-default |
| CP2_RESULTS_DIR  | where results are read and written       | <this repo>/results                                           |

The repository is meant to sit inside ns-3's scratch folder (for example ns-3.40/scratch/Capstone_Project_2), so that
`./ns3 build` compiles multicell/multicell-sim.cc. A link to it inside scratch also works.
"""

import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))      # this repository
_REAL_ROOT = os.path.realpath(ROOT)


def _is_ns3(d):
    return os.path.isfile(os.path.join(d, "ns3")) and os.path.isdir(os.path.join(d, "scratch"))


def _walk_up(d):
    while True:
        if _is_ns3(d):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent


def _rel_in_scratch(ns3_root):
    """This repository's path inside <ns-3>/scratch, also when scratch holds a link to it."""
    scratch = os.path.join(ns3_root, "scratch")
    real_scratch = os.path.realpath(scratch)
    if _REAL_ROOT.startswith(real_scratch + os.sep):
        return os.path.relpath(_REAL_ROOT, real_scratch)
    try:
        for entry in sorted(os.listdir(scratch)):
            if os.path.realpath(os.path.join(scratch, entry)) == _REAL_ROOT:
                return entry
    except OSError:
        pass
    return None


def _find_ns3_root():
    # 1) a parent folder of this repository; 2) a parent of the current folder (e.g. a linked copy in scratch)
    for start in (ROOT, os.environ.get("PWD") or os.getcwd()):
        d = _walk_up(start)
        if d and _rel_in_scratch(d):
            return d
    return os.path.abspath(os.path.join(ROOT, "..", ".."))


def _setting(name, default):
    v = os.environ.get(name)
    return os.path.abspath(os.path.expanduser(v)) if v else default


NS3_ROOT = _setting("CP2_NS3_ROOT", _find_ns3_root())
RESULTS_DIR = _setting("CP2_RESULTS_DIR", os.path.join(ROOT, "results"))
SIM_SOURCE = os.path.join(ROOT, "multicell", "multicell-sim.cc")
_REL = _rel_in_scratch(NS3_ROOT) or os.path.basename(ROOT)
SIM_BINARY = _setting("CP2_SIM_BINARY", os.path.join(NS3_ROOT, "build", "scratch", _REL, "multicell", "ns3.40-multicell-sim-default"))
