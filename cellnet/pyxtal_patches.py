"""Runtime fixes for the shared PyXtal install (the env's site-packages is not edited).

representation.to_pyxtal shadowing bug
--------------------------------------
``representation.to_pyxtal`` builds the sites component by component. Inside the per-site
loop it looks for an existing molecule type with

    for mol_id, molecule in enumerate(struc.molecules):

which overwrites the outer ``molecule`` (the component's own molecule). When a component
after the first has two or more sites (cocrystal 'A.B.B' with B on '4e,4e'), its second
site is built with the previous component's molecule: a nitromethane site carrying CL-20's
36 atoms. QRS then swaps in a nitromethane conformer without updating the atom list, and
the contact check fails with "cannot reshape array of size ... into shape (36,0,36)".

``apply()`` recompiles the method with the loop variable renamed. It is a no-op when the
pattern is absent (fixed upstream).

QRS GridSampler size overflow
-----------------------------
``GridSampler.total = int(np.prod(n_levels))`` is computed in int64. A cocrystal with three
molecules on general positions has 18 grid dimensions, and the product can pass 9.2e18 and
wrap negative (ZEBJOH 4e;4e,4e: "product=-2379970545560059904"). The sampler then counts as
exhausted, so QRS quits the box at once with "no valid structures in Gen-0 (grid
exhausted)". The fix recomputes ``total`` with exact Python integers.

Worker batch timeout that can be swallowed
------------------------------------------
``pyxtal.optimize.base.run_optimizer_with_timeout`` arms one SIGALRM per batch and expects
the TimeoutError to reach its own ``except``. The alarm often fires inside PyXtal's random
structure generator, where broad ``except Exception`` / bare ``except:`` handlers swallow it.
The alarm never comes back, so a box that cannot place its molecules spins one worker at
100% CPU forever. The rest of the pool waits on that worker, and the task dies at the Slurm
limit (PAQROS 4c;4c,4c box 67: 18 h in ``from_random``). The replacement keeps the first
alarm exactly as before. If the batch is still running at 4x the timeout, it raises a
BaseException (not caught by ``except Exception``) every 5 s until it gets out. In healthy
DFS runs only 0.23% of generations last that long.

One Orientation shared by all molecular sites (PyXtal 1.1.5)
-----------------------------------------------------------
``pyxtal.io.structure_from_ext.make_mol_sites`` (reading a structure, e.g. ``from_seed``) and
``pyxtal.block_crystal.block_crystal`` create one ``Orientation`` object and hand it to every
molecular site. With Z' > 1 the sites then share it, so rotating one site (QRS, optimisers)
rotates all of them. The fix gives each site its own ``Orientation(np.eye(3))``.

Broken torsion-grid conformers (PyXtal 1.1.5)
---------------------------------------------
``generate_molecules`` adds torsion "extras" by setting torsions rigidly on a grid. In its raw
modes (``keep_raw``, charged / nitro molecules, anti-bias) nothing checks the result, so bulky
groups can land on top of each other (H-H 0.93 A): 40 of 132 OSEWEQ conformers. Such
conformers cannot be relaxed and only waste samples. The fix rejects an extra whose bonds
(read from distances, 1.2 x covalent radii) differ from the parent's or with two unbonded
atoms closer than 0.5 x their van der Waals radii, so the extras budget fills with valid
conformers (cellnet.lattice_conf_pipeline._drop_broken_conformers still checks the pool).

``apply()`` applies every fix; each one is a no-op when its target is absent or already
fixed upstream. It is called when cellnet.lattice_conf_pipeline is imported (main process
and the fork-started QRS grid workers). For processes started with "spawn" (PyXtal's
optimisation pool), runtime/sitecustomize.py calls it via PYTHONPATH.
"""
from __future__ import annotations

import inspect
import math
import os
import signal
import textwrap

_BAD = (
    "for mol_id, molecule in enumerate(struc.molecules):\n"
    "{ind}    if str(site.molecule) == str(molecule):"
)
_GOOD = (
    "for mol_id, _known_mol in enumerate(struc.molecules):\n"
    "{ind}    if str(site.molecule) == str(_known_mol):"
)

_applied = False


def apply() -> bool:
    """Apply every runtime fix in this process (idempotent). Returns True when the
    to_pyxtal fix is active; the other fixes are attempted independently."""
    for fix in (_fix_grid_sampler_total, _fix_worker_timeout, _fix_shared_orientation, _fix_torsion_extras):
        try:
            fix()
        except Exception:  # noqa: BLE001  (a missing PyXtal module must not stop the run)
            pass
    return _fix_to_pyxtal()


def _fix_grid_sampler_total() -> bool:
    import importlib

    qrs_mod = importlib.import_module("pyxtal.optimize.QRS")
    cls = getattr(qrs_mod, "GridSampler", None)
    if cls is None:
        return False
    if getattr(cls.__init__, "_cellnet_fixed", False):
        return True
    orig = cls.__init__

    def __init__(self, n_levels):
        orig(self, n_levels)
        exact = math.prod(int(n) for n in n_levels) if n_levels else 0
        if exact != self.total:
            self.total = exact
            if self.d > 0 and exact > 0 and self.current == 0:
                # the original skipped this step because it saw total <= 0
                self._sobol.fast_forward(1)
                self.current = 1

    __init__._cellnet_fixed = True
    cls.__init__ = __init__
    return True


class _BatchHardTimeout(BaseException):
    """Raised by the repeating backstop alarm. A BaseException, so PyXtal's
    ``except Exception`` handlers in the structure generator cannot swallow it."""


def _fix_worker_timeout() -> bool:
    import importlib

    base = importlib.import_module("pyxtal.optimize.base")
    fn = getattr(base, "run_optimizer_with_timeout", None)
    if fn is None:
        return False
    if getattr(fn, "_cellnet_fixed", False):
        return True

    def run_optimizer_with_timeout(args, logger):
        """Same contract as PyXtal's: run optimizer_par on one batch and return its result,
        or None on timeout. The first alarm at ``timeout`` raises TimeoutError as before.
        If that gets swallowed, a BaseException fires at 4x ``timeout`` and every 5 s after."""
        cwd = os.getcwd()
        timeout = int(args[-1])
        state = {"armed": True, "fired": 0}

        def handler(signum, frame):
            if not state["armed"]:
                return
            state["fired"] += 1
            if state["fired"] == 1:
                signal.setitimer(signal.ITIMER_REAL, 3.0 * timeout, 5.0)
                raise TimeoutError("Optimization timed out")
            raise _BatchHardTimeout()

        def disarm():
            state["armed"] = False
            signal.setitimer(signal.ITIMER_REAL, 0)

        signal.signal(signal.SIGALRM, handler)
        signal.setitimer(signal.ITIMER_REAL, float(timeout))
        try:
            try:
                if args[-2] > 0:
                    logger.info(f"Rank-{args[-2]} running optimizer_par for PID {os.getpid()}")
                result = base.optimizer_par(*args[:-2])
                if args[-2] > 0:
                    logger.info(f"Rank-{args[-2]} finished optimizer_par for PID {os.getpid()}")
                return result
            finally:
                disarm()
        except (TimeoutError, _BatchHardTimeout) as exc:
            disarm()
            if isinstance(exc, _BatchHardTimeout):
                logger.info(f"Rank-{args[-2]} Proc-{os.getpid()} hard timeout after {4 * timeout} s "
                            "(the first timeout was swallowed inside PyXtal)")
            else:
                logger.info(f"Rank-{args[-2]} Proc-{os.getpid()} timed out after {timeout} seconds.")
            os.chdir(cwd)
            return None

    run_optimizer_with_timeout._cellnet_fixed = True
    base.run_optimizer_with_timeout = run_optimizer_with_timeout
    return True


def _fix_to_pyxtal() -> bool:
    """Patch pyxtal.representation.representation.to_pyxtal in this process.
    Returns True when the fix is active (patched now or earlier)."""
    global _applied
    if _applied:
        return True
    import importlib

    rep_mod = importlib.import_module("pyxtal.representation")  # the module, not the class

    cls = rep_mod.representation
    fn = cls.to_pyxtal
    if getattr(fn, "_cellnet_fixed", False):
        _applied = True
        return True
    src = textwrap.dedent(inspect.getsource(fn))
    # indentation of the 'if' line relative to the 'for' line inside the dedented source
    line = next((ln for ln in src.splitlines() if "for mol_id, molecule in enumerate(struc.molecules):" in ln), None)
    if line is None:
        return False  # pattern gone: nothing to fix
    ind = line[: len(line) - len(line.lstrip())]
    bad, good = _BAD.format(ind=ind), _GOOD.format(ind=ind)
    if bad not in src:
        return False
    ns: dict = {}
    exec(compile(src.replace(bad, good), f"<cellnet patched {rep_mod.__file__}>", "exec"), rep_mod.__dict__, ns)
    new = ns["to_pyxtal"]
    new._cellnet_fixed = True
    cls.to_pyxtal = new
    _applied = True
    return True


def _patch_source(owner, name, edit, module) -> bool:
    """Replace owner.<name> (a function or method) by its own source after ``edit(src)``, compiled in ``module``'s
    namespace. ``edit`` returns None when the pattern is absent (fixed upstream). True when patched now or before."""
    fn = getattr(owner, name, None)
    if fn is None:
        return False
    if getattr(fn, "_cellnet_fixed", False):
        return True
    new_src = edit(textwrap.dedent(inspect.getsource(fn)))
    if new_src is None:
        return False
    ns: dict = {}
    exec(compile(new_src, f"<cellnet patched {module.__file__}>", "exec"), module.__dict__, ns)
    new = ns[name]
    new._cellnet_fixed = True
    setattr(owner, name, new)
    return True


def _fix_shared_orientation() -> bool:
    """Every molecular site gets its own Orientation (io.structure_from_ext.make_mol_sites, block_crystal)."""
    import importlib
    import sys

    def edit(old_call, new_call):
        def _e(src):
            if "ori = Orientation(np.eye(3))" not in src or old_call not in src:
                return None
            return (src.replace("ori = Orientation(np.eye(3))", "pass  # cellnet: one Orientation per site")
                    .replace(old_call, new_call))
        return _e

    io_mod = importlib.import_module("pyxtal.io")
    a = _patch_source(io_mod.structure_from_ext, "make_mol_sites",
                      edit("mol_site(mol, pos, ori, wp, self.lattice)",
                           "mol_site(mol, pos, Orientation(np.eye(3)), wp, self.lattice)"), io_mod)
    importlib.import_module("pyxtal.block_crystal")
    bc_mod = sys.modules["pyxtal.block_crystal"]  # the package attribute of that name is the function
    old = getattr(bc_mod, "block_crystal", None)
    b = _patch_source(bc_mod, "block_crystal",
                      edit("mol_site(mol, position, ori, b_site.wp, struc.lattice)",
                           "mol_site(mol, position, Orientation(np.eye(3)), b_site.wp, struc.lattice)"), bc_mod)
    pkg = sys.modules["pyxtal"]
    if b and old is not None and pkg.__dict__.get("block_crystal") is old:
        pkg.block_crystal = bc_mod.block_crystal  # pyxtal.pyxtal methods call it through the package namespace
    return a and b


def _distance_bonds(species, xyz, factor=1.2):
    """Bonds read from the geometry: atom pairs closer than ``factor`` x the sum of covalent radii."""
    import numpy as np
    from ase.data import atomic_numbers, covalent_radii

    z = np.array([atomic_numbers[str(e)] for e in species])
    r = covalent_radii[z]
    x = np.asarray(xyz, dtype=float)
    d = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=-1)
    i, j = np.where(np.triu(d < factor * (r[:, None] + r[None, :]), 1))
    return frozenset(zip(i.tolist(), j.tolist())), d, z


def _is_intact(m0, xyz, clash=0.5):
    """True if a torsion-extra geometry is still the molecule ``m0``: the same bonds as ``m0`` (from distances) and
    no two unbonded atoms closer than ``clash`` x the sum of their van der Waals radii."""
    import numpy as np
    from ase.data import vdw_radii

    try:
        ref, _, _ = _distance_bonds(m0.mol.species, m0.mol.cart_coords)
        bonds, d, z = _distance_bonds(m0.mol.species, xyz)
    except Exception:  # noqa: BLE001  (cannot check, e.g. an unknown element: keep PyXtal's behaviour)
        return True
    if bonds != ref:
        return False
    v = np.nan_to_num(vdw_radii[z], nan=2.0)
    lim = clash * (v[:, None] + v[None, :])
    np.fill_diagonal(lim, 0.0)
    for i, j in bonds:
        lim[i, j] = lim[j, i] = 0.0
    return not bool((d < lim).any())


def _fix_torsion_extras() -> bool:
    """Reject broken torsion-grid extras in the three _try_add closures of pyxtal.molecule."""
    import importlib

    mod = importlib.import_module("pyxtal.molecule")

    def edit(src):
        if "_is_intact(" in src or "def _try_add(m, xyz):" not in src:
            return None
        out = []
        for ln in src.split("\n"):
            out.append(ln)
            if ln.strip() == "def _try_add(m, xyz):":
                ind = ln[: len(ln) - len(ln.lstrip())] + "    "
                out += [f"{ind}if not _cellnet_is_intact(m0, xyz):", f"{ind}    return False"]
        return "\n".join(out)

    mod._cellnet_is_intact = _is_intact
    done = [_patch_source(mod, name, edit, mod)
            for name in ("_append_anti_bias_extras", "_append_parent_flip_extras", "_append_torsion_extras")]
    return all(done)
