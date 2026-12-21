"""Launch topology and site network defaults, resolved before JAX/NCCL/RCCL start.

Topology comes from the current launch, never the enclosing allocation. No MPI
or GPU library is imported here. A site profile, ``config/<site>/site.toml``,
states what the site provides and requires; this module decides when that
applies, what a caller's export overrides, and what refuses. The device leg
(:data:`lxkit.LEGS`) names the collective library its XLA collectives use
(``collective_library``: NCCL on CUDA, RCCL on ROCm; RCCL reads the same
``NCCL_*`` variables) and so the profile section that applies. Unknown sites
and topologies keep the library's own policy.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import tomllib

#: Variables naming the site, in precedence order; the value is a directory of
#: ``config/``.  ``NERSC_HOST`` is NERSC's own name for the machine.
#: ``LMOD_SYSTEM_NAME`` is the OLCF (and generic Lmod) name of the machine.
_SITE_ENVS = ('LORRAX_SITE_PROFILE', 'NERSC_HOST', 'LMOD_SYSTEM_NAME')
_CONFIG = Path(__file__).resolve().parents[2] / 'config'
#: libfabric CXI provider settings for a Slingshot machine with no profile.
#: Without the zero rendezvous threshold CXI sends small messages eagerly, and
#: cross-node NCCL send/recv (all_to_all, collective_permute) deadlocks.
#: Library-neutral: they configure libfabric, under NCCL's or RCCL's plugin.
_CXI_DEFAULTS = {'FI_CXI_DISABLE_HOST_REGISTER': '1', 'FI_CXI_RDZV_THRESHOLD': '0'}
_configuration = None
#: The variables that choose the collective library's transport: never filled in
#: once the caller has set either (``plan_network_environment``, explicit transport).
_TRANSPORT_CHOICE = ('NCCL_NET', 'NCCL_NET_PLUGIN')


def _positive_int(value):
    try:
        result = int(value)
        return result if result > 0 else None
    except (TypeError, ValueError):
        return None


def expand_nodelist(expr):
    """Hosts of a Slurm host list, in order: ``nid[001000-001001,001010]``."""
    def expand(item):
        m = re.search(r'\[([^\]]*)\]', item)
        if not m:
            return [item]
        head, tails = item[:m.start()], expand(item[m.end():])
        hosts = []
        for part in m.group(1).split(','):
            lo, _, hi = part.partition('-')
            hosts += [f'{head}{i:0{len(lo)}d}{tail}'
                      for i in range(int(lo), int(hi or lo) + 1) for tail in tails]
        return hosts
    return [host for item in re.findall(r'[^,\[]+(?:\[[^\]]*\][^,\[]*)*', expr)
            for host in expand(item)]


def launch_topology(env):
    """Return (node count if known, multi-node if known, evidence source)."""
    count = _positive_int(env.get('SLURM_STEP_NUM_NODES'))
    if count is None and env.get('SLURM_STEP_NODELIST'):
        count = len(set(expand_nodelist(env['SLURM_STEP_NODELIST'])))
    if count is not None:
        return count, count > 1, 'Slurm step'
    # Do not divide world/local sizes: heterogeneous placement is valid.
    world = _positive_int(env.get('OMPI_COMM_WORLD_SIZE'))
    local = _positive_int(env.get('OMPI_COMM_WORLD_LOCAL_SIZE'))
    if world is not None and local is not None and local <= world:
        return (1, False, 'Open MPI local group') if local == world else (
            None, True, 'Open MPI local group')
    return None, None, 'unknown'


def site_profile(env=os.environ):
    """The selected ``config/<site>/site.toml`` as a dict, ``site`` its name; or None."""
    for var in _SITE_ENVS:
        name = env.get(var, '').strip()
        if not name:
            continue
        path = _CONFIG / name / 'site.toml'
        if path.is_file():
            with path.open('rb') as f:
                return {'site': name, **tomllib.load(f)}
        if var == 'LORRAX_SITE_PROFILE':
            raise RuntimeError(
                f'LORRAX_SITE_PROFILE={name!r} names no site profile: {path} does '
                f'not exist. Name a directory of {_CONFIG} that holds a site.toml, '
                'or unset it.')
    return None


def _collective_leg(env, platform):
    """The device leg whose collective library this process's XLA uses, or None.

    ``JAX_PLATFORMS``'s first entry, as JAX picks its default backend
    (``runtime.set_default_env`` sets it to the installed plugin's before this
    runs); unset, JAX's ``gpu`` order (CUDA first), the plan this module always
    made for an unnamed GPU platform.
    """
    from lxkit import leg_for_jax_platform
    first = env.get('JAX_PLATFORMS', '').lower().split(',')[0].strip()
    if platform == 'cpu' or first == 'cpu':
        return None
    return leg_for_jax_platform(first or 'gpu')


def _sockets_refusal(site, nodes, cause, step_network, leg):
    """Name why a profiled multi-node step would use sockets, and the relaunch."""
    placement = f'{nodes} nodes' if nodes is not None else 'multiple nodes'
    relaunch = (f'Relaunch with `SLURM_NETWORK={step_network} srun ...` '
                '(loading the LORRAX module or sourcing `lorrax-env.sh` exports it '
                'automatically), and leave ' if step_network
                else 'Leave ')
    return (f'Refusing multi-node {site} {leg.key} startup on {placement}: {cause}, so '
            f'{leg.collective_library.upper()} would run over TCP sockets. {relaunch}'
            'NCCL_NET unset or set to an OFI provider.')


def _find_wheel_hsa_runtime() -> str | None:
    """Locate ``libhsa-runtime64.so.1`` in an installed ``_rocm_sdk_core`` wheel without importing it."""
    import importlib.util
    import sys

    roots: list[Path] = []
    loaded = sys.modules.get("_rocm_sdk_core")
    if loaded is not None:
        loaded_file = getattr(loaded, "__file__", None)
        if loaded_file:
            roots.append(Path(loaded_file).resolve().parent)
        for p in getattr(loaded, "__path__", ()) or ():
            roots.append(Path(p).resolve())
    if not roots:
        try:
            spec = importlib.util.find_spec("_rocm_sdk_core")
        except (ImportError, ValueError, AttributeError):
            spec = None
        if spec is not None:
            if spec.origin:
                roots.append(Path(spec.origin).resolve().parent)
            for p in spec.submodule_search_locations or ():
                roots.append(Path(p).resolve())
    for root in roots:
        cand = root / "lib" / "libhsa-runtime64.so.1"
        if cand.is_file():
            return os.fspath(cand)
    return None


def _ensure_rocm_hsa_shim(env, *, hsa_target: str | None = None) -> str | None:
    """Materialize ``libhsa-runtime64.so`` inside an existing ``rocr-hmem/`` LD_LIBRARY_PATH entry.

    Belt-and-suspenders for multi-node ROCm launches whose ``LD_LIBRARY_PATH`` points at a
    node-local ``rocr-hmem/<id>`` shim created only on the launch node: because ``dlopen``
    searches directories already present in ``LD_LIBRARY_PATH``, creating the symlink before
    RCCL's OFI plugin loads lets remote compute nodes resolve ``libhsa-runtime64.so`` locally.
    """
    ld_path = [d for d in env.get('LD_LIBRARY_PATH', '').split(':') if d]
    for d in ld_path:
        existing = os.path.join(d, 'libhsa-runtime64.so')
        if os.path.isfile(existing):
            return existing
    shim_dirs = [d for d in ld_path if 'rocr-hmem' in Path(d).parts]
    if not shim_dirs:
        return None
    target = hsa_target if hsa_target is not None else _find_wheel_hsa_runtime()
    if not target or not os.path.isfile(target):
        return None
    for d in shim_dirs:
        if os.path.islink(d):
            continue
        link_path = os.path.join(d, 'libhsa-runtime64.so')
        tmp_path = os.path.join(d, f'.libhsa-runtime64.so.tmp.{os.getpid()}')
        try:
            os.makedirs(d, exist_ok=True)
            if os.path.isfile(link_path):
                return link_path
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            os.symlink(target, tmp_path)
            os.replace(tmp_path, link_path)
            return link_path
        except OSError:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            if os.path.isfile(link_path):
                return link_path
    return None


def _require_launch_libraries(section, env, site, leg, lib, is_file):
    """Refuse a profiled multi-node step whose LD_LIBRARY_PATH lacks a library the site's
    transport dlopens by an unversioned name (fixed when Python starts: refuse, not repair)."""
    required = section.get('launch_libraries', ())
    if is_file is None and leg.key == 'ROCM' and 'libhsa-runtime64.so' in required:
        _ensure_rocm_hsa_shim(env)
    ld_path = [d for d in env.get('LD_LIBRARY_PATH', '').split(':') if d]
    for name in required:
        if not any((is_file or os.path.isfile)(os.path.join(d, name)) for d in ld_path):
            raise RuntimeError(
                f"GATE launch_libraries: refusing multi-node {site} "
                f"{leg.key} startup: no {name} on LD_LIBRARY_PATH. The site "
                f"transport dlopens it by that name, and without it {lib} "
                'cannot register device memory with the network. '
                f"{section.get('launch_libraries_remedy', '')}".rstrip())


def plan_network_environment(env, *, platform='gpu', is_file=None, cxi=None):
    """Resolve defaults without modifying the caller's environment."""
    nodes, multiple, topology_source = launch_topology(env)
    result = dict(nodes=nodes, multi_node=multiple, topology_source=topology_source,
                  policy='unchanged', applied={}, warnings=[])
    leg = _collective_leg(env, platform)
    if leg is None or not leg.collective_library:
        result['policy'] = 'no device collectives'
        return result
    lib = leg.collective_library.upper()
    result['library'] = lib
    profile = site_profile(env)
    section = (profile or {}).get(leg.collective_library) if multiple is True else None
    step_network = (section or {}).get('step_network')
    # Slurm must receive this before it creates the step. An explicit NCCL
    # transport does not avoid MPI's endpoint allocation (MPI-IO + OFI/cxi,
    # P16 Perlmutter, 2026-10-22: MPI_Init_thread failed with ENOSPC).
    options = {value.strip() for value in env.get('SLURM_NETWORK', '').split(',')}
    if step_network and step_network not in options:
        raise RuntimeError(
            f'Refusing multi-node {profile["site"]} {leg.key} startup: the step '
            f'was created without SLURM_NETWORK={step_network} '
            f'(SLURM_NETWORK={env.get("SLURM_NETWORK")!r}); MPI/OFI endpoint '
            'initialization can fail with "No space left on device". Source '
            f'config/{profile["site"]}/gpu_env.sh before srun, or relaunch with '
            f'`SLURM_NETWORK={step_network} srun ...`. Setting it inside a '
            'running step cannot repair the allocation.')
    if 'NCCL_NET' in env or 'NCCL_NET_PLUGIN' in env:
        if section and env.get('NCCL_NET', '').strip().lower() == 'socket':
            raise RuntimeError(_sockets_refusal(
                profile['site'], nodes, 'NCCL_NET=Socket is set', step_network, leg))
        result['policy'] = 'explicit transport'
        if multiple is not True:
            return result
        # The caller chose WHICH transport (NCCL_NET / NCCL_NET_PLUGIN, e.g. an
        # export in a job script); neither is filled in.  What the fabric needs
        # whoever chose it still holds: the site's start-up requirements (the
        # launch libraries the transport dlopens; MPI opening its endpoint
        # before the collective library's plugin, without which cray-mpich's
        # MPI_Init_thread fails with ENOSPC on every rank) and the site's other
        # settings, filled in where the caller has not exported them exactly as
        # on the profile branch.  Without the libfabric/CXI settings a Frontier
        # P=16 Fe V2 step under an exported NCCL_NET hung in its first ISDF
        # collective (2026-10-16; with only the FI_* settings added it ran).
        if section:
            _require_launch_libraries(section, env, profile['site'], leg, lib, is_file)
            result['launch_libraries'] = list(section.get('launch_libraries', ()))
            result['launch_libraries_remedy'] = section.get('launch_libraries_remedy', '')
            result['mpi_before_collectives'] = bool(section.get('mpi_before_collectives'))
            defaults = section.get('env', {})
        else:
            on_cxi = cxi if cxi is not None else os.path.isdir('/sys/class/cxi')
            defaults = _CXI_DEFAULTS if on_cxi else {}
        result['applied'] = {name: value for name, value in defaults.items()
                             if name not in env and name not in _TRANSPORT_CHOICE}
        return result
    if multiple is not True:
        return result
    if section:
        defaults = section.get('env', {})
        # An absolute plugin path, because LD_LIBRARY_PATH cannot change the
        # loader's search path once Python has started.
        plugin = defaults.get('NCCL_NET_PLUGIN')
        if plugin and not (is_file or os.path.isfile)(plugin):
            raise RuntimeError(
                f"Multi-node {profile['site']} {leg.key} startup cannot find the site OFI "
                f'plugin {plugin}. Load the supported {lib} environment or export '
                'NCCL_NET_PLUGIN/NCCL_NET.')
        # Libraries the site's transport dlopens by an unversioned name, which
        # resolve only through the launch's LD_LIBRARY_PATH.
        _require_launch_libraries(section, env, profile['site'], leg, lib, is_file)
        result['policy'] = f"{profile['site']} profile"
        result['launch_libraries'] = list(section.get('launch_libraries', ()))
        result['launch_libraries_remedy'] = section.get('launch_libraries_remedy', '')
        result['mpi_before_collectives'] = bool(section.get('mpi_before_collectives'))
    else:
        on_cxi = cxi if cxi is not None else os.path.isdir('/sys/class/cxi')
        defaults = _CXI_DEFAULTS if on_cxi else {}
        if on_cxi:
            result['policy'] = 'generic Slingshot'
            site = next((env[v] for v in _SITE_ENVS if env.get(v, '').strip()),
                        'this machine')
            result['warnings'].append(
                f'Slingshot (CXI) NICs but no site profile for {site} '
                f'({_CONFIG}/<site>/site.toml, selected by LORRAX_SITE_PROFILE, '
                f'NERSC_HOST or LMOD_SYSTEM_NAME); applied only the generic CXI settings '
                f'{sorted(_CXI_DEFAULTS)}.')
        path = env.get('LD_LIBRARY_PATH', '').split(':')
        plugin_file = leg.collective_net_plugin
        if not any(d and os.path.isfile(os.path.join(d, plugin_file)) for d in path):
            result['warnings'].append(
                f'multi-node {leg.key} step with neither NCCL_NET nor a net plugin '
                f'(NCCL_NET_PLUGIN, or {plugin_file} on LD_LIBRARY_PATH): {lib} picks '
                'its own transport and may fall back to TCP sockets.')
    result['applied'] = {name: value for name, value in defaults.items() if name not in env}
    return result


def configure_gpu_network(*, platform='gpu', say=print):
    """Apply a process-lifetime startup decision once, before backend creation."""
    global _configuration
    if _configuration is not None:
        return dict(_configuration)
    decision = plan_network_environment(os.environ, platform=platform)
    if decision['policy'] == 'no device collectives':
        return decision
    os.environ.update(decision['applied'])
    _configuration = decision
    nodes = decision['nodes']
    placement = (f'{nodes} node(s)' if nodes is not None else
                 'multiple nodes' if decision['multi_node'] else 'unknown placement')
    applied = f"; set {', '.join(decision['applied'])}" if decision['applied'] else ''
    say(f"[runtime] {decision['library']} network: {placement}; {decision['policy']}{applied} "
        '(resolved before backend initialization).')
    for warning in decision['warnings']:
        say(f'[runtime] WARNING: {warning}')
    return dict(decision)


def network_configuration():
    """Return the recorded request; NCCL's logs attest the loaded provider."""
    return dict(_configuration) if _configuration is not None else None
