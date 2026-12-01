import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
import hashlib
import re
import nibabel as nib
import numpy as np

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def set_project(PROJECT):
    result = subprocess.run(
        ['bash', '-c', f'source ~/.bash_profile && source "$PIPELINE_DIR/config/set_project.sh" {PROJECT} && env'],
        capture_output=True, text=True
    )
    for line in result.stdout.splitlines():
        if '=' in line:
            k, v = line.split('=', 1)
            os.environ[k] = v

    BIDS_DIR     = str(Path(os.environ['BIDS_DIR']))
    SUBJECTS_DIR = os.environ.get('SUBJECTS_DIR') or os.path.join(BIDS_DIR, 'derivatives', 'freesurfer')
    CTX_DIR      = os.environ.get('CTX_DIR') or os.environ.get('PYCTX_DIR', '')

    print(f"Project:     {os.environ.get('PROJ_NAME')}")
    print(f"BIDS dir:    {BIDS_DIR}")
    print(f"FreeSurfer:  {SUBJECTS_DIR}")
    print(f"CTX dir:     {CTX_DIR or '(not set)'}")


B14_AREAS = {
        1: 'V1',   2: 'V2',   3: 'V3',   4: 'hV4',
        5: 'VO1',  6: 'VO2',  7: 'LO1',  8: 'LO2',
        9: 'TO1', 10: 'TO2', 11: 'V3b', 12: 'V3a',
    }
def load_benson14_info(sub, fs_dir,flip_hemi='lh'):
    ''' Load the benson 14 information
    '''
    
    sub_fs_dir = os.path.join(fs_dir, sub, 'surf')    
    b14_dict = {}

    for p in ['eccen', 'angle', 'sigma', 'varea']:
        hemi_p = []
        for hemi in ['lh', 'rh']:
            matches = glob.glob(os.path.join(
                    sub_fs_dir, f"{hemi}*benson14*{p}*.mgz"
            ))[0]
            arr = nib.load(matches).get_fdata().squeeze()
            if p == 'angle':
                # Benson is in degrees. Convert to radians and flip one hemi only.
                if flip_hemi is not None and hemi == flip_hemi:
                    arr = -arr 
                arr = np.deg2rad(arr+90) # rotating and converting so it fits prfpy radians system
                arr = np.angle(np.exp(1j * arr))
            hemi_p.append(arr)   

        if p=='eccen':
            better_name = 'ecc'
        elif p=='angle':
            better_name = 'pol'
        elif p=='sigma':
            better_name = 'size'
        elif p=='varea':
            better_name = 'varea'
            

        b14_dict[better_name] = np.concatenate(hemi_p, axis=0)
        if p=='varea':
            b14_dict['varea'] = [B14_AREAS[int(v)] if int(v) in B14_AREAS else 'unknown' for v in b14_dict['varea']]
    return b14_dict

def _get_tr(bold_file: str) -> float:
    """Read TR (in seconds) from a NIfTI header's pixdim[4]."""
    hdr = nib.load(bold_file).header
    tr = float(hdr.get_zooms()[3])
    if tr <= 0:
        raise ValueError(
            'TR read from {} is {} — check pixdim[4]'.format(bold_file, tr))
    print('  TR: {} s'.format(tr))
    return tr

def _bold_base(bold_file: str, subject: str, session: str) -> str:
    """
    Return the BIDS entity string for a BOLD file with subject/session
    prefix removed, suitable for use as the *suffix* argument to
    build_output_name.

    E.g. given bold_file ending in
        sub-hp01_ses-01_task-pRFLE_run-03_sdc-bold.nii.gz
    returns
        task-pRFLE_run-03_sdc-bold
    """
    name = _strip_extensions(Path(bold_file)).name
    prefix = '_'.join(t for t in [subject, session] if t) + '_'
    if name.startswith(prefix):
        name = name[len(prefix):]
    return name


def _strip_extensions(p: Path) -> Path:
    """Strip .nii and/or .gz suffixes from a Path."""
    while p.suffix in ('.gz', '.nii'):
        p = p.with_suffix('')
    return p

def _is_staged_copy(src: str, dst: str) -> bool:
    """
    True if *dst* is an up-to-date copy of file *src*: same size and same
    mtime (to within 1 s, for filesystems with coarse timestamps). _stage
    copies with shutil.copy2, which preserves mtime, so a file staged earlier
    from the same source matches; a regenerated source does not.
    """
    try:
        s, d = os.stat(src), os.stat(dst)
    except FileNotFoundError:
        return False
    return s.st_size == d.st_size and abs(s.st_mtime - d.st_mtime) < 1.0


def _stage(src: str, work_dir: str) -> str:
    """
    Copy *src* into *work_dir* if it is not already there.
    Returns the host path of the copy (work_dir / basename(src)).

    Files: the copy is skipped when work_dir already holds an up-to-date copy
    (see _is_staged_copy), so staging the same large BOLD run in several steps
    only copies it once. Directories are always refreshed.
    """
    dst = os.path.join(work_dir, os.path.basename(src))
    if str(Path(src).resolve()) != str(Path(dst).resolve()):
        if Path(src).is_dir():
            if Path(dst).exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
        elif not _is_staged_copy(src, dst):
            shutil.copy2(src, dst)
    return dst

def extract_volume(in_file: str, out_file: str, idx: int = 0) -> str:
    """
    Write volume *idx* of a (3D or 4D) NIfTI to *out_file*.

    Only the requested volume is read (via the array proxy), so memory use is
    one volume regardless of run length. The on-disk datatype of *in_file* is
    kept, unless the file carries a non-trivial scl_slope/scl_inter, in which
    case the scaled values are written as float32.

    Returns *out_file*.
    """
    img = nib.load(in_file)
    if len(img.shape) == 4:
        vol = np.asanyarray(img.dataobj[..., idx])
    else:
        vol = np.asanyarray(img.dataobj)

    slope, inter = img.header.get_slope_inter()
    scaled = (slope not in (None, 1.0)) or (inter not in (None, 0.0))
    out_dtype = np.float32 if scaled else img.get_data_dtype()

    out = img.__class__(vol, img.affine, img.header.copy())
    out.set_data_dtype(out_dtype)
    nib.save(out, out_file)
    return out_file


def _gunzip_to(src: str, dst: str) -> None:
    """Decompress *src* (.nii.gz) to *dst* (.nii)."""
    with open(dst, 'wb') as fh:
        subprocess.run(['gunzip', '-c', src], stdout=fh, check=True)


def _container_path(work_dir: str, filename: str, docker: str) -> str:
    """
    Resolve the path to `filename` depending on execution context.

    - In Docker: files are accessed under /data
    - Locally: files are accessed under `work_dir`

    Behavior:
    - If `filename` is empty → return root mount (/data or work_dir)
    - If `filename` is an absolute path → return as-is (local) or remap (Docker)
    - If `filename` is relative → join with appropriate base
    """

    is_docker = docker and docker != "local"

    # Handle empty filename
    if not filename:
        return "/data" if is_docker else work_dir

    # Normalize path
    filename = os.path.normpath(filename)

    # If filename is absolute
    if os.path.isabs(filename):
        if is_docker:
            # Remap work_dir → /data if applicable
            if filename.startswith(work_dir):
                return filename.replace(work_dir, "/data", 1)
            return filename  # already absolute, leave unchanged
        else:
            return filename

    # If filename is relative
    if is_docker:
        return os.path.join("/data", filename)
    else:
        return os.path.join(work_dir, filename)

def make_safe_workdir(work_dir: str = None, *, persistent_dir: str = None, name: str = None) -> str:
    """
    Return a filesystem-safe working directory path, optionally creating an
    ephemeral scratch directory first.

    Two ways to call this:
    - make_safe_workdir(work_dir): use an existing directory (dirname/
      basename split into persistent_dir/name internally).
    - make_safe_workdir(persistent_dir=..., name=...): create and use an
      ephemeral scratch directory for a pipeline stage explicitly.

    If the resulting work_dir contains spaces, a symlink under /tmp pointing
    to it is created and returned instead. Otherwise the work_dir path is
    returned unchanged. The symlink persists for the duration of the
    pipeline run.

    On HPC (PC_LOCATION=HPC) with $TMPDIR set, the returned work_dir is
    node-local scratch under $TMPDIR instead of the persistent path, for
    fast small-file I/O (MCFLIRT .mat outputs, convert_xfm concat, etc.).
    This applies to plain `make_safe_workdir(work_dir)` calls too: when only
    work_dir is given, persistent_dir/name are inferred from it (dirname /
    basename) so existing call sites get the speedup without changes.
    """
    if persistent_dir is not None or name is not None:
        if persistent_dir is None or name is None:
            raise ValueError('Must provide both persistent_dir and name together.')
    elif work_dir is None:
        raise ValueError('Must provide either work_dir, or persistent_dir and name.')
    else:
        # Single-arg call: derive persistent_dir/name from work_dir so the
        # HPC scratch-dir logic below applies without touching call sites.
        trimmed = work_dir.rstrip('/')
        persistent_dir = os.path.dirname(trimmed)
        name = os.path.basename(trimmed)

    on_hpc = os.environ.get('PC_LOCATION') == 'HPC'
    tmp_dir = os.environ.get('TMPDIR')
    if on_hpc and tmp_dir:
        # Scratch dirs all sit flat under $TMPDIR/preproc_work, so tag the
        # name with a hash of the persistent location. Otherwise e.g.
        # <out>/sub/ses-01/task-X_run-01 and <out>/sub/ses-02/task-X_run-01
        # would share one scratch dir and see each other's files.
        tag = hashlib.md5(os.path.abspath(persistent_dir).encode()).hexdigest()[:8]
        base = os.path.join(tmp_dir, 'preproc_work')
        name = '{}_{}'.format(name, tag)
    else:
        base = persistent_dir
    work_dir = os.path.join(base, name)
    os.makedirs(work_dir, exist_ok=True)

    if ' ' not in work_dir:
        return work_dir
    safe = os.path.join(
        '/tmp',
        'preproc_' + hashlib.md5(work_dir.encode()).hexdigest()[:12]
    )
    if not os.path.islink(safe):
        os.symlink(work_dir, safe)
    return safe

def get_labels(filepath: str) -> tuple:
    """
    Extract (run_label, task_label) from a BIDS filename.

    Returns ('run-XX', 'task-XX') or ('', 'task-unknown') if absent.
    """
    name = os.path.basename(filepath)
    run_match  = re.search(r'run-(\d+)', name)
    task_match = re.search(r'task-([a-zA-Z0-9]+)', name)
    run_label  = 'run-{}'.format(run_match.group(1))  if run_match  else ''
    task_label = 'task-{}'.format(task_match.group(1)) if task_match else 'task-unknown'
    # acq is folded into task_label ('task-pRF_acq-RE') so runs that differ only in acq
    # (e.g. csfid MD ses-03 RE/LE monocular pRF, both run-1..3) get distinct names and
    # matches everywhere task_label + run_label are joined. No acq -> unchanged (2026-12-01).
    acq_match  = re.search(r'_acq-([a-zA-Z0-9]+)', name)
    if task_match and acq_match:
        task_label += '_acq-{}'.format(acq_match.group(1))
    return run_label, task_label


def fsl_val(nifti: str, field: str) -> str:
    """Return a single fslval field as a stripped string."""
    result = subprocess.run(
        ['fslval', nifti, field],
        capture_output=True, text=True,
    )
    check_result(result, 'fslval {} {}'.format(nifti, field))
    return result.stdout.strip()

def read_bold_meta(json_path: str):
    """
    Return (PhaseEncodingDirection, TotalReadoutTime) from a BIDS sidecar.
    """
    with open(json_path) as fh:
        meta = json.load(fh)
    return meta['PhaseEncodingDirection'], float(meta['TotalReadoutTime'])

def build_output_name(
    out_dir: str,
    subject: str,
    session: str,
    suffix: str,
    extension: str = '.nii.gz',
) -> str:
    """
    Build a BIDS-style output filename.

    Examples
    --------
    >>> build_output_name('/out', 'sub-01', 'ses-01', 'task-rest_run-1_sdc-bold')
    '/out/sub-01_ses-01_task-rest_run-1_sdc-bold.nii.gz'
    >>> build_output_name('/out', 'sub-01', None, 'task-rest_sdc-bold')
    '/out/sub-01_task-rest_sdc-bold.nii.gz'
    """
    tokens = [t for t in [subject, session, suffix] if t]
    return os.path.join(out_dir, '_'.join(tokens) + extension)


def check_result(result, label: str) -> None:
    """Raise RuntimeError if *result* has a non-zero returncode."""
    if result.returncode != 0:
        raise RuntimeError(
            '{} failed (exit {}).\nstderr:\n{}'.format(
                label, result.returncode, result.stderr)
        )

def run_singularity(
    work_dir: str,
    sif_image: str,
    cmd: list,
    env_vars: dict = None,
    verbose: bool = True,
    cwd=None,
) -> None:
    """
    Run *cmd* inside *sif_image* (a .sif file), mounting *work_dir* as /data.

    The container executable is selected from the ``CONTAINER_TYPE``
    environment variable (e.g. ``"apptainer"`` or ``"singularity"``).
    Defaults to ``"apptainer"`` if the variable is not set.

    Streams stdout/stderr in real time.  Raises RuntimeError on non-zero exit.

    Parameters
    ----------
    work_dir  : Host directory mounted as /data inside the container
    sif_image : Path to the .sif image file
    cmd       : Command to run inside the container
    env_vars  : Environment variables passed via --env flags
    verbose   : If True, stream output to stdout
    """
    container_bin = os.environ.get('CONTAINER_TYPE', 'apptainer')

    env_flags = []
    for k, v in (env_vars or {}).items():
        env_flags += ['--env', '{}={}'.format(k, v)]
    bind_flags = ['--bind', '{}:/data'.format(work_dir)]
    if 'FSLICENSE' in os.environ:
        env_flags += ['--env', "FS_LICENSE=/opt/freesurfer/license.txt"]
        bind_flags += ['--bind', '{}:/opt/freesurfer/license.txt'.format(os.environ['FSLICENSE'])]    
    full_sif_image = os.path.join(
        os.environ['SIF_DIR'], sif_image
    )
    full_cmd = [container_bin, 'exec',
         *env_flags,
         *bind_flags,
         full_sif_image] + cmd
    print('Running command:\n  {}'.format(' '.join(full_cmd)))
    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
    )

    stdout_lines, stderr_lines = [], []

    def _reader(stream, store, label):
        for line in stream:
            store.append(line)
            if verbose:
                print('[{} {}] {}'.format(container_bin, label, line),
                      end='', flush=True)

    t_out = threading.Thread(target=_reader,
                             args=(proc.stdout, stdout_lines, 'stdout'))
    t_err = threading.Thread(target=_reader,
                             args=(proc.stderr, stderr_lines, 'stderr'))
    t_out.start(); t_err.start()
    t_out.join();  t_err.join()
    proc.wait()

    class _Result:
        returncode = proc.returncode
        stdout     = ''.join(stdout_lines)
        stderr     = ''.join(stderr_lines)

    check_result(_Result(), '{} container ({})'.format(container_bin, sif_image))

def run_docker(
    work_dir: str,
    docker_image: str,
    cmd: list,
    env_vars: dict = None,
    verbose: bool = True,
    cwd=None,
) -> None:
    """
    Run *cmd* inside *docker_image*, mounting *work_dir* as /data.

    If *docker_image* is ``"local"``, the command is run directly on the host
    instead.  In that case every argument starting with ``/data`` is rewritten
    to use *work_dir* as the root, so callers need not change anything.

    Always runs via `--entrypoint /bin/bash -c 'exec "$@"' _ <cmd...>`
    rather than relying on the image's own default ENTRYPOINT. This makes
    behaviour uniform across images regardless of what each one bakes in as
    its default entrypoint (a plain passthrough, as in the FSL/FreeSurfer
    image; a BIDS-app command, as in fmriprep's image, which would
    otherwise swallow *cmd* as arguments to itself) — `exec "$@"` just
    hands off to *cmd* directly either way, with no extra process left
    behind. `_` is a placeholder for bash's $0; "$@" then expands to *cmd*'s
    actual argv (command + args).

    Streams stdout/stderr in real time.  Raises RuntimeError on non-zero exit.

    Parameters
    ----------
    work_dir     : Host directory mounted as /data inside the container
    docker_image : Docker image tag, or ``"local"`` to run on the host
    cmd          : Command to run inside the container (or locally)
    env_vars     : Environment variables passed via -e flags (Docker) or
                   injected into the subprocess env (local)
    verbose      : If True, stream output to stdout
    """
    cmd_old = cmd.copy()
    cmd = []
    for arg in cmd_old:
        while work_dir in arg:
            arg = arg.replace(work_dir, '/data/', 1)
        cmd.append(arg)

    env_flags = []
    for k, v in (env_vars or {}).items():
        if work_dir in v:
            v = v.replace(work_dir, '/data/', 1)
        env_flags += ['-e', '{}={}'.format(k, v)]
    vol_flags = ['-v', '{}:/data'.format(work_dir)]
    if 'FSLICENSE' in os.environ:
        env_flags += ['-e', "FS_LICENSE=/opt/freesurfer/license.txt"]
        vol_flags += ['-v', '{}:/opt/freesurfer/license.txt'.format(os.environ['FSLICENSE'])]

    full_cmd = ['docker', 'run', '--rm', '--entrypoint', '/bin/bash',
         *env_flags,
         *vol_flags,
         docker_image, '-c', 'exec "$@"', '_'] + cmd
    print('Running command:\n  {}'.format(' '.join(full_cmd)))
    proc = subprocess.Popen(
        full_cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
    )

    stdout_lines, stderr_lines = [], []

    def _reader(stream, store, label):
        for line in stream:
            store.append(line)
            if verbose:
                print('[docker {}] {}'.format(label, line), end='', flush=True)

    t_out = threading.Thread(target=_reader,
                             args=(proc.stdout, stdout_lines, 'stdout'))
    t_err = threading.Thread(target=_reader,
                             args=(proc.stderr, stderr_lines, 'stderr'))
    t_out.start(); t_err.start()
    t_out.join();  t_err.join()
    proc.wait()

    class _Result:
        returncode = proc.returncode
        stdout     = ''.join(stdout_lines)
        stderr     = ''.join(stderr_lines)

    check_result(_Result(), 'Docker container ({})'.format(docker_image))

def run_local(cmd: list, verbose: bool = True, env=None, cwd=None) -> None:
    """
    Run *cmd* as a local subprocess.

    Streams stdout/stderr in real time.  Raises RuntimeError on non-zero exit.
    Used for non-AFNI tools (fslnvols, gunzip) that run on the host.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=cwd,
        env=env,
    )

    stdout_lines, stderr_lines = [], []

    def _reader(stream, store, label):
        for line in stream:
            store.append(line)
            if verbose:
                print('[local {}] {}'.format(label, line), end='', flush=True)
    t_out = threading.Thread(target=_reader,
                             args=(proc.stdout, stdout_lines, 'stdout'))
    t_err = threading.Thread(target=_reader,
                             args=(proc.stderr, stderr_lines, 'stderr'))
    t_out.start(); t_err.start()
    t_out.join();  t_err.join()
    proc.wait()

    class _Result:
        returncode = proc.returncode
        stdout     = ''.join(stdout_lines)
        stderr     = ''.join(stderr_lines)

    check_result(_Result(), ' '.join(cmd))

def run_cmd(
    cmd: list,
    work_dir: str = None,
    docker_image: str = None,
    env_vars: dict = None,
    verbose: bool = True,
    cwd=None,
    **kwargs
) -> None:
    if docker_image is None or docker_image == 'local':
        if work_dir is not None:
            cmd = [
                arg.replace('/data/', work_dir.rstrip('/') + '/', 1)
                if arg.startswith('/data/') else arg
                for arg in cmd
            ]
        env = {**os.environ, **(env_vars or {})} if env_vars else None
        run_local(cmd, verbose=verbose, env=env, cwd=cwd, **kwargs)
    elif docker_image.endswith('.sif'):                          # ← new branch
        if work_dir is None:
            raise ValueError('work_dir is required when running via Singularity/Apptainer')
        run_singularity(work_dir, docker_image, cmd,
                        env_vars=env_vars, verbose=verbose, cwd=cwd, **kwargs)
    else:
        if work_dir is None:
            raise ValueError('work_dir is required when running via Docker')
        run_docker(work_dir, docker_image, cmd,
                   env_vars=env_vars, verbose=verbose, cwd=cwd, **kwargs)


class CmdRunner:
    """
    Helper class to run commands in a container or locally, with optional
    environment variables and working directory.
    """
    def __init__(self, work_dir: str = None, docker_image: str = None,
                 env_vars: dict = None, verbose: bool = True):
        self.work_dir = work_dir
        self.docker_image = docker_image
        self.env_vars = env_vars or {}
        self.verbose = verbose

    def run(self, cmd, cwd=None, **kwargs) -> None:
        # if isinstance(cmd, str):
        #     cmd = [cmd]
        # cmd = [c.split() if isinstance(c, str) else c for c in cmd]

        run_cmd(
            cmd,
            work_dir=self.work_dir,
            docker_image=self.docker_image,
            env_vars=self.env_vars,
            verbose=self.verbose,
            cwd=cwd,
            **kwargs
        )

def check_skip(
    outdir_paths: dict,
    overwrite: bool,
    step_label: str,
    workdir_paths: dict = None,
    force_skip: bool = False,
) -> bool:
    """
    Return True (skip this step) when all *outdir_paths* exist and
    *overwrite* is False.  Also copies existing outputs back to
    *workdir_paths* so downstream steps can use them.

    Return False (run this step) otherwise.
    """
    if overwrite:
        return False
    
    if force_skip:
        print('  Argument --skip {}, so skipping  '.format(step_label))
        return True
    
    all_exist = all(Path(p).exists() for p in outdir_paths.values())
    if not all_exist:
        return False

    print('  [skip] {} — outputs already exist.'.format(step_label))
    if workdir_paths:
        for key, src in outdir_paths.items():
            dst = workdir_paths.get(key)
            if dst and src != dst:
                os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
                if os.path.isdir(src):
                    # if directory copy whole thing
                    shutil.copytree(src,dst, dirs_exist_ok=True)
                else:
                    shutil.copy(src, dst)
    return True


def get_nvols(nifti_path: str) -> int:
    """Return number of volumes in a NIfTI file via fslnvols."""
    result = subprocess.run(
        ['fslnvols', nifti_path],
        capture_output=True, text=True,
    )
    check_result(result, 'fslnvols {}'.format(nifti_path))
    return int(result.stdout.strip())


def read_pe_direction(json_path: str) -> str:
    """Extract PhaseEncodingDirection from a BIDS sidecar JSON."""
    with open(json_path) as fh:
        meta = json.load(fh)
    return meta['PhaseEncodingDirection']


def _to_afni_prefix(work_dir: str, name: str) -> str:
    """
    Return the AFNI +orig prefix path for *name* inside *work_dir*
    (i.e. /data/<name> as seen from inside the container).
    """
    return '/data/{}'.format(name)

def cast_nii(path_in: Path, path_out: Path, dtype, dry_run: bool = False) -> dict:
    """
    Cast a NIfTI to integer *dtype* (e.g. np.int16 / np.uint16), rounding and
    clipping to the dtype's range; NaN/inf become 0.

    Works one volume at a time in float32, so peak memory is the integer
    output array plus a single float volume (previously the whole run in
    float64 plus full-size boolean masks). float32 represents every integer
    up to 2**24 exactly, so nothing is lost for 16-bit targets.

    Returns counts of NaN/inf, below-min and above-max voxels.
    """
    img = nib.load(str(path_in))
    orig_dtype = np.dtype(img.get_data_dtype())
    dtype = np.dtype(dtype)

    stats = {
        'file': str(path_in),
        'orig_dtype': str(orig_dtype),
        'skipped': False,
        'n_nan_inf': 0,
        'n_below_min': 0,
        'n_above_max': 0,
    }

    if orig_dtype == dtype:
        stats['skipped'] = True
        return stats

    info = np.iinfo(dtype)
    shape = img.shape
    # Iterate over the last axis for 4D+ data, otherwise do the one volume
    if len(shape) >= 4:
        slicers = [(Ellipsis, i) for i in range(shape[-1])]
    else:
        slicers = [(Ellipsis,)]
    out = None if dry_run else np.empty(shape, dtype=dtype)

    for sl in slicers:
        vol = np.array(img.dataobj[sl], dtype=np.float32)  # writable copy

        bad = ~np.isfinite(vol)
        n_bad = int(bad.sum())
        if n_bad:
            stats['n_nan_inf'] += n_bad
            vol[bad] = 0
        stats['n_below_min'] += int((vol < info.min).sum())
        stats['n_above_max'] += int((vol > info.max).sum())

        if out is not None:
            np.clip(vol, info.min, info.max, out=vol)
            out[sl] = np.rint(vol)

    if not dry_run:
        new_img = img.__class__(out, img.affine, img.header.copy())
        new_img.set_data_dtype(dtype)
        path_out.parent.mkdir(parents=True, exist_ok=True)
        nib.save(new_img, str(path_out))

    return stats
