# Setting up the ultrasound simulator on the HPC cluster

Written for: engineers who want to run `notebooks/getting_started.ipynb` on the shared HPC cluster through Open OnDemand.

This is the setup that works on the cluster, with the module names and paths it uses. If a module name has changed, find the current one with `module spider <name>`.

Replace `<USERNAME>` with your cluster username throughout.

## Why the setup looks like this

- **The login node has internet access; compute nodes do not.** Clone the repo, download assets, and build on the login node. Open OnDemand sessions run on compute nodes and can't install anything.
- **The simulator needs an NVIDIA GPU.** It builds against CUDA 13 and needs a driver of 580 or newer. It doesn't run on the login node.
- **Your home directory has a small quota.** Keep the environment, conda packages, pip cache, and the repo on scratch.

## Paths

| What | Path |
|---|---|
| Conda environment | `/scratch/user/<USERNAME>/envs/ultrasound` |
| Repo | `/scratch/user/<USERNAME>/i4h-sensor-simulation/` |
| Simulator | `/scratch/user/<USERNAME>/i4h-sensor-simulation/ultrasound-simulator/` |
| Notebook | `/scratch/user/<USERNAME>/i4h-sensor-simulation/ultrasound-simulator/notebooks/getting_started.ipynb` |

## Step 0: Check the GPU and driver

On a GPU node (for example, an OnDemand terminal session with a GPU, or a GPU job), run:

```bash
nvidia-smi
```

Check two things:

- **Driver version** in the header must be 580 or newer.
- **GPU model** determines `CMAKE_CUDA_ARCHITECTURES`:

| GPU | Value |
|---|---|
| A100 | 80 |
| A10, RTX 30xx | 86 |
| L4, L40S, RTX 40xx | 89 |
| H100 | 90 |

This setup was built for an NVIDIA L40S (value `89`) with driver 595.91.07. If your partition has a different GPU, use its value.

## Step 1: One-time conda configuration

Keep conda's envs and package cache on scratch:

```bash
mkdir -p /scratch/user/<USERNAME>/conda/{envs,pkgs}
conda config --add envs_dirs /scratch/user/<USERNAME>/conda/envs
conda config --add pkgs_dirs /scratch/user/<USERNAME>/conda/pkgs
```

## Step 2: Load the modules (login node)

```bash
module purge
module load miniforge3
module load nvidia-hpc nvhpc-hpcx-cuda13/26.9
nvcc --version        # should report release 13.x
```

`nvidia-hpc` and `nvhpc-hpcx-cuda13/26.9` provide the CUDA 13 toolkit. Loading `nvidia-hpc` also sets `CC` and `CXX` to NVIDIA's compilers, which breaks the build (see Step 5).

## Step 3: Create the conda environment

```bash
conda create -y -p /scratch/user/<USERNAME>/envs/ultrasound \
    python=3.10 libstdcxx-ng cmake ninja -c conda-forge
conda activate /scratch/user/<USERNAME>/envs/ultrasound
```

Python 3.10 matches the project's `.python-version`. The `-p` option keeps the env on scratch.

## Step 4: Get the code onto scratch

```bash
cd /scratch/user/<USERNAME>
git clone https://github.com/isaac-for-healthcare/i4h-sensor-simulation.git
cd i4h-sensor-simulation/ultrasound-simulator
```

If the repo is already there, skip the clone. If you're using a local copy with changes, push them first or copy them with `scp`.

## Step 5: Build and install the simulator

The `nvidia-hpc` module makes `nvc++` the C++ compiler, and the bundled assimp library fails to build with it under `-Werror`. Unset `CC` and `CXX`, and point CMake at GCC.

```bash
unset CC CXX
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH

cd /scratch/user/<USERNAME>/i4h-sensor-simulation/ultrasound-simulator
rm -rf build-release

CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_C_COMPILER=/usr/bin/gcc \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++" \
  pip install -e ".[all]"

pip install ipykernel
```

Set `CMAKE_CUDA_ARCHITECTURES` to the value from Step 0. The build takes several minutes, mostly in the configure step.

## Step 6: Download the organ meshes (for chapter 5)

Chapter 5 of the notebook loads `mesh/Liver.obj`, relative to `ultrasound-simulator/`. The download is about 527 MB.

```bash
cd /scratch/user/<USERNAME>/i4h-sensor-simulation/ultrasound-simulator
pip install "git+https://github.com/isaac-for-healthcare/i4h-digital-twin.git@v0.9.0#subdirectory=sim-ready-assets"
i4h-asset-retrieve --download-dir assets --sub-path Props/ABDPhantom/Organs --version v0.9.0
ln -s assets/7cf86a1/Props/ABDPhantom/Organs mesh
```

`7cf86a1` is the asset hash for catalog version v0.9.0.

## Step 7: Install JupyterLab into the environment

Install JupyterLab into the same environment, so JupyterLab finds the kernel without any extra configuration:

```bash
module load miniforge3
conda activate /scratch/user/<USERNAME>/envs/ultrasound
conda install -y -c conda-forge jupyterlab
```

After installing, check that the simulator still imports. This may fail on the login node without a GPU, which is expected:

```bash
python -c "import ultrasound_simulator.cuda as rs; print(rs.__name__)"
```

If installing JupyterLab changes package versions the simulator depends on, the notebook's first cell will show it.

## Step 8: Launch the notebook from Open OnDemand

In the Jupyter app's form on Open OnDemand:

1. Tick **custom conda install** and enter `/mnt/software/cbi/software/miniforge3-26.9.4-1/bin`.
2. Tick **custom conda Environment** and enter `/scratch/user/<USERNAME>/envs/ultrasound`.
3. Request one GPU.
4. If the form has a field for modules or setup commands, add `nvidia-hpc` and `nvhpc-hpcx-cuda13/26.9`. The compute node needs these to load the CUDA 13 runtime libraries.

Once the session starts, open `ultrasound-simulator/notebooks/getting_started.ipynb`. The notebook's first code cell changes the working directory to `ultrasound-simulator/`.

### If the form only accepts an environment name

Create a separate JupyterLab environment with the cluster's instructions, then copy the kernel into it:

```bash
module load CBI miniforge3/26.9.4-1
conda create -y --name jlab jupyterlab
cp -r /scratch/user/<USERNAME>/envs/ultrasound/share/jupyter/kernels/ultrasound \
      $(conda info --base)/envs/jlab/share/jupyter/kernels/
```

Then use `jlab` as the environment name in the form. The kernel calls the ultrasound env's Python by absolute path, so it doesn't need that env to be active.

## Step 9: Verify

In the notebook, run the first code cell. It should print the working directory and `ultrasound_simulator.cuda`. Then run the rest of the chapters.

If `import ultrasound_simulator.cuda` fails only in the notebook, the session is missing the CUDA runtime. Add the Step 8 modules to the session and restart the kernel.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Disk quota exceeded` on `~/.local` or `~/.cache` | Clear the caches with `pip cache purge` and `conda clean -a -y`. Remove any partial kernel folder under `~/.local/share/jupyter/kernels/`. |
| assimp fails with `set but never used` errors | `CC` or `CXX` is still set to NVIDIA's compilers. Run `unset CC CXX`, then `rm -rf build-release` and rebuild. |
| CMake cache error, or `Does not match the generator` | Run `rm -rf build-release` and reinstall. |
| `libcudart` or `libnvoptix` not found in the notebook | Load `nvidia-hpc` and `nvhpc-hpcx-cuda13/26.9` in the session. |
| Kernel not listed in JupyterLab | Check with `jupyter kernelspec list`. The kernel should point to the env's `share/jupyter/kernels/`. |
| `luac: cannot open .../spiderT.x86_64_Linux.lua` | Harmless Lmod cache warning. Ignore it. |
| `mesh/Liver.obj not found` in chapter 5 | Run Step 6 again, or check the symlink in `ultrasound-simulator/`. |
