#!/usr/bin/env bash
# Run: bash setup.sh. Keep prepare_data.py in this same folder.
set -euo pipefail
project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$(uname -s)" != Darwin ]]; then
  echo "This setup script is for macOS." >&2
  exit 1
fi
if ! xcode-select -p >/dev/null 2>&1; then
  echo "Run xcode-select --install, finish installation, then rerun this script." >&2
  exit 1
fi
if [[ "$(sysctl -in sysctl.proc_translated 2>/dev/null || true)" == 1 ]]; then
  echo "Open a native Apple Silicon terminal and rerun this script." >&2
  exit 1
fi
brew_cmd="$(command -v brew || true)"
if [[ -z "$brew_cmd" ]]; then
  for candidate in /opt/homebrew/bin/brew /usr/local/bin/brew; do
    if [[ -x "$candidate" ]]; then brew_cmd="$candidate"; break; fi
  done
fi
if [[ -z "$brew_cmd" ]]; then
  echo "Install Homebrew from https://brew.sh/, then rerun this script." >&2
  exit 1
fi

packages=(cmake ninja faiss open-mpi libomp openblas python@3.13)
missing=()
for package in "${packages[@]}"; do
  if ! "$brew_cmd" list --versions "$package" >/dev/null 2>&1; then
    missing+=("$package")
  fi
done
if (( ${#missing[@]} )); then "$brew_cmd" install "${missing[@]}"; fi
python_cmd="$("$brew_cmd" --prefix python@3.13)/bin/python3.13"
if [[ ! -d "$project_dir/.venv" ]]; then
  "$python_cmd" -m venv "$project_dir/.venv"
fi
if [[ ! -x "$project_dir/.venv/bin/python" ]]; then
  echo "The existing .venv is incomplete. Move it aside and rerun setup." >&2
  exit 1
fi
"$project_dir/.venv/bin/python" -m pip install 'numpy>=2.1,<3'

# Compile and run a temporary dependency check; no extra project files needed.
faiss_dir="$("$brew_cmd" --prefix faiss)"
omp_dir="$("$brew_cmd" --prefix libomp)"
mpi_dir="$("$brew_cmd" --prefix open-mpi)"
blas_dir="$("$brew_cmd" --prefix openblas)"
check_dir="$(mktemp -d)"
trap 'rm -rf "$check_dir"' EXIT
cat > "$check_dir/check.cpp" <<'CPP'
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <mpi.h>
#include <omp.h>
#include <iostream>
int main(int argc, char** argv) {
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (provided < MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD, 1);
    int sum = 0;
    #pragma omp parallel for reduction(+:sum)
    for (int i = 1; i <= 100; ++i) sum += i;
    int total = 0;
    MPI_Allreduce(&sum, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    faiss::IndexFlatL2 coarse(16);
    faiss::IndexIVFPQ index(&coarse, 16, 8, 4, 4);
    if (total != 5050 * size || index.code_size != 2)
        MPI_Abort(MPI_COMM_WORLD, 1);
    if (rank == 0) std::cout << "Faiss IVF-PQ, OpenMP, and MPI checks: PASS\n";
    MPI_Finalize();
}
CPP
"$mpi_dir/bin/mpicxx" -std=c++20 -Xpreprocessor -fopenmp \
  -I"$faiss_dir/include" -I"$omp_dir/include" \
  "$check_dir/check.cpp" -L"$faiss_dir/lib" -L"$omp_dir/lib" -L"$blas_dir/lib" \
  -Wl,-rpath,"$faiss_dir/lib" -Wl,-rpath,"$omp_dir/lib" -Wl,-rpath,"$blas_dir/lib" \
  -lfaiss -lomp -lopenblas -o "$check_dir/check"
OMP_NUM_THREADS=2 OMP_DYNAMIC=FALSE OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$mpi_dir/bin/mpirun" --bind-to none -np 2 "$check_dir/check"
"$brew_cmd" list --versions "${packages[@]}"
"$project_dir/.venv/bin/python" -c 'import numpy; print("NumPy:", numpy.__version__)'
echo "Setup complete. Next, run .venv/bin/python prepare_data.py from this folder."
