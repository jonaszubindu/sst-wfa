# Build fullReg_wfa (J. de la Cruz Rodriguez) on Apple-silicon Macs (arm64)
# with Apple clang + OpenMP, without touching the repository sources.
#
#   conda activate Milne
#   python wfa_build/setup_macos_arm64.py [/path/to/fullReg_wfa]
#
# Checkout: the argument, else $FULLREG_DIR, else
# ~/Documents/GitHub/fullReg_wfa (https://github.com/jaimedelacruz/fullReg_wfa).
# Leaves WFA_fullReg.<tag>.so next to wfa_fullReg.py in that checkout.
# Needs eigen3 (the conda env's include/eigen3), Cython and an OpenMP runtime.
#
# Differences from setup.py, and why:
#  * no -march/-mtune/-mcpu=native (setup.py's own comment: remove on
#    M-series Macs), no MacPorts paths (/opt/local);
#  * OpenMP the clang way (-Xpreprocessor -fopenmp), against the conda env's
#    libomp if present (the runtime numpy's OpenBLAS loads first);
#  * -std=c++17 instead of c++20: Eigen 3.3.7 uses std::result_of, which
#    libc++ removes in C++20; fullReg.cpp uses no C++20 features;
#  * -include iostream (Eigen 3.3.7's std::cerr under libc++);
#  * Eigen's own OpenMP stays ON (it threads the sparse matrix-vector
#    products of the BiCGSTAB solve, i.e. most of the run time). Apple clang
#    >= 19 ends Eigen's schedule(dynamic) loop with __kmpc_dispatch_deinit,
#    which llvm-openmp < 19 (the conda env's runtime, loaded first by
#    OpenBLAS) does not have. Older clang emitted the same code without
#    that call, and the older runtime cleans up in __kmpc_dispatch_next
#    itself, so when the runtime lacks the symbol a no-op stub of it is
#    compiled into the module (omp_compat.c in the build copy only).
import os
import pathlib
import shutil
import subprocess
import sys

import numpy
from Cython.Distutils import build_ext
from setuptools import setup
from setuptools.extension import Extension

repo = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else
                    os.environ.get("FULLREG_DIR",
                                   pathlib.Path.home() / "Documents/GitHub/fullReg_wfa")
                    ).expanduser().resolve()
if not (repo / "src" / "REG.pyx").exists():
    sys.exit(f"{repo} is not a fullReg_wfa checkout (no src/REG.pyx)")
work = repo / "_build_macos_arm64"
env_root = pathlib.Path(sys.executable).parents[1]
brew = pathlib.Path("/opt/homebrew/opt")

if work.exists():
    shutil.rmtree(work)
shutil.copytree(repo / "src", work / "src")

os.environ["CC"] = "clang"
os.environ["CXX"] = "clang++"
comp_flags = ["-O3", "-g0", "-fstrict-aliasing", "-mcpu=apple-m1", "-std=c++17",
              "-fPIC", "-I./src", "-DNPY_NO_DEPRECATED_API", "-DNDEBUG",
              "-Wall", "-Wno-unused-function", "-Xpreprocessor", "-fopenmp",
              "-include", "iostream"]
omp_root = env_root if (env_root / "lib" / "libomp.dylib").exists() \
    else brew / "libomp"
link_flags = [f"-L{omp_root / 'lib'}", "-lomp", f"-Wl,-rpath,{omp_root / 'lib'}"]
sources = ["src/REG.pyx", "src/fullReg.cpp"]
nm = subprocess.run(["nm", "-gU", str(omp_root / "lib" / "libomp.dylib")],
                    capture_output=True, text=True).stdout
if "___kmpc_dispatch_deinit" not in nm:
    (work / "src" / "omp_compat.cpp").write_text(
        "// no-op for OpenMP runtimes < 19 (see wfa_build/setup_macos_arm64.py)\n"
        "extern \"C\" void __kmpc_dispatch_deinit(void *, int) {}\n")
    sources.append("src/omp_compat.cpp")
    print(f"{omp_root / 'lib/libomp.dylib'} lacks __kmpc_dispatch_deinit: "
          "no-op stub added to the build copy")

extension = Extension(
    "WFA_fullReg", sources=sources,
    include_dirs=["./", "./src", numpy.get_include(), str(omp_root / "include"),
                  str(env_root / "include"), str(env_root / "include" / "eigen3")],
    language="c++", extra_compile_args=comp_flags, extra_link_args=link_flags)
extension.cython_directives = {"language_level": "3"}

os.chdir(work)
setup(name="WFA_fullReg", version="1.0",
      author="J. de la Cruz Rodriguez & Jorrit Leenaarts (ISP-SU, 2023)",
      ext_modules=[extension], cmdclass={"build_ext": build_ext},
      script_args=["build_ext", "--inplace"])

built = sorted(work.glob("WFA_fullReg*.so"))
if not built:
    sys.exit("build produced no WFA_fullReg*.so")
for so in built:
    shutil.copy2(so, repo / so.name)
    print(f"-> {repo / so.name}")
