"""Builds the wheel with the C++ part already compiled (everything else is in pyproject.toml).

Python loads the libraries with ctypes, so one wheel per operating system and processor serves every Python version. They are compiled with Zig for a
fixed target, not for the machine that builds them: old enough systems and every processor of the kind can run the wheel.
"""
import os
import platform
import shutil
import subprocess
import sys
import tempfile

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM, MACHINE = platform.system().lower(), platform.machine().lower()
# (Zig's target, the wheel's platform). glibc 2.28 and macOS 12 are what Qiskit and Numba need too
TARGETS = {
    ("linux", "x86_64"): ("x86_64-linux-gnu.2.28", "manylinux_2_28_x86_64"),
    ("linux", "aarch64"): ("aarch64-linux-gnu.2.28", "manylinux_2_28_aarch64"),
    ("darwin", "arm64"): ("aarch64-macos.12.0", "macosx_12_0_arm64"),
    ("windows", "amd64"): ("x86_64-windows-gnu", "win_amd64"),
}


def compile_libraries(folder):
    """Compiles both libraries into this folder, under the names that superopt/native looks for. Returns their paths."""
    if (SYSTEM, MACHINE) not in TARGETS:
        raise SystemExit(f"superopt has no build for {SYSTEM} on {MACHINE}; it can still be used from a clone of the repository")
    source, end = os.path.join(HERE, "superopt", "native"), ".dll" if SYSTEM == "windows" else ".so"
    os.makedirs(folder, exist_ok=True)
    made = []
    for start, names, language, flags in (("native", ("search.cpp", "mapper.cpp", "parity.cpp", "critical.cpp"), "c++", ["-O3", "-std=c++17", "-ffp-contract=off"]),
                                          ("walk", ("walk.c",), "cc", ["-O2"])):
        files = [os.path.join(source, n) for n in names]
        name = library_name(start, files, end)
        with tempfile.TemporaryDirectory() as work:              # Zig leaves more files beside a DLL
            subprocess.run([sys.executable, "-m", "ziglang", language, "-target", TARGETS[SYSTEM, MACHINE][0], *flags, "-shared", "-s", *files,
                            "-o", os.path.join(work, name)] + ([] if SYSTEM == "windows" else ["-fPIC"]), check=True)
            made.append(shutil.copy(os.path.join(work, name), os.path.join(folder, name)))
    return made


def library_name(start, files, end):
    """As superopt/native/__init__.py's _name, which cannot be imported here: it needs NumPy. tests/test_package.py compares the two."""
    import hashlib
    text = b""
    for name in files:
        with open(name, "rb") as fh:
            text += fh.read().replace(bytes([13, 10]), bytes([10]))      # Windows line ends. Not typed as an escape: setuptools changes those in this file
    return f"{start}-{hashlib.sha256(text).hexdigest()[:16]}-{SYSTEM}-{MACHINE}{end}"


class BuildWithLibraries(build_py):
    libraries = ()

    def run(self):
        super().run()
        self.libraries = compile_libraries(os.path.join(HERE if self.editable_mode else self.build_lib, "superopt", "native"))

    def get_outputs(self, include_bytecode=True):
        return [*super().get_outputs(include_bytecode), *self.libraries]


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        return "py3", "none", TARGETS[SYSTEM, MACHINE][1]


class WithLibraries(Distribution):
    def has_ext_modules(self):
        return True


if __name__ == "__main__":
    setup(cmdclass={"build_py": BuildWithLibraries, "bdist_wheel": PlatformWheel}, distclass=WithLibraries)
