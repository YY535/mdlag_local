import os
import ssl
import sys


def main():
    print("Python executable:", sys.executable)
    print("Python version:   ", sys.version.split()[0])
    print("Python prefix:    ", sys.prefix)
    print("Conda prefix:     ", os.environ.get("CONDA_PREFIX", "<not set>"))
    print("SSL:              ", ssl.OPENSSL_VERSION)

    exe = os.path.realpath(sys.executable)
    conda_prefix = os.environ.get("CONDA_PREFIX")
    python_prefix = os.path.realpath(sys.prefix)
    if conda_prefix and python_prefix == os.path.realpath(conda_prefix) and exe.startswith(python_prefix):
        print("Status:           OK, Python is inside the active conda environment.")
        return

    if python_prefix.endswith(os.path.join("envs", "mdlag")) and exe.startswith(python_prefix):
        print("Status:           OK, using the mdlag conda environment directly.")
        return

    print("Status:           NOT OK")
    print()
    print("Your shell prompt may show a conda env, but this Python is not inside it.")
    print("Run: source /opt/anaconda3/etc/profile.d/conda.sh")
    print("Then: conda activate mdlag")


if __name__ == "__main__":
    main()
